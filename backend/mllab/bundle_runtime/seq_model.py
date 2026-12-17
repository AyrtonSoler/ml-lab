"""ML Lab's sequence models: RNN / LSTM / GRU and a small GPT-style Transformer. Needs PyTorch.

  text      characters in, the next character's logits out at every position     (batch, time) int64
  forecast  values in, the next value out at every position                       (batch, time, 1) float
  rows      an image read one row per step, class logits out                      (batch, height, channels*width)

`build(cfg, mode, block, n_in, n_out)` makes the network; cfg holds arch, hidden, layers, heads, dropout and embed,
as in model_meta.json. `generate` samples text from a text model."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, d: int, heads: int, p: float, causal: bool):
        super().__init__()
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.heads, self.p, self.causal = heads, p, causal
        self.drop = nn.Dropout(p)
        self.capture = False
        self.att = None

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (z.view(b, t, self.heads, c // self.heads).transpose(1, 2) for z in self.qkv(x).split(c, 2))
        if self.capture:  # explicit weights, only for the inspected probe batch
            att = (q @ k.transpose(-2, -1)) / math.sqrt(c // self.heads)
            if self.causal:
                att = att.masked_fill(torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
            att = att.softmax(-1)
            self.att = att.detach()
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0,
                                               is_causal=self.causal)
        return self.drop(self.proj(y.transpose(1, 2).reshape(b, t, c)))

class Block(nn.Module):
    def __init__(self, d: int, heads: int, p: float, causal: bool):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = SelfAttention(d, heads, p, causal)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

class SeqTransformer(nn.Module):
    def __init__(self, cfg: dict, mode: str, block: int, n_in: int, n_out: int):
        super().__init__()
        d = cfg["hidden"]
        self.mode = mode
        self.inp = nn.Embedding(n_in, d) if mode == "text" else nn.Linear(n_in, d)
        self.pos = nn.Embedding(block, d)
        self.drop = nn.Dropout(cfg["dropout"])
        causal = mode != "rows"  # text and forecasts only look back; an image's rows see each other
        self.blocks = nn.ModuleList(Block(d, cfg["heads"], cfg["dropout"], causal) for _ in range(cfg["layers"]))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out, bias=mode != "text")
        if mode == "text":
            self.head.weight = self.inp.weight  # weight tying, as in GPT-2
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        t = x.shape[1]
        h = self.drop(self.inp(x) + self.pos(torch.arange(t, device=x.device)))
        for b in self.blocks:
            h = b(h)
        h = self.ln(h)
        return self.head(h.mean(1)) if self.mode == "rows" else self.head(h)

    def set_capture(self, on: bool) -> None:
        for b in self.blocks:
            b.attn.capture = on
            if not on:
                b.attn.att = None

class SeqRNN(nn.Module):
    def __init__(self, cfg: dict, mode: str, n_in: int, n_out: int):
        super().__init__()
        self.mode, self.arch = mode, cfg["arch"]
        self.emb = nn.Embedding(n_in, cfg["embed"]) if mode == "text" else None
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cfg["arch"]]
        self.rnn = rnn(cfg["embed"] if mode == "text" else n_in, cfg["hidden"], cfg["layers"], batch_first=True,
                       dropout=cfg["dropout"] if cfg["layers"] > 1 else 0.0)
        self.drop = nn.Dropout(cfg["dropout"])
        self.head = nn.Linear(cfg["hidden"], n_out)
        self.capture = False
        self.out = None

    def embed(self, x):
        return self.emb(x) if self.emb is not None else x

    def forward(self, x):
        out, _ = self.rnn(self.embed(x))
        if self.capture:
            self.out = out.detach()
        return self.head(self.drop(out[:, -1] if self.mode == "rows" else out))

    def set_capture(self, on: bool) -> None:
        self.capture = on
        if not on:
            self.out = None


def build(cfg: dict, mode: str, block: int, n_in: int, n_out: int) -> nn.Module:
    if cfg["arch"] == "transformer":
        return SeqTransformer(cfg, mode, block, n_in, n_out)
    return SeqRNN(cfg, mode, n_in, n_out)


def generate(model, vocab: list[str], block: int, prompt: str, n: int, temperature: float = 0.8, top_k: int = 0,
             details: bool = False, device: str = "cpu", seed: int = 0) -> dict:
    """Sample n characters after prompt (characters the model never saw are skipped). Lower temperature: safer,
    more repetitive text; top_k keeps only the k likeliest characters. With details, each step also returns the
    top-5 candidates."""
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in prompt if c in stoi] or [0]
    x = torch.tensor([ids], device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    steps = []
    model.eval()
    with torch.no_grad():
        for _ in range(n):
            logits = model(x[:, -block:])[0, -1].float().cpu()
            probs = torch.softmax(logits / max(temperature, 1e-3), -1)
            if top_k and top_k < len(probs):
                kth = probs.topk(top_k).values[-1]
                probs = torch.where(probs >= kth, probs, torch.zeros_like(probs))
                probs = probs / probs.sum()
            nxt = int(torch.multinomial(probs, 1, generator=g))
            if details:
                tp = probs.topk(min(5, len(probs)))
                steps.append({"ch": vocab[nxt], "p": round(float(probs[nxt]), 4),
                              "top": [[vocab[int(i)], round(float(v), 4)] for v, i in zip(tp.values, tp.indices,
                                                                                         strict=True)]})
            x = torch.cat([x, torch.tensor([[nxt]], device=device)], 1)
    text = "".join(vocab[i] for i in x[0, len(ids):].tolist())
    out = {"prompt": "".join(vocab[i] for i in ids), "text": text}
    if details:
        out["steps"] = steps
    return out
