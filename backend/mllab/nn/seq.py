"""Sequence models: RNN / LSTM / GRU and a small GPT-style Transformer, for three kinds of data.

  text      character-level language model (predict the next character)          dataset kind "text"
  forecast  next value of a time series, many-to-many over a sliding window       a numeric column of a table
  rows      classify an image read row by row (each row is one time step)         dataset kind "image"

Everything here is built from a validated config: no user code. Live views expose what the network does inside:
hidden states over time (and LSTM/GRU gates), attention maps per head, generated text, forecasts and rollouts.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

Arch = Literal["rnn", "lstm", "gru", "transformer"]
Mode = Literal["text", "forecast", "rows"]


class SeqModel(BaseModel):
    model_config = {"extra": "forbid"}

    arch: Arch = Field("lstm", description="Arquitectura")
    hidden: int = Field(128, ge=4, le=2048, description="Tamaño oculto (RNN) o d_model (Transformer)")
    layers: int = Field(2, ge=1, le=12, description="Capas apiladas")
    heads: int = Field(4, ge=1, le=16, description="Cabezas de atención (Transformer)")
    dropout: float = Field(0.1, ge=0.0, le=0.7, description="Dropout")
    embed: int = Field(64, ge=4, le=1024, description="Tamaño del embedding de caracteres (RNN con texto)")

    @model_validator(mode="after")
    def _check(self):
        if self.arch == "transformer" and self.hidden % self.heads:
            raise ValueError(f"d_model ({self.hidden}) debe ser múltiplo del número de cabezas ({self.heads})")
        return self


class SeqTrain(BaseModel):
    model_config = {"extra": "forbid"}

    optimizer: Literal["sgd", "momentum", "adam", "adamw", "rmsprop"] = Field("adamw", description="Optimizador")
    lr: float = Field(3e-3, gt=0, le=1, description="Learning rate")
    weight_decay: float = Field(0.0, ge=0, le=1, description="Weight decay")
    scheduler: Literal["none", "cosine", "onecycle", "step"] = Field("cosine", description="Scheduler")
    epochs: int = Field(10, ge=1, le=500, description="Épocas")
    steps_per_epoch: int = Field(300, ge=10, le=20000, description="Pasos por época (texto: lotes al azar)")
    batch_size: int = Field(64, ge=1, le=4096, description="Tamaño de lote")
    grad_clip: float = Field(1.0, ge=0, le=100, description="Recorte de norma del gradiente (0 = no)")
    early_stopping: int = Field(0, ge=0, le=100, description="Paciencia en épocas sin mejorar (0 = no)")


OPT_STATES = {"sgd": 0, "momentum": 1, "rmsprop": 1, "adam": 2, "adamw": 2}


# ================================================================================================== models
def _models():
    """Model classes are defined lazily so importing this module does not import torch."""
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
        def __init__(self, cfg: SeqModel, mode: str, block: int, n_in: int, n_out: int):
            super().__init__()
            d = cfg.hidden
            self.mode = mode
            self.inp = nn.Embedding(n_in, d) if mode == "text" else nn.Linear(n_in, d)
            self.pos = nn.Embedding(block, d)
            self.drop = nn.Dropout(cfg.dropout)
            self.blocks = nn.ModuleList(Block(d, cfg.heads, cfg.dropout, mode != "rows") for _ in range(cfg.layers))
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
        def __init__(self, cfg: SeqModel, mode: str, n_in: int, n_out: int):
            super().__init__()
            self.mode, self.arch = mode, cfg.arch
            self.emb = nn.Embedding(n_in, cfg.embed) if mode == "text" else None
            rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cfg.arch]
            self.rnn = rnn(cfg.embed if mode == "text" else n_in, cfg.hidden, cfg.layers, batch_first=True,
                           dropout=cfg.dropout if cfg.layers > 1 else 0.0)
            self.drop = nn.Dropout(cfg.dropout)
            self.head = nn.Linear(cfg.hidden, n_out)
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

    return SeqTransformer, SeqRNN


def build(cfg: SeqModel, mode: str, block: int, n_in: int, n_out: int):
    SeqTransformer, SeqRNN = _models()  # noqa: N806
    if cfg.arch == "transformer":
        return SeqTransformer(cfg, mode, block, n_in, n_out)
    return SeqRNN(cfg, mode, n_in, n_out)


def count_params(cfg: SeqModel, mode: str, block: int, n_in: int, n_out: int) -> int:
    import torch

    with torch.device("meta"):
        m = build(cfg, mode, block, n_in, n_out)
    return sum(p.numel() for p in m.parameters())


def vram_mib(cfg: SeqModel, train: SeqTrain, block: int, params: int, data_bytes: int) -> int:
    """Rough and conservative, like nn.estimate: weights/grads/optimizer + activations kept for backward."""
    b, t, d, n = train.batch_size, block, cfg.hidden, cfg.layers
    if cfg.arch == "transformer":
        act = b * t * d * n * 20 + b * cfg.heads * t * t * n * 3
    else:
        act = b * t * d * n * {"rnn": 3, "gru": 8, "lstm": 10}[cfg.arch] + b * t * cfg.embed
    total = params * 4 * (2 + OPT_STATES[train.optimizer]) + act * 4 * 2 + data_bytes
    return int((450 + total / 2**20) * 1.1)


def gates(model, x):
    """LSTM/GRU gate activations of the first layer for one sequence x (1, T, in), recomputed from the weights.
    Returns {gate: [mean over units per step]} (+ cell state norm for LSTM)."""
    import torch

    r = model.rnn
    w_ih, w_hh, b_ih, b_hh = r.weight_ih_l0, r.weight_hh_l0, r.bias_ih_l0, r.bias_hh_l0
    xs = model.embed(x)[0]
    h = torch.zeros(r.hidden_size, device=xs.device)
    c = torch.zeros_like(h)
    out: dict[str, list[float]] = {}
    for xt in xs:
        gi, gh = w_ih @ xt + b_ih, w_hh @ h + b_hh
        if model.arch == "lstm":
            i, f, g, o = (gi + gh).chunk(4)
            i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
            c = f * c + i * g
            h = o * c.tanh()
            vals = {"entrada": i, "olvido": f, "salida": o}
            out.setdefault("celda", []).append(round(float(c.norm() / math.sqrt(len(c))), 4))
        else:  # gru
            ir, iz, inn = gi.chunk(3)
            hr, hz, hn = gh.chunk(3)
            rg, z = (ir + hr).sigmoid(), (iz + hz).sigmoid()
            n = (inn + rg * hn).tanh()
            h = (1 - z) * n + z * h
            vals = {"reinicio": rg, "actualización": z}
        for k, v in vals.items():
            out.setdefault(k, []).append(round(float(v.mean()), 4))
    return out


# ================================================================================================== data
class SeqData:
    """Tensors on the training device plus what is needed to describe them."""

    def __init__(self, mode: str):
        self.mode = mode
        self.vocab: list[str] = []
        self.classes: list[str] | None = None
        self.mean, self.std = 0.0, 1.0
        self.n_in, self.n_out = 1, 1
        self.series: dict = {}
        self.split_idx: dict[str, tuple[int, int]] = {}
        self.unigram_bits: float | None = None

    @property
    def stoi(self):
        return {c: i for i, c in enumerate(self.vocab)}


def load(inputs: dict, mode: str, column: str | None, max_rows: int | None, seed: int, device: str):
    import pandas as pd
    import torch

    folder = Path(inputs["dataset_dir"])
    d = SeqData(mode)
    if mode == "text":
        text = (folder / "text.txt").read_text(encoding="utf-8")
        if max_rows:
            text = text[: max_rows * 100]
        d.vocab = sorted(set(text))
        stoi = d.stoi
        ids = np.fromiter((stoi[c] for c in text), dtype=np.int16 if len(d.vocab) > 255 else np.uint8, count=len(text))
        cut = int(len(ids) * 0.9)
        d.tensors = {"train": torch.from_numpy(ids[:cut].astype(np.int64)).to(device),
                     "val": torch.from_numpy(ids[cut:].astype(np.int64)).to(device)}
        counts = np.bincount(ids[:cut], minlength=len(d.vocab)).astype(np.float64)
        p = counts[counts > 0] / counts.sum()
        d.unigram_bits = float(-(p * np.log2(p)).sum())
        d.n_in = d.n_out = len(d.vocab)
        d.data_bytes = len(ids) * 8
        return d
    if mode == "forecast":
        df = pd.read_parquet(folder / "data.parquet")
        series_meta = (inputs.get("meta") or {}).get("series") or {}
        col = column or series_meta.get("value")
        if not col or col not in df.columns:
            raise ValueError("elige la columna numérica que quieres pronosticar")
        y = pd.to_numeric(df[col], errors="coerce").interpolate(limit_direction="both").to_numpy(np.float32)
        if np.isnan(y).all() or len(y) < 50:
            raise ValueError("la serie necesita al menos 50 valores numéricos")
        if max_rows:
            y = y[-max_rows:]
        n = len(y)
        tr, va = int(n * 0.7), int(n * 0.85)
        d.mean, d.std = float(y[:tr].mean()), float(y[:tr].std() or 1.0)
        d.y = torch.from_numpy((y - d.mean) / d.std).to(device)
        d.split_idx = {"train": (0, tr), "val": (tr, va), "test": (va, n)}
        d.column = col
        d.data_bytes = n * 4
        return d
    # rows: images read one row per time step
    from ..datasets.prepare import Recipe
    from . import data as nndata

    nd = nndata.load(inputs, Recipe(), max_rows, seed)
    d.classes = nd.classes
    c, h, w = nd.input_shape
    d.n_in, d.n_out = c * w, len(nd.classes)
    d.img_shape = (h, w, c)
    d.mean, d.std = float(np.mean(nd.mean)), float(np.mean(nd.std))
    d.X = {k: torch.from_numpy(v).to(device) for k, v in nd.X.items()}  # (N, C, H, W) uint8
    d.Y = {k: torch.from_numpy(v.astype(np.int64)).to(device) for k, v in nd.y.items()}
    d.y_np = nd.y
    d.X_np = nd.X
    d.data_bytes = sum(v.numel() for v in d.X.values())
    return d


# ================================================================================================== trainer
def _to_u8(a, lo: float, hi: float):
    return ((a.clamp(lo, hi) - lo) / (hi - lo) * 255).round().to(dtype=__import__("torch").uint8).cpu().numpy()


def _b64(a) -> str:
    import base64

    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


class SeqTrainer:
    def __init__(self, cfg: SeqModel, train: SeqTrain, data: SeqData, window: int, device: str, tel, run_dir: Path,
                 seed: int, init_from: str | None = None):
        import torch

        self.torch, self.cfg, self.tc, self.d, self.device, self.tel, self.run_dir = (
            torch, cfg, train, data, device, tel, run_dir)
        torch.manual_seed(seed)
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.block = data.img_shape[0] if data.mode == "rows" else window
        self.model = build(cfg, data.mode, self.block, data.n_in, data.n_out).to(device)
        if init_from:
            self.model.load_state_dict(torch.load(init_from, map_location=device, weights_only=True))
        self.params = sum(p.numel() for p in self.model.parameters())
        self.opt = self._optimizer()
        if data.mode == "text":
            self.steps_per_epoch = train.steps_per_epoch
        elif data.mode == "forecast":
            a, b = data.split_idx["train"]
            self.steps_per_epoch = max(1, math.ceil((b - a - self.block) / train.batch_size))
        else:
            self.steps_per_epoch = max(1, math.ceil(len(data.Y["train"]) / train.batch_size))
        self.sched, self.sched_per_step = self._scheduler()
        self.step = self.epoch = 0
        self.best = {"val_loss": math.inf, "epoch": 0, "state": None}
        self._probe_cache = None

    # ----------------------------------------------------------------------------- setup
    def _optimizer(self):
        t, ps, c = self.torch, self.model.parameters(), self.tc
        if c.optimizer == "sgd":
            return t.optim.SGD(ps, lr=c.lr, weight_decay=c.weight_decay)
        if c.optimizer == "momentum":
            return t.optim.SGD(ps, lr=c.lr, momentum=0.9, nesterov=True, weight_decay=c.weight_decay)
        if c.optimizer == "rmsprop":
            return t.optim.RMSprop(ps, lr=c.lr, weight_decay=c.weight_decay)
        cls = t.optim.AdamW if c.optimizer == "adamw" else t.optim.Adam
        return cls(ps, lr=c.lr, weight_decay=c.weight_decay)

    def _scheduler(self):
        s, c = self.torch.optim.lr_scheduler, self.tc
        total = c.epochs * self.steps_per_epoch
        if c.scheduler == "cosine":
            return s.CosineAnnealingLR(self.opt, T_max=total), True
        if c.scheduler == "onecycle":
            return s.OneCycleLR(self.opt, max_lr=c.lr, total_steps=total), True
        if c.scheduler == "step":
            return s.StepLR(self.opt, step_size=max(1, c.epochs // 3), gamma=0.3), False
        return None, False

    # ----------------------------------------------------------------------------- batches
    def _windows(self, lo: int, hi: int, idx):
        """Forecast windows starting at idx (absolute positions); x = y[i:i+T], target = y[i+1:i+T+1]."""
        t = self.torch
        ar = t.arange(self.block, device=self.device)
        pos = idx[:, None] + ar
        return self.d.y[pos][..., None], self.d.y[pos + 1]

    def _rows_input(self, x):
        # (B, C, H, W) uint8 -> (B, H, C*W) normalized
        x = x.float().div(255).sub(self.d.mean).div(self.d.std)
        b, c, h, w = x.shape
        return x.permute(0, 2, 1, 3).reshape(b, h, c * w)

    def batch(self):
        t, d, bs = self.torch, self.d, self.tc.batch_size
        if d.mode == "text":
            data = d.tensors["train"]
            ix = t.randint(len(data) - self.block - 1, (bs,), generator=self.gen).to(self.device)
            pos = ix[:, None] + t.arange(self.block, device=self.device)
            return data[pos], data[pos + 1]
        if d.mode == "forecast":
            a, b = d.split_idx["train"]
            if not hasattr(self, "_perm") or self._pi >= len(self._perm):
                self._perm = t.randperm(b - a - self.block, generator=self.gen).to(self.device) + a
                self._pi = 0
            ix = self._perm[self._pi: self._pi + bs]
            self._pi += bs
            return self._windows(a, b, ix)
        if not hasattr(self, "_perm") or self._pi >= len(self._perm):
            self._perm = t.randperm(len(d.Y["train"]), generator=self.gen).to(self.device)
            self._pi = 0
        ix = self._perm[self._pi: self._pi + bs]
        self._pi += bs
        return self._rows_input(d.X["train"][ix]), d.Y["train"][ix]

    def loss(self, out, y):
        F = self.torch.nn.functional  # noqa: N806
        if self.d.mode == "forecast":
            return F.mse_loss(out[..., 0], y)
        if self.d.mode == "text":
            return F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1))
        return F.cross_entropy(out, y)

    # ----------------------------------------------------------------------------- evaluation
    def forecast_points(self, split: str):
        """One-step-ahead predictions (last position of each window) for every point of a split."""
        t, d = self.torch, self.d
        a, b = d.split_idx[split]
        first = max(a, self.block)
        targets = t.arange(first, b, device=self.device)  # predict y[j] from y[j-T:j]
        preds = []
        with t.no_grad():
            for s in range(0, len(targets), 2048):
                j = targets[s: s + 2048]
                pos = (j - self.block)[:, None] + t.arange(self.block, device=self.device)
                preds.append(self.model(d.y[pos][..., None])[:, -1, 0])
        return targets, t.cat(preds) if preds else t.zeros(0, device=self.device)

    def evaluate(self, split: str) -> dict:
        t, d = self.torch, self.d
        self.model.eval()
        res: dict = {}
        with t.no_grad():
            if d.mode == "text":
                data = d.tensors["train" if split == "train" else "val"]
                g = t.Generator(device="cpu").manual_seed(1234)
                n_batches, tot = 16, 0.0
                bs = min(self.tc.batch_size, 256)
                for _ in range(n_batches):
                    ix = t.randint(len(data) - self.block - 1, (bs,), generator=g).to(self.device)
                    pos = ix[:, None] + t.arange(self.block, device=self.device)
                    tot += float(self.loss(self.model(data[pos]), data[pos + 1]))
                loss = tot / n_batches
                res = {f"{split}_loss": loss, f"{split}_bpc": loss / math.log(2)}
            elif d.mode == "forecast":
                j, p = self.forecast_points(split)
                y = d.y[j]
                mse = float(((p - y) ** 2).mean()) if len(j) else math.nan
                res = {f"{split}_loss": mse, f"{split}_rmse": math.sqrt(mse) * d.std if len(j) else math.nan}
            else:
                X, Y = d.X[split], d.Y[split]
                tot, correct = 0.0, 0
                for s in range(0, len(Y), 2048):
                    out = self.model(self._rows_input(X[s: s + 2048]))
                    tot += float(self.loss(out, Y[s: s + 2048])) * len(out)
                    correct += int((out.argmax(1) == Y[s: s + 2048]).sum())
                res = {f"{split}_loss": tot / max(len(Y), 1), f"{split}_acc": correct / max(len(Y), 1)}
        self.model.train()
        return res

    # ----------------------------------------------------------------------------- live views
    def probe_input(self):
        """A fixed validation sequence used for every live view."""
        if self._probe_cache is not None:
            return self._probe_cache
        t, d = self.torch, self.d
        if d.mode == "text":
            data = d.tensors["val"]
            n = min(self.block, 64)
            start = int(t.randint(max(1, len(data) - n - 1), (1,), generator=t.Generator().manual_seed(7)))
            x = data[start: start + n][None]
            label = [d.vocab[i] for i in x[0].tolist()]
        elif d.mode == "forecast":
            a, _ = d.split_idx["val"]
            x = d.y[a - self.block: a][None, :, None] if a >= self.block else d.y[: self.block][None, :, None]
            label = [round(float(v) * d.std + d.mean, 3) for v in x[0, :, 0]]
        else:
            x = self._rows_input(d.X["val" if "val" in d.X else "test"][:1])
            img = d.X["val" if "val" in d.X else "test"][0].permute(1, 2, 0).cpu().numpy()
            label = {"pixels": _b64(img), "shape": list(img.shape)}
        self._probe_cache = (x, label)
        return self._probe_cache

    def live_views(self, force: bool = False) -> None:
        t, tel, d = self.torch, self.tel, self.d
        want_hidden = self.cfg.arch != "transformer" and (force or tel.due("hidden", hz=1))
        want_att = self.cfg.arch == "transformer" and (force or tel.due("attention", hz=1))
        want_fc = d.mode == "forecast" and (force or tel.due("forecast", hz=2))
        want_gen = d.mode == "text" and (force or tel.due("generate", hz=0.33))
        want_emb = d.mode == "text" and (force or tel.due("embedding", hz=0.5))
        if not (want_hidden or want_att or want_fc or want_gen or want_emb):
            return
        self.model.eval()
        with t.no_grad():
            x, label = self.probe_input()
            if want_hidden or want_att:
                self.model.set_capture(True)
                self.model(x)
                if want_hidden and self.model.out is not None:
                    h = self.model.out[0]  # (T, H)
                    var = h.var(0) if h.shape[0] > 1 else h.abs()[0]
                    units = var.argsort(descending=True)[:64].sort().values
                    hm = h[:, units]
                    payload = {"step": self.step, "tokens": label if d.mode != "rows" else None,
                               "image": label if d.mode == "rows" else None, "t": int(h.shape[0]),
                               "units": units.tolist(), "hidden_size": int(h.shape[1]),
                               "matrix": _b64(_to_u8(hm, -1.0, 1.0)), "arch": self.cfg.arch}
                    if self.cfg.arch in ("lstm", "gru"):
                        payload["gates"] = gates(self.model, x)
                    tel.send("hidden", payload)
                if want_att:
                    maps = []
                    for li, blk in enumerate(self.model.blocks):
                        a = blk.attn.att[0]  # (heads, T, T)
                        for hi in range(a.shape[0]):
                            maps.append({"layer": li + 1, "head": hi + 1, "map": _b64(_to_u8(a[hi], 0.0, 1.0))})
                    tel.send("attention", {"step": self.step, "tokens": label if d.mode != "rows" else None,
                                           "image": label if d.mode == "rows" else None, "t": int(x.shape[1]),
                                           "maps": maps, "causal": d.mode != "rows"})
                self.model.set_capture(False)
            if want_fc:
                tel.send("forecast", self.forecast_frame())
            if want_gen:
                prompt = "".join(label[:32])
                tel.send("generate", {"step": self.step, "prompt": prompt,
                                      "text": self.generate(prompt, 240, temperature=0.8)["text"]})
            if want_emb:
                tel.send("embedding", self.embedding_frame())
        self.model.train()

    def forecast_frame(self) -> dict:
        t, d = self.torch, self.d
        a, b = d.split_idx["val"]
        span = min(b - a, max(4 * self.block, 200))
        j, p = self.forecast_points("val")
        j, p = j[:span], p[:span]
        # autoregressive rollout from the start of validation: feed predictions back in
        horizon = min(span, 2 * self.block + 50)
        ctx = d.y[a - self.block: a].clone() if a >= self.block else d.y[: self.block].clone()
        roll = []
        for _ in range(horizon):
            nxt = self.model(ctx[None, -self.block:, None])[0, -1, 0]
            roll.append(nxt)
            ctx = t.cat([ctx, nxt[None]])
        hist_from = max(0, a - 2 * self.block)
        den = lambda v: [round(float(x) * d.std + d.mean, 4) for x in v]  # noqa: E731
        return {"step": self.step, "start": int(hist_from), "split_at": int(a), "window": self.block,
                "history": den(d.y[hist_from:a]), "true": den(d.y[a: a + span]), "one_step": den(p),
                "rollout": den(t.stack(roll)) if roll else [], "column": d.column}

    def embedding_frame(self) -> dict:
        t, d = self.torch, self.d
        w = (self.model.inp.weight if self.cfg.arch == "transformer" else self.model.emb.weight).detach().float()
        w = w - w.mean(0)
        try:
            _, _, v = t.linalg.svd(w, full_matrices=False)
            xy = (w @ v[:2].T).cpu().numpy()
        except Exception:  # noqa: BLE001 - degenerate early in training
            return {"step": self.step, "points": []}
        pts = [{"ch": d.vocab[i], "x": round(float(xy[i, 0]), 4), "y": round(float(xy[i, 1]), 4)}
               for i in range(min(len(d.vocab), 200))]
        return {"step": self.step, "points": pts}

    def generate(self, prompt: str, n: int, temperature: float = 0.8, top_k: int = 0, details: bool = False) -> dict:
        return generate(self.model, self.d.vocab, self.block, prompt, n, temperature, top_k, details, self.device)

    # ----------------------------------------------------------------------------- loop
    def save(self, name: str, state=None) -> None:
        if self.run_dir is not None:
            self.torch.save(state or self.model.state_dict(), self.run_dir / f"{name}.pt")

    def on_pause(self) -> None:
        self.save("last")
        self.tel.log("Checkpoint guardado (pausa)")

    def fit(self) -> dict:
        from ..telemetry import StopJob

        t, tc, tel = self.torch, self.tc, self.tel
        tel.on_pause = self.on_pause
        tel.status("running", device=self.device, params=self.params)
        self.model.train()
        t0 = time.monotonic()
        run_n, stale, stopped_early = 0, 0, False
        acc_sum = t.zeros((), device=self.device)
        try:
            for epoch in range(1, tc.epochs + 1):
                self.epoch = epoch
                for _ in range(self.steps_per_epoch):
                    tel.poll()
                    if "lr" in tel.params:
                        for pg in self.opt.param_groups:
                            pg["lr"] = float(tel.params["lr"])
                    self.step += 1
                    x, y = self.batch()
                    out = self.model(x)
                    loss = self.loss(out, y)
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if tc.grad_clip:
                        gn = t.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
                    self.opt.step()
                    if self.sched_per_step:
                        self.sched.step()
                    acc_sum += loss.detach()
                    run_n += 1
                    if self.step % 20 == 0:
                        vals = {"train_loss": float(acc_sum / run_n), "lr": self.opt.param_groups[0]["lr"],
                                "epoch": self.step / self.steps_per_epoch}
                        if tc.grad_clip:
                            vals["grad_norm"] = float(gn)
                        if self.d.mode == "text":
                            vals["train_bpc"] = vals["train_loss"] / math.log(2)
                        tel.metric(self.step, **vals)
                        acc_sum.zero_()
                        run_n = 0
                    self.live_views()
                ev = self.evaluate("val")
                tel.metric(self.step, epoch=float(epoch), elapsed=time.monotonic() - t0, **ev)
                if self.sched is not None and not self.sched_per_step:
                    self.sched.step()
                monitor = ev.get("val_loss", math.inf)
                if monitor < self.best["val_loss"] - 1e-6:
                    state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                    self.best = {"val_loss": monitor, "epoch": epoch, "state": copy.deepcopy(state)}
                    stale = 0
                else:
                    stale += 1
                if tc.early_stopping and stale >= tc.early_stopping:
                    tel.log(f"Early stopping: {stale} épocas sin mejorar (mejor: época {self.best['epoch']})")
                    stopped_early = True
                    break
        except StopJob:
            self.save("last")
            raise
        finally:
            tel.on_pause = None
        self.save("last")
        if self.best["state"] is not None:
            self.save("best", self.best["state"])
            self.model.load_state_dict({k: v.to(self.device) for k, v in self.best["state"].items()})
        self.live_views(force=True)
        return {"epochs": self.epoch, "steps": self.step, "best_epoch": self.best["epoch"] or None,
                "stopped_early": stopped_early, "seconds": round(time.monotonic() - t0, 2), "params": self.params}


# ================================================================================================== generation
def generate(model, vocab: list[str], block: int, prompt: str, n: int, temperature: float = 0.8, top_k: int = 0,
             details: bool = False, device: str = "cpu") -> dict:
    """Sample n characters after prompt. With details, each step also returns the top-5 candidates."""
    import torch

    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in prompt if c in stoi] or [0]
    x = torch.tensor([ids], device=device)
    g = torch.Generator(device="cpu").manual_seed(0)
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


def load_for_inference(run_dir: Path):
    """(model on CPU, model.json) of a finished text run; weights loaded with weights_only=True."""
    import torch

    m = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    cfg = SeqModel.model_validate(m["model"])
    model = build(cfg, m["mode"], m["block"], m["n_in"], m["n_out"])
    ckpt = next((run_dir / f for f in ("best.pt", "last.pt") if (run_dir / f).is_file()), None)
    if ckpt is None:
        raise FileNotFoundError("sin pesos")
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    return model, m
