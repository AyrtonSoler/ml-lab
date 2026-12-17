"""Trains the sequence model again, outside ML Lab, the way the lab trained it.

    python train.py DATA [--out retrained] [--epochs N] [--device cpu|cuda]

DATA
    text      a plain text file (UTF-8)
    forecast  a CSV, TSV or Parquet file with the column to forecast, in time order
    images    a folder with one subfolder per class, or an .npz file with `images` (N, H, W, C) uint8 and `labels`

train_config.json holds this run's settings (architecture, optimizer, window, epochs, seed). Edit it to try others.
The result is a complete copy of this folder in --out with the new weights.pt and model_meta.json. On the CPU, with
the same data and settings, the weights come out the same as in the lab.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import seq_model  # noqa: E402

CONFIG = json.loads((HERE / "train_config.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, mode: str):
        self.mode = mode
        self.vocab: list[str] = []
        self.classes: list[str] | None = None
        self.mean, self.std = 0.0, 1.0
        self.n_in = self.n_out = 1
        self.column = None
        self.img_shape = None


def load(path: str, cfg: dict, device: str) -> Data:
    mode, max_rows = cfg["mode"], cfg["max_rows"]
    d = Data(mode)
    if mode == "text":
        text = Path(path).read_text(encoding="utf-8")
        if max_rows:
            text = text[: max_rows * 100]
        d.vocab = sorted(set(text))
        stoi = {c: i for i, c in enumerate(d.vocab)}
        ids = np.fromiter((stoi[c] for c in text), dtype=np.int64, count=len(text))
        cut = int(len(ids) * 0.9)  # the last 10% validates
        d.tensors = {"train": torch.from_numpy(ids[:cut]).to(device), "val": torch.from_numpy(ids[cut:]).to(device)}
        d.n_in = d.n_out = len(d.vocab)
        return d
    if mode == "forecast":
        import pandas as pd

        df = (pd.read_parquet(path) if path.endswith(".parquet")
              else pd.read_csv(path, sep="\t" if path.endswith((".tsv", ".tab")) else ","))
        col = cfg["column"]
        if col not in df.columns:
            sys.exit(f"{path} has no column {col!r} (set another in train_config.json)")
        y = pd.to_numeric(df[col], errors="coerce").interpolate(limit_direction="both").to_numpy(np.float32)
        if np.isnan(y).all() or len(y) < 50:
            sys.exit("the series needs at least 50 numeric values")
        if max_rows:
            y = y[-max_rows:]
        n = len(y)
        tr, va = int(n * 0.7), int(n * 0.85)  # in time order: 70% train, 15% validation, 15% test
        d.mean, d.std = float(y[:tr].mean()), float(y[:tr].std() or 1.0)
        d.y = torch.from_numpy((y - d.mean) / d.std).to(device)
        d.split_idx = {"train": (0, tr), "val": (tr, va), "test": (va, n)}
        d.column = col
        return d
    import image_data

    h, w, c = cfg["img_shape"]
    X, Y, mean, std = image_data.load(path, cfg["classes"], (h, w, c), cfg["recipe"], max_rows, cfg["seed"])
    d.classes, d.img_shape = cfg["classes"], [h, w, c]
    d.n_in, d.n_out = c * w, len(cfg["classes"])
    d.mean, d.std = float(np.mean(mean)), float(np.mean(std))
    d.X = {k: torch.from_numpy(v).to(device) for k, v in X.items()}
    d.Y = {k: torch.from_numpy(v.astype(np.int64)).to(device) for k, v in Y.items()}
    return d


# ---------------------------------------------------------------------------------------------- training
class Trainer:
    def __init__(self, cfg: dict, d: Data, device: str):
        self.cfg, self.tc, self.d, self.device = cfg, cfg["train"], d, device
        torch.manual_seed(cfg["seed"])
        self.gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
        self.block = d.img_shape[0] if d.mode == "rows" else cfg["window"]
        self.model = seq_model.build(cfg["model"], d.mode, self.block, d.n_in, d.n_out).to(device)
        tc = self.tc
        if d.mode == "text":
            self.steps_per_epoch = tc["steps_per_epoch"]
        elif d.mode == "forecast":
            a, b = d.split_idx["train"]
            if b <= self.block + 1:
                sys.exit(f"the window ({self.block}) is longer than the training part of the series")
            self.steps_per_epoch = max(1, math.ceil((b - a - self.block) / tc["batch_size"]))
        else:
            self.steps_per_epoch = max(1, math.ceil(len(d.Y["train"]) / tc["batch_size"]))
        self.opt = self._optimizer()
        self.sched, self.sched_per_step = self._scheduler()

    def _optimizer(self):
        ps, c = self.model.parameters(), self.tc
        if c["optimizer"] == "sgd":
            return torch.optim.SGD(ps, lr=c["lr"], weight_decay=c["weight_decay"])
        if c["optimizer"] == "momentum":
            return torch.optim.SGD(ps, lr=c["lr"], momentum=0.9, nesterov=True, weight_decay=c["weight_decay"])
        if c["optimizer"] == "rmsprop":
            return torch.optim.RMSprop(ps, lr=c["lr"], weight_decay=c["weight_decay"])
        cls = torch.optim.AdamW if c["optimizer"] == "adamw" else torch.optim.Adam
        return cls(ps, lr=c["lr"], weight_decay=c["weight_decay"])

    def _scheduler(self):
        s, c = torch.optim.lr_scheduler, self.tc
        total = c["epochs"] * self.steps_per_epoch
        if c["scheduler"] == "cosine":
            return s.CosineAnnealingLR(self.opt, T_max=total), True
        if c["scheduler"] == "onecycle":
            return s.OneCycleLR(self.opt, max_lr=c["lr"], total_steps=total), True
        if c["scheduler"] == "step":
            return s.StepLR(self.opt, step_size=max(1, c["epochs"] // 3), gamma=0.3), False
        return None, False

    def rows_input(self, x):
        x = x.float().div(255).sub(self.d.mean).div(self.d.std)  # (B, C, H, W) -> (B, H, C*W)
        b, c, h, w = x.shape
        return x.permute(0, 2, 1, 3).reshape(b, h, c * w)

    def windows(self, idx):
        pos = idx[:, None] + torch.arange(self.block, device=self.device)
        return self.d.y[pos][..., None], self.d.y[pos + 1]

    def batch(self):
        d, bs = self.d, self.tc["batch_size"]
        if d.mode == "text":  # random windows of text; the target is the same window shifted by one character
            data = d.tensors["train"]
            ix = torch.randint(len(data) - self.block - 1, (bs,), generator=self.gen).to(self.device)
            pos = ix[:, None] + torch.arange(self.block, device=self.device)
            return data[pos], data[pos + 1]
        if not hasattr(self, "_perm") or self._pi >= len(self._perm):
            if d.mode == "forecast":
                a, b = d.split_idx["train"]
                self._perm = torch.randperm(b - a - self.block, generator=self.gen).to(self.device) + a
            else:
                self._perm = torch.randperm(len(d.Y["train"]), generator=self.gen).to(self.device)
            self._pi = 0
        ix = self._perm[self._pi: self._pi + bs]
        self._pi += bs
        if d.mode == "forecast":
            return self.windows(ix)
        return self.rows_input(d.X["train"][ix]), d.Y["train"][ix]

    def loss(self, out, y):
        if self.d.mode == "forecast":
            return F.mse_loss(out[..., 0], y)
        if self.d.mode == "text":
            return F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1))
        return F.cross_entropy(out, y)

    def evaluate(self) -> dict:
        d = self.d
        self.model.eval()
        with torch.no_grad():
            if d.mode == "text":
                data = d.tensors["val"]
                g = torch.Generator(device="cpu").manual_seed(1234)
                tot, bs = 0.0, min(self.tc["batch_size"], 256)
                for _ in range(16):
                    ix = torch.randint(len(data) - self.block - 1, (bs,), generator=g).to(self.device)
                    pos = ix[:, None] + torch.arange(self.block, device=self.device)
                    tot += float(self.loss(self.model(data[pos]), data[pos + 1]))
                res = {"val_loss": tot / 16, "val_bits_per_char": tot / 16 / math.log(2)}
            elif d.mode == "forecast":
                a, b = d.split_idx["val"]
                j = torch.arange(max(a, self.block), b, device=self.device)
                preds = []
                for s in range(0, len(j), 2048):
                    jj = j[s: s + 2048]
                    pos = (jj - self.block)[:, None] + torch.arange(self.block, device=self.device)
                    preds.append(self.model(d.y[pos][..., None])[:, -1, 0])
                p = torch.cat(preds) if preds else torch.zeros(0, device=self.device)
                mse = float(((p - d.y[j]) ** 2).mean()) if len(j) else math.nan
                res = {"val_loss": mse, "val_rmse": math.sqrt(mse) * d.std if len(j) else math.nan}
            else:
                split = "val" if "val" in d.X else "test"
                X, Y = d.X[split], d.Y[split]
                tot, correct = 0.0, 0
                for s in range(0, len(Y), 2048):
                    out = self.model(self.rows_input(X[s: s + 2048]))
                    tot += float(self.loss(out, Y[s: s + 2048])) * len(out)
                    correct += int((out.argmax(1) == Y[s: s + 2048]).sum())
                res = {"val_loss": tot / max(len(Y), 1), "val_accuracy": correct / max(len(Y), 1)}
        self.model.train()
        return res

    def fit(self, epochs: int) -> dict:
        tc = self.tc
        self.model.train()
        best = {"val_loss": math.inf, "epoch": 0, "state": None}
        stale, t0 = 0, time.monotonic()
        for epoch in range(1, epochs + 1):
            tot = 0.0
            for _ in range(self.steps_per_epoch):
                x, y = self.batch()
                loss = self.loss(self.model(x), y)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if tc["grad_clip"]:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc["grad_clip"])
                self.opt.step()
                if self.sched_per_step:
                    self.sched.step()
                tot += float(loss.detach())
            ev = self.evaluate()
            if self.sched is not None and not self.sched_per_step:
                self.sched.step()
            print(f"epoch {epoch}/{epochs}  train_loss {tot / self.steps_per_epoch:.4f}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in ev.items()) + f"  {time.monotonic() - t0:.0f}s")
            if ev["val_loss"] < best["val_loss"] - 1e-6:
                state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                best = {"val_loss": ev["val_loss"], "epoch": epoch, "state": copy.deepcopy(state)}
                stale = 0
            else:
                stale += 1
            if tc["early_stopping"] and stale >= tc["early_stopping"]:
                print(f"early stopping: {stale} epochs without improvement (best was epoch {best['epoch']})")
                break
        if best["state"] is not None:  # keep the epoch with the best validation loss
            self.model.load_state_dict({k: v.to(self.device) for k, v in best["state"].items()})
        return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", default=str(HERE / "retrained"), help="folder for the new model (default: retrained)")
    ap.add_argument("--epochs", type=int, default=None, help="override the number of epochs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = CONFIG
    d = load(a.data, cfg, a.device)
    tr = Trainer(cfg, d, a.device)
    print(f"{cfg['model']['arch']}: {sum(p.numel() for p in tr.model.parameters()):,} parameters on {a.device}")
    epochs = a.epochs or cfg["train"]["epochs"]
    if a.epochs:
        tr.tc = {**tr.tc, "epochs": epochs}
        tr.sched, tr.sched_per_step = tr._scheduler()
    best = tr.fit(epochs)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for src in HERE.iterdir():
        if src.is_file() and src.suffix in (".py", ".txt", ".md", ".json") and src.name != "model_meta.json":
            if src.resolve() != (out / src.name).resolve():
                shutil.copy2(src, out / src.name)
    torch.save({k: v.detach().cpu() for k, v in tr.model.state_dict().items()}, out / "weights.pt")
    meta = {"mode": d.mode, "model": cfg["model"], "block": tr.block, "n_in": d.n_in, "n_out": d.n_out,
            "vocab": d.vocab, "classes": d.classes, "mean": d.mean, "std": d.std, "column": d.column,
            "img_shape": d.img_shape, "best_epoch": best["epoch"]}
    (out / "model_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
