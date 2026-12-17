"""Trains the network again, outside ML Lab, the way the lab trained it.

    python train.py DATA [--out retrained] [--epochs N] [--device cpu|cuda|mps]

DATA
    tables  a CSV, TSV or Parquet file with the same columns (the target column included)
    images  a folder with one subfolder per class (the subfolder names are the class names), or an .npz file
            with `images` (N, H, W, C) uint8 and `labels` (N,) class indices

Everything else comes from train_config.json, written by the lab from this run: the data recipe (which columns,
how missing values, scaling and categories were handled, the validation and test shares and their seed) and the
training settings (optimizer, learning rate, scheduler, epochs, batch size, loss, regularization, early stopping,
augmentation). Edit it to try other settings.

The result is a complete copy of this folder in --out, with new weights.pt, model_meta.json and preprocess.json,
so `python predict.py` there uses the new model. The same data and seed give the same split; the weights can still
differ slightly from the lab's (GPU arithmetic is not exactly repeatable, and the lab lets you change the learning
rate while it trains).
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
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import Net  # noqa: E402

CONFIG = json.loads((HERE / "train_config.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self):
        self.X: dict[str, np.ndarray] = {}
        self.y: dict[str, np.ndarray] = {}
        self.spec: dict | None = None
        self.mean = self.std = None
        self.y_mean, self.y_std = 0.0, 1.0


def load_table(path: str, cfg: dict) -> Data:
    import fit_tabular as F
    import pandas as pd

    r = cfg["recipe"]
    df = (pd.read_parquet(path) if path.endswith(".parquet")
          else pd.read_csv(path, sep="\t" if path.endswith((".tsv", ".tab")) else ","))
    if cfg["max_rows"] and len(df) > cfg["max_rows"]:
        df = df.sample(cfg["max_rows"], random_state=cfg["seed"]).reset_index(drop=True)
    target, num, cat = cfg["target"], cfg["numeric"], cfg["categorical"]
    missing_cols = [c for c in [*num, *cat, target] if c not in df.columns]
    if missing_cols:
        sys.exit(f"{path} has no column {', '.join(missing_cols)}")
    work = df[[*num, *cat, target]]
    work = work[work[target].notna()]
    if r["missing"] == "drop":
        work = work.dropna()
    if cfg["task"] == "classification":
        index = {c: i for i, c in enumerate(cfg["classes"])}
        labels = work[target].astype("string")
        known = labels.isin(list(index))
        if not known.all():
            print(f"{int((~known).sum())} rows have a class the model does not know and are left out")
            work, labels = work[known.to_numpy()], labels[known]
        y = labels.map(index).to_numpy(np.int64)
    else:
        y = pd.to_numeric(work[target], errors="coerce").to_numpy(np.float32)
    work = work.reset_index(drop=True)
    splits = F.split_indices(len(work), y if cfg["task"] == "classification" else None, r["val"], r["test"],
                             r["seed"], r["stratify"])
    ct, spec = F.fit(work.iloc[splits["train"]], num, cat, r["missing"], r["scaling"], cfg["onehot"])
    d = Data()
    d.spec = spec
    for k, ix in splits.items():
        d.X[k] = np.asarray(ct.transform(F.cast(work.iloc[ix], num, cat)), dtype=np.float32)
        d.y[k] = y[ix]
    if cfg["task"] == "regression":
        d.y_mean = float(d.y["train"].mean())
        d.y_std = float(d.y["train"].std()) or 1.0
    return d


def load_images(path: str, cfg: dict) -> Data:
    import fit_tabular as F

    c, h, w = cfg["input_shape"]
    p = Path(path)
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        x, y = z["images"], z["labels"].astype(np.int64)
        if x.ndim == 3:
            x = x[..., None]
    else:
        from PIL import Image

        index = {name: i for i, name in enumerate(cfg["classes"])}
        xs, ys = [], []
        for sub in sorted(q for q in p.iterdir() if q.is_dir()):
            if sub.name not in index:
                print(f"folder {sub.name} is not one of the model's classes; left out")
                continue
            for f in sorted(sub.iterdir()):
                try:
                    img = Image.open(f).convert("L" if c == 1 else "RGB").resize((w, h))
                except OSError:
                    continue
                a = np.asarray(img, dtype=np.uint8)
                xs.append(a[:, :, None] if a.ndim == 2 else a)
                ys.append(index[sub.name])
        if not xs:
            sys.exit(f"no images found in {path}")
        x, y = np.stack(xs), np.asarray(ys, dtype=np.int64)
    if x.shape[1:] != (h, w, c):
        sys.exit(f"the images are {x.shape[1:]}, the network reads {(h, w, c)} (height, width, channels)")
    r = cfg["recipe"]
    idx = np.arange(len(y))
    if cfg["max_rows"] and len(idx) > cfg["max_rows"]:
        from sklearn.model_selection import train_test_split

        idx, _ = F.tts(train_test_split, idx, y, len(idx) - cfg["max_rows"], cfg["seed"])
        idx = np.sort(idx)
    rel = F.split_indices(len(idx), y[idx] if r["stratify"] else None, r["val"], r["test"], r["seed"], r["stratify"])
    d = Data()
    for k, ix in rel.items():
        sel = np.sort(idx[ix])
        d.X[k] = np.ascontiguousarray(x[sel].transpose(0, 3, 1, 2))
        d.y[k] = y[sel]
    sample = d.X["train"][:: max(1, len(d.X["train"]) // 10000)].astype(np.float32) / 255
    d.mean = [round(float(v), 5) for v in sample.mean(axis=(0, 2, 3))]
    d.std = [round(float(v), 5) or 1.0 for v in sample.std(axis=(0, 2, 3))]
    return d


# ---------------------------------------------------------------------------------------------- training
def optimizer(model: nn.Module, t: dict):
    p = model.parameters()
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(p, lr=t["lr"], weight_decay=t["weight_decay"])
    if t["optimizer"] == "momentum":
        return torch.optim.SGD(p, lr=t["lr"], momentum=t["momentum"], nesterov=True, weight_decay=t["weight_decay"])
    if t["optimizer"] == "adam":
        return torch.optim.Adam(p, lr=t["lr"], weight_decay=t["weight_decay"])
    if t["optimizer"] == "adamw":
        return torch.optim.AdamW(p, lr=t["lr"], weight_decay=t["weight_decay"])
    return torch.optim.RMSprop(p, lr=t["lr"], momentum=t["momentum"], weight_decay=t["weight_decay"])


def scheduler(opt, t: dict, steps_per_epoch: int):
    """(scheduler or None, steps after every batch?)"""
    s = torch.optim.lr_scheduler
    if t["scheduler"] == "step":
        return s.StepLR(opt, step_size=t["step_size"], gamma=t["gamma"]), False
    if t["scheduler"] == "cosine":
        return s.CosineAnnealingLR(opt, T_max=t["epochs"]), False
    if t["scheduler"] == "onecycle":
        return s.OneCycleLR(opt, max_lr=t["lr"], total_steps=t["epochs"] * steps_per_epoch), True
    if t["scheduler"] == "plateau":
        return s.ReduceLROnPlateau(opt, factor=t["gamma"], patience=2), False
    return None, False


def train(data: Data, cfg: dict, device: str, epochs: int | None) -> tuple[nn.Module, dict]:
    t = dict(cfg["train"])
    if epochs:
        t["epochs"] = epochs
    seed = cfg["seed"]  # the network's seed (the split has its own, in the recipe)
    torch.manual_seed(seed)
    np.random.seed(seed)  # augmentation offsets
    model = Net().to(device)
    classification = cfg["task"] == "classification"
    image = cfg["kind"] == "image"
    gen = torch.Generator(device="cpu").manual_seed(seed)

    X = {k: torch.from_numpy(v).to(device, torch.uint8 if image else torch.float32) for k, v in data.X.items()}
    Y = {k: torch.from_numpy(v).to(device, torch.int64 if classification else torch.float32)
         for k, v in data.y.items()}
    if image:
        mean = torch.tensor(data.mean, device=device).view(1, -1, 1, 1)
        std = torch.tensor(data.std, device=device).view(1, -1, 1, 1)

    def prep(xb, training: bool):
        if not image:
            return xb
        x = xb.float().div_(255)
        if training and t["augment"] != "none":
            if "flip" in t["augment"]:  # mirror half the images left to right
                mask = torch.rand(x.shape[0], device=x.device) < 0.5
                x = torch.where(mask.view(-1, 1, 1, 1), x.flip(3), x)
            if "shift" in t["augment"]:  # move the batch a few pixels (edges repeated)
                pad = max(1, x.shape[-1] // 8)
                xp = nn.functional.pad(x, (pad, pad, pad, pad), mode="replicate")
                dx, dy = (int(v) for v in np.random.randint(0, 2 * pad + 1, 2))
                x = xp[:, :, dy: dy + x.shape[2], dx: dx + x.shape[3]]
        return (x - mean) / std

    def target(yb):
        return yb if classification else ((yb - data.y_mean) / data.y_std).unsqueeze(1)

    loss_name = t["loss"] if t["loss"] != "auto" else ("cross_entropy" if classification else "mse")
    loss_fn = {"cross_entropy": nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"]), "mse": nn.MSELoss(),
               "mae": nn.L1Loss(), "huber": nn.HuberLoss()}[loss_name]
    weighted = [m for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]

    def evaluate(split: str) -> dict:
        model.eval()
        x, y = X[split], Y[split]
        tot, correct, sse = 0.0, 0, 0.0
        with torch.no_grad():
            for s in range(0, len(x), 2048):
                out = model(prep(x[s: s + 2048], False))
                yb = y[s: s + 2048]
                tot += float(loss_fn(out, target(yb))) * len(yb)
                if classification:
                    correct += int((out.argmax(1) == yb).sum())
                else:
                    sse += float(((out[:, 0] * data.y_std + data.y_mean - yb) ** 2).sum())
        model.train()
        res = {f"{split}_loss": tot / len(x)}
        if classification:
            res[f"{split}_acc"] = correct / len(x)
        else:
            res[f"{split}_r2"] = 1 - sse / len(x) / (float(y.float().var()) or 1.0)
        return res

    n = len(X["train"])
    bs = min(t["batch_size"], n)
    opt = optimizer(model, t)
    sched, per_step = scheduler(opt, t, max(1, math.ceil(n / bs)))
    best = {"val_loss": math.inf, "epoch": 0, "state": None}
    stale = 0
    t0 = time.monotonic()
    model.train()
    for epoch in range(1, t["epochs"] + 1):
        perm = torch.randperm(n, generator=gen).to(device)
        run_loss, run_n = 0.0, 0
        for s in range(0, n, bs):
            idx = perm[s: s + bs]
            out = model(prep(X["train"][idx], True))
            loss = loss_fn(out, target(Y["train"][idx]))
            total = loss + t["l1"] * sum(m.weight.abs().sum() for m in weighted) if t["l1"] else loss
            opt.zero_grad(set_to_none=True)
            total.backward()
            if t["grad_clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            if per_step:
                sched.step()
            run_loss += float(loss.detach()) * len(idx)
            run_n += len(idx)
        ev = evaluate("val") if "val" in X else {}
        line = f"epoch {epoch:>3}  train loss {run_loss / run_n:.4f}" + "".join(
            f"  {k.replace('_', ' ')} {v:.4f}" for k, v in ev.items())
        print(line, flush=True)
        monitor = ev.get("val_loss", run_loss / run_n)
        if sched is not None and not per_step:
            sched.step(monitor) if t["scheduler"] == "plateau" else sched.step()
        if ev and monitor < best["val_loss"] - 1e-6:
            best = {"val_loss": monitor, "epoch": epoch,
                    "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})}
            stale = 0
        else:
            stale += 1
        if t["early_stopping"] and ev and stale >= t["early_stopping"]:
            print(f"early stopping: {stale} epochs without a better validation loss (best: epoch {best['epoch']})")
            break
    if best["state"] is not None:  # keep the weights of the best validation epoch, as the lab does
        model.load_state_dict({k: v.to(device) for k, v in best["state"].items()})
    report = {"seconds": round(time.monotonic() - t0, 1), "best_epoch": best["epoch"] or None}
    for split in ("val", "test"):
        if split in X:
            report.update(evaluate(split))
    return model.eval(), report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", default=str(HERE / "retrained"), help="folder for the new model (default: retrained)")
    ap.add_argument("--epochs", type=int, help="override the number of epochs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    cfg = CONFIG
    data = load_table(a.data, cfg) if cfg["kind"] == "tabular" else load_images(a.data, cfg)
    print(f"{len(data.X['train'])} training rows" + "".join(f", {len(v)} {k}" for k, v in data.X.items()
                                                             if k != "train") + f" · device {a.device}")
    model, report = train(data, cfg, a.device, a.epochs)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in HERE.iterdir():  # the code and settings travel with the new weights
        if f.is_file() and f.suffix in (".py", ".txt", ".md") or f.name == "train_config.json":
            if f.resolve() != (out / f.name).resolve():
                shutil.copy2(f, out / f.name)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "weights.pt")
    meta = json.loads((HERE / "model_meta.json").read_text(encoding="utf-8"))
    meta.update(y_mean=data.y_mean, y_std=data.y_std, mean=data.mean, std=data.std, retrained=report)
    (out / "model_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if data.spec is not None:
        (out / "preprocess.json").write_text(json.dumps(data.spec, indent=1), encoding="utf-8")
    print(json.dumps(report))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
