"""Predictions with the exported network.

In Python:
    from predict import Predictor
    p = Predictor()                       # loads model.py + weights.pt from this folder
    p.predict(rows)                       # class names, or numbers for regression
    p.predict_proba(rows)                 # one column per class (classification)

`rows` is what the model reads:
    tables  a pandas DataFrame, a dict of columns, or a list of dicts, with the original column names; missing
            values, text categories and the target column are fine (the target is ignored)
    images  file paths, PIL images, or a uint8 array (N, H, W, C) or (H, W, C); resized to the model's size

From a terminal:
    python predict.py data.csv            # one prediction per row (CSV, TSV or Parquet)
    python predict.py photo.png more.jpg  # one prediction per image
    add --proba for the probability of every class
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the sibling modules load from any working directory

from model import load_model  # noqa: E402

META = json.loads((HERE / "model_meta.json").read_text(encoding="utf-8"))


class Predictor:
    def __init__(self, folder: str | Path = HERE, device: str = "cpu"):
        folder = Path(folder)
        self.meta = json.loads((folder / "model_meta.json").read_text(encoding="utf-8"))
        self.device = device
        self.net = load_model(folder / "weights.pt", device)
        self.classes: list[str] | None = self.meta.get("classes")
        self.spec = None
        if self.meta["kind"] == "tabular":
            import preprocess

            self.spec = preprocess.load_spec(folder / "preprocess.json")

    # ------------------------------------------------------------------ inputs
    def prepare(self, rows) -> torch.Tensor:
        """Raw rows or images -> the tensor the network reads."""
        if self.meta["kind"] == "tabular":
            import preprocess

            return torch.from_numpy(preprocess.transform(self.spec, rows))
        c, h, w = self.meta["input_shape"]
        x = _images(rows, c, h, w).astype(np.float32) / 255  # (N, H, W, C) in [0, 1]
        x = torch.from_numpy(x).permute(0, 3, 1, 2)
        mean = torch.tensor(self.meta["mean"]).view(1, c, 1, 1)
        std = torch.tensor(self.meta["std"]).view(1, c, 1, 1)
        return (x - mean) / std

    # ------------------------------------------------------------------ outputs
    def outputs(self, rows) -> np.ndarray:
        """The network's raw outputs: logits (classification) or the standardized value (regression)."""
        x = self.prepare(rows)
        out = []
        with torch.no_grad():
            for s in range(0, len(x), 1024):
                out.append(self.net(x[s: s + 1024].to(self.device)).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, self.meta["n_out"]), np.float32)

    def predict_proba(self, rows) -> np.ndarray:
        if self.meta["task"] != "classification":
            raise ValueError("this network predicts numbers, not classes")
        z = self.outputs(rows)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, rows) -> list:
        if self.meta["task"] == "classification":
            return [self.classes[i] for i in self.predict_proba(rows).argmax(axis=1)]
        out = self.outputs(rows)[:, 0]
        return (out * self.meta["y_std"] + self.meta["y_mean"]).tolist()


def _images(items, c: int, h: int, w: int) -> np.ndarray:
    """File paths, PIL images or arrays -> uint8 (N, H, W, C)."""
    if isinstance(items, np.ndarray) and items.dtype == np.uint8 and items.ndim in (3, 4):
        arr = items[None] if items.ndim == 3 else items
        if arr.shape[1:3] == (h, w) and arr.shape[3] == c:
            return arr
        items = list(arr)
    if not isinstance(items, (list, tuple)):
        items = [items]
    from PIL import Image

    out = []
    for it in items:
        img = it if isinstance(it, Image.Image) else (
            Image.fromarray(np.asarray(it).squeeze()) if isinstance(it, np.ndarray) else Image.open(it))
        img = img.convert("L" if c == 1 else "RGB").resize((w, h))
        a = np.asarray(img, dtype=np.uint8)
        out.append(a[:, :, None] if a.ndim == 2 else a)
    return np.stack(out)


def _read_table(path: str):
    import pandas as pd

    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if path.endswith((".tsv", ".tab")) else ",")


def main(argv: list[str]) -> None:
    proba = "--proba" in argv
    paths = [a for a in argv if a != "--proba"]
    if not paths:
        sys.exit(__doc__)
    p = Predictor()
    rows = _read_table(paths[0]) if p.meta["kind"] == "tabular" else paths
    names = [str(i) for i in range(len(rows))] if p.meta["kind"] == "tabular" else paths
    if proba and p.meta["task"] == "classification":
        pr = p.predict_proba(rows)
        print("row," + ",".join(p.classes))
        for n, row in zip(names, pr, strict=True):
            print(n + "," + ",".join(f"{v:.4f}" for v in row))
    else:
        print("row,prediction")
        for n, v in zip(names, p.predict(rows), strict=True):
            print(f"{n},{v}")


if __name__ == "__main__":
    main(sys.argv[1:])
