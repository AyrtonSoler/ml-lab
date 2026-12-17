"""Predictions with the exported model. Needs numpy (plus XGBoost or LightGBM for those models, and Pillow for
image files).

In Python:
    from predict import Predictor
    p = Predictor()
    p.predict(rows)          # class names; numbers (regression); cluster numbers (k-means); coordinates (PCA)
    p.predict_proba(rows)    # one column per class, for models that give probabilities

`rows` is what the model reads:
    tables  a pandas DataFrame, a dict of columns, or a list of dicts, with the original column names
    images  file paths, PIL images, or a uint8 array (N, H, W, C); resized to the model's size

From a terminal:
    python predict.py data.csv            # one answer per row (CSV, TSV or Parquet)
    python predict.py photo.png           # one answer per image
    add --proba for the probability of every class
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from classic_model import ClassicModel  # noqa: E402


class Predictor:
    def __init__(self, folder: str | Path = HERE):
        folder = Path(folder)
        self.model = ClassicModel.load(folder / "model")
        self.meta = self.model.meta
        self.input = self.meta.get("input", {"kind": "tabular"})
        self.classes = self.model.classes
        self.spec = None
        if self.input["kind"] == "tabular":
            import preprocess

            self.spec = preprocess.load_spec(folder / "preprocess.json")

    def prepare(self, rows) -> np.ndarray:
        """Raw rows or images -> the matrix the model reads."""
        if self.spec is not None:
            import preprocess

            return preprocess.transform(self.spec, rows)
        h, w, c = self.input["shape"]
        return _images(rows, c, h, w).reshape(-1, h * w * c).astype(np.float32) / 255.0

    def predict(self, rows) -> list:
        out = self.model.predict(self.prepare(rows))
        if self.model.kind == "pca":
            return out.tolist()
        if self.model.task == "classification" and self.model.kind != "kmeans":
            return [self.classes[int(i)] for i in out]
        return out.tolist()

    def predict_proba(self, rows) -> np.ndarray:
        return self.model.predict_proba(self.prepare(rows))


def _images(items, c: int, h: int, w: int) -> np.ndarray:
    if isinstance(items, np.ndarray) and items.dtype == np.uint8 and items.ndim in (3, 4):
        arr = items[None] if items.ndim == 3 else items
        if arr.shape[1:] == (h, w, c):
            return arr
        items = list(arr)
    if not isinstance(items, (list, tuple)):
        items = [items]
    from PIL import Image

    out = []
    for it in items:
        img = it if isinstance(it, Image.Image) else (
            Image.fromarray(np.asarray(it).squeeze()) if isinstance(it, np.ndarray) else Image.open(it))
        a = np.asarray(img.convert("L" if c == 1 else "RGB").resize((w, h)), dtype=np.uint8)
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
    rows = _read_table(paths[0]) if p.spec is not None else paths
    names = [str(i) for i in range(len(rows))] if p.spec is not None else paths
    if proba:
        pr = p.predict_proba(rows)
        print("row," + ",".join(p.classes))
        for n, row in zip(names, pr, strict=True):
            print(n + "," + ",".join(f"{v:.4f}" for v in row))
        return
    preds = p.predict(rows)
    if p.model.kind == "pca":
        print("row," + ",".join(f"pc{i + 1}" for i in range(len(preds[0]) if preds else 0)))
        for n, v in zip(names, preds, strict=True):
            print(n + "," + ",".join(f"{x:.5g}" for x in v))
        return
    print("row," + ("cluster" if p.model.kind == "kmeans" else "prediction"))
    for n, v in zip(names, preds, strict=True):
        print(f"{n},{v}")


if __name__ == "__main__":
    main(sys.argv[1:])
