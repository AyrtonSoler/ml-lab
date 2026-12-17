"""Datasets as tensors for neural network jobs.

Tabular data goes through the same preparation recipe as the classic models (imputation, scaling and encoding
fitted on train only). Images stay uint8 on the device (4x smaller than float, MNIST is 55 MB) and are normalized
per batch with mean/std computed on the training split only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..datasets.prepare import Recipe, _split_indices, _tts


@dataclass
class NNData:
    kind: str  # tabular | image
    task: str  # classification | regression
    classes: list[str] | None
    input_shape: tuple[int, ...]  # without batch: (F,) or (C, H, W)
    X: dict[str, np.ndarray] = field(default_factory=dict)  # tabular: float32 (N, F); images: uint8 (N, C, H, W)
    y: dict[str, np.ndarray] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    mean: list[float] | None = None  # image normalization (train split)
    std: list[float] | None = None
    y_mean: float = 0.0  # regression target standardization (train split)
    y_std: float = 1.0
    target: str | None = None  # tabular: the column being predicted
    transform: dict = field(default_factory=dict)  # tabular: the fitted preparation as data (datasets/prepare.py)

    @property
    def n_out(self) -> int:
        return len(self.classes or []) if self.task == "classification" else 1


def image_splits(y: np.ndarray, predefined: np.ndarray | None, recipe: Recipe, max_rows: int | None,
                 seed: int) -> dict[str, np.ndarray]:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    if max_rows and len(idx) > max_rows:
        idx, _ = _tts(train_test_split, idx, y, len(idx) - max_rows, seed)
        idx = np.sort(idx)
    if recipe.use_predefined_split and predefined is not None:
        sp = predefined[idx]
        train_all, test = idx[sp == 0], idx[sp == 1]
        if recipe.val > 0:
            train, val = _tts(train_test_split, train_all, y[train_all] if recipe.stratify else None, recipe.val, seed)
        else:
            train, val = train_all, np.array([], dtype=int)
        out = {"train": train, "val": val, "test": test}
    else:
        rel = _split_indices(len(idx), y[idx] if recipe.stratify else None, recipe)
        out = {k: idx[v] for k, v in rel.items()}
    return {k: np.sort(v) for k, v in out.items() if len(v)}


def load(inputs: dict, recipe: Recipe, max_rows: int | None, seed: int) -> NNData:
    folder = Path(inputs["dataset_dir"])
    meta = inputs.get("meta", {})
    if inputs["dataset_kind"] == "tabular":
        import pandas as pd

        from ..datasets.prepare import prepare_tabular

        df = pd.read_parquet(folder / "data.parquet")
        if max_rows and len(df) > max_rows:
            df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
        if recipe.target is None and meta.get("target"):
            recipe = recipe.model_copy(update={"target": meta["target"]})
        if not recipe.target:
            raise ValueError("choose a target column to train a network")
        p = prepare_tabular(df, recipe)
        d = NNData("tabular", p.task, p.classes, (p.X["train"].shape[1],), p.X, p.y, p.feature_names,
                   target=recipe.target, transform=p.transform)
        if p.task == "regression":
            d.y_mean = float(p.y["train"].mean())
            d.y_std = float(p.y["train"].std()) or 1.0
        return d

    x = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)  # (N, H, W, C) uint8
    y = np.load(folder / "labels.npy", allow_pickle=False).astype(np.int64)
    sp_path = folder / "split.npy"
    predefined = np.load(sp_path, allow_pickle=False) if sp_path.exists() else None
    splits = image_splits(y, predefined, recipe, max_rows, seed)
    h, w, c = x.shape[1:]
    d = NNData("image", "classification", list(meta.get("classes") or [str(i) for i in range(int(y.max()) + 1)]),
               (c, h, w))
    for k, ix in splits.items():
        d.X[k] = np.ascontiguousarray(np.asarray(x[ix]).transpose(0, 3, 1, 2))
        d.y[k] = y[ix]
    sample = d.X["train"][:: max(1, len(d.X["train"]) // 10000)].astype(np.float32) / 255
    d.mean = [round(float(v), 5) for v in sample.mean(axis=(0, 2, 3))]
    d.std = [round(float(v), 5) or 1.0 for v in sample.std(axis=(0, 2, 3))]
    return d
