"""Data loading for classic jobs and the 2D "view space" used to draw boundaries, clusters and points.

View space:
  - 2 features  -> the features themselves (exact boundary).
  - 1 feature   -> regression curve (x vs prediction).
  - more        -> PCA(2) fitted on train. The boundary is a *slice* of feature space along the plane of the two
                   principal components (grid points are mapped back with the inverse PCA), and the UI says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.prepare import Recipe, _split_indices, _tts, prepare_tabular

GRID = 64
MAX_POINTS = 2500  # points drawn in the view


@dataclass
class Data:
    task: str  # classification | regression | none
    classes: list[str] | None
    feature_names: list[str]
    X: dict[str, np.ndarray]
    y: dict[str, np.ndarray] = field(default_factory=dict)
    image_shape: list[int] | None = None
    unscale: dict[str, tuple[float, float]] = field(default_factory=dict)  # see Prepared.unscale
    target: str | None = None  # name of the column being predicted
    transform: dict = field(default_factory=dict)  # tabular: the fitted preparation as data (datasets/prepare.py)

    @property
    def has_labels(self) -> bool:
        return "train" in self.y


def load(inputs: dict, recipe: Recipe, max_rows: int, seed: int) -> Data:
    folder = Path(inputs["dataset_dir"])
    if inputs["dataset_kind"] == "tabular":
        df = pd.read_parquet(folder / "data.parquet")
        if len(df) > max_rows:
            df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
        p = prepare_tabular(df, recipe)
        return Data(p.task, p.classes, p.feature_names, p.X, p.y, unscale=p.unscale, target=recipe.target,
                    transform=p.transform)

    # Images: flattened pixels in [0, 1]; subsampled (stratified) to max_rows.
    meta = inputs.get("meta", {})
    x = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(folder / "labels.npy", allow_pickle=False)
    idx = np.arange(len(y))
    split_path = folder / "split.npy"
    predefined = np.load(split_path, allow_pickle=False) if split_path.exists() else None
    if len(idx) > max_rows:
        from sklearn.model_selection import train_test_split

        idx, _ = _tts(train_test_split, idx, y, len(idx) - max_rows, seed)
        idx = np.sort(idx)
    ys = y[idx]
    if recipe.use_predefined_split and predefined is not None:
        sp = predefined[idx]
        train_all, test = np.where(sp == 0)[0], np.where(sp == 1)[0]
        from sklearn.model_selection import train_test_split

        train, val = (
            _tts(train_test_split, train_all, ys[train_all], recipe.val, seed)
            if recipe.val > 0
            else (train_all, np.array([], dtype=int))
        )
        splits = {"train": train, "val": val, "test": test}
    else:
        splits = _split_indices(len(idx), ys if recipe.stratify else None, recipe)
    flat = np.asarray(x[idx], dtype=np.float32).reshape(len(idx), -1) / 255.0
    data = Data(
        "classification",
        list(meta.get("classes", [])),
        [f"px{i}" for i in range(flat.shape[1])],
        {},
        {},
        list(meta.get("shape", [])),
    )
    for k, v in splits.items():
        if len(v):
            data.X[k] = flat[v]
            data.y[k] = ys[v]
    return data


class View:
    """Maps between feature space and the 2D view."""

    def __init__(self, X_train: np.ndarray, seed: int = 0):
        self.d = X_train.shape[1]
        self.pca = None
        if self.d > 2:
            from sklearn.decomposition import PCA

            self.pca = PCA(2, random_state=seed).fit(X_train)
            self.mode = "pca"
            self.axes = ["PC1", "PC2"]
            self.explained = [round(float(v), 4) for v in self.pca.explained_variance_ratio_]
        elif self.d == 2:
            self.mode = "exact"
            self.axes = None
            self.explained = None
        else:
            self.mode = "curve"
            self.axes = None
            self.explained = None
        pts = self.to2d(X_train) if self.d >= 2 else np.c_[X_train[:, 0], np.zeros(len(X_train))]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = (hi - lo) * 0.08 + 1e-6
        self.bounds = [float(lo[0] - pad[0]), float(hi[0] + pad[0]), float(lo[1] - pad[1]), float(hi[1] + pad[1])]

    def to2d(self, X: np.ndarray) -> np.ndarray:
        if self.pca is not None:
            return self.pca.transform(X)
        return X[:, :2]

    def grid(self) -> np.ndarray:
        """GRID×GRID points in feature space, row 0 = top of the image."""
        x0, x1, y0, y1 = self.bounds
        gx, gy = np.meshgrid(np.linspace(x0, x1, GRID), np.linspace(y1, y0, GRID))
        g2 = np.c_[gx.ravel(), gy.ravel()]
        if self.pca is not None:
            return self.pca.inverse_transform(g2).astype(np.float32)
        return g2.astype(np.float32)

    def curve_x(self) -> np.ndarray:
        x0, x1 = self.bounds[0], self.bounds[1]
        return np.linspace(x0, x1, 200, dtype=np.float32)[:, None]


def sample_idx(n: int, k: int, seed: int) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False))


def points_payload(data: Data, view: View, seed: int) -> dict:
    """Training/validation points in view space (sampled), sent once per run."""
    out: dict = {
        "mode": view.mode,
        "bounds": view.bounds,
        "axes": view.axes,
        "explained": view.explained,
        "task": data.task,
        "classes": data.classes,
        "features": data.feature_names[:2] if view.mode == "exact" else data.feature_names[:1],
        "points": [],
    }
    for split in ("train", "val"):
        if split not in data.X:
            continue
        X = data.X[split]
        idx = sample_idx(len(X), MAX_POINTS if split == "train" else MAX_POINTS // 3, seed)
        p2 = view.to2d(X[idx]) if view.d >= 2 else np.c_[X[idx, 0], data.y[split][idx]]
        yv = data.y.get(split)
        out["points"].append(
            {
                "split": split,
                "x": np.round(p2[:, 0], 5).tolist(),
                "y": np.round(p2[:, 1], 5).tolist(),
                "label": (yv[idx].tolist() if data.task == "classification" else np.round(yv[idx], 5).tolist())
                if yv is not None
                else None,
            }
        )
    if view.mode == "curve" and "train" in data.y:
        ys = data.y["train"]
        out["bounds"] = [view.bounds[0], view.bounds[1], float(ys.min()), float(ys.max())]
        pad = (out["bounds"][3] - out["bounds"][2]) * 0.1 + 1e-6
        out["bounds"][2] -= pad
        out["bounds"][3] += pad
    return out
