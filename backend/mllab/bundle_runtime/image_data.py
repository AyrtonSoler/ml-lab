"""Image datasets as ML Lab reads them: from a folder with one subfolder per class, or an .npz file with `images`
(N, H, W, C) uint8, `labels` and, optionally, `split` (0 = train, 1 = test, as MNIST and CIFAR ship them). Then the
same train / validation / test split and the per-channel mean and standard deviation the lab uses.
Needs numpy, scikit-learn, and Pillow for image files."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__:  # inside ML Lab
    from .fit_tabular import split_indices, tts
else:  # in an exported folder
    from fit_tabular import split_indices, tts


def read(path: str | Path, classes: list[str], shape_hwc) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(images (N, H, W, C) uint8, labels, predefined split or None)."""
    h, w, c = shape_hwc
    p = Path(path)
    split = None
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        x, y = z["images"], z["labels"].astype(np.int64)
        split = z["split"] if "split" in z.files else None
        if x.ndim == 3:
            x = x[..., None]
    else:
        from PIL import Image

        index = {name: i for i, name in enumerate(classes)}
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
    if tuple(x.shape[1:]) != tuple(shape_hwc):
        sys.exit(f"the images are {x.shape[1:]}, the model reads {tuple(shape_hwc)} (height, width, channels)")
    return x, y, split


def splits(y: np.ndarray, predefined: np.ndarray | None, recipe: dict, max_rows: int | None,
           seed: int) -> dict[str, np.ndarray]:
    """Indices of each split. max_rows keeps a stratified sample first (drawn with `seed`)."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    if max_rows and len(idx) > max_rows:
        idx, _ = tts(train_test_split, idx, y, len(idx) - max_rows, seed)
        idx = np.sort(idx)
    if recipe.get("use_predefined_split", True) and predefined is not None:
        sp = predefined[idx]
        train_all, test = idx[sp == 0], idx[sp == 1]
        if recipe["val"] > 0:
            train, val = tts(train_test_split, train_all, y[train_all] if recipe["stratify"] else None,
                             recipe["val"], seed)
        else:
            train, val = train_all, np.array([], dtype=int)
        out = {"train": train, "val": val, "test": test}
    else:
        rel = split_indices(len(idx), y[idx] if recipe["stratify"] else None, recipe["val"], recipe["test"],
                            recipe["seed"], recipe["stratify"])
        out = {k: idx[v] for k, v in rel.items()}
    return {k: np.sort(v) for k, v in out.items() if len(v)}


def stats(train: np.ndarray) -> tuple[list[float], list[float]]:
    """Per-channel mean and standard deviation of training images (N, C, H, W) uint8, in [0, 1]."""
    sample = train[:: max(1, len(train) // 10000)].astype(np.float32) / 255
    return ([round(float(v), 5) for v in sample.mean(axis=(0, 2, 3))],
            [round(float(v), 5) or 1.0 for v in sample.std(axis=(0, 2, 3))])


def load(path: str | Path, classes: list[str], shape_hwc, recipe: dict, max_rows: int | None, seed: int):
    """(X {split: (N, C, H, W) uint8}, y {split: labels}, mean, std)."""
    x, y, predefined = read(path, classes, shape_hwc)
    X, Y = {}, {}
    for k, ix in splits(y, predefined, recipe, max_rows, seed).items():
        X[k] = np.ascontiguousarray(np.asarray(x[ix]).transpose(0, 3, 1, 2))
        Y[k] = y[ix]
    mean, std = stats(X["train"])
    return X, Y, mean, std
