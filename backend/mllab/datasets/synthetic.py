"""2D toy datasets: generators and hand-drawn points. Coordinates are normalized to roughly [-1, 1]."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

Generator = Literal["moons", "circles", "spirals", "blobs", "xor", "gaussian", "linear", "sine", "line"]
REGRESSION = {"sine", "line"}


class SyntheticSpec(BaseModel):
    model_config = {"extra": "forbid"}

    generator: Generator = "moons"
    points: int = Field(400, ge=10, le=20_000)
    classes: int = Field(2, ge=2, le=5)
    noise: float = Field(0.1, ge=0.0, le=1.0)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class DrawnPoint(BaseModel):
    model_config = {"extra": "forbid"}

    x: float = Field(ge=-1.5, le=1.5)
    y: float = Field(ge=-1.5, le=1.5)
    label: int = Field(0, ge=0, le=9)


class DrawnSpec(BaseModel):
    model_config = {"extra": "forbid"}

    points: list[DrawnPoint] = Field(min_length=4, max_length=5000)


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=0)
    return (x / (np.abs(x).max() or 1)).astype(np.float32)


def generate(spec: SyntheticSpec) -> pd.DataFrame:
    from sklearn import datasets as skd

    rng = np.random.default_rng(spec.seed)
    n, k, noise = spec.points, spec.classes, spec.noise
    g = spec.generator
    if g == "moons":
        x, y = skd.make_moons(n, noise=noise, random_state=spec.seed)
    elif g == "circles":
        x, y = skd.make_circles(n, noise=noise, factor=0.5, random_state=spec.seed)
    elif g == "blobs":
        x, y = skd.make_blobs(n, centers=k, cluster_std=0.5 + 2 * noise, random_state=spec.seed)
    elif g == "gaussian":
        x, y = skd.make_gaussian_quantiles(n_samples=n, n_features=2, n_classes=k, random_state=spec.seed)
        x = x + rng.normal(0, noise, x.shape)
    elif g == "xor":
        x = rng.uniform(-1, 1, (n, 2))
        y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(int)
        x = x + rng.normal(0, noise * 0.5, x.shape)
    elif g == "linear":
        x = rng.uniform(-1, 1, (n, 2))
        w = np.array([math.cos(spec.seed), math.sin(spec.seed)])
        y = (x @ w + rng.normal(0, noise, n) > 0).astype(int)
    elif g == "spirals":
        per = n // k
        xs, ys = [], []
        for c in range(k):
            r = np.linspace(0.05, 1.0, per)
            t = np.linspace(c * 2 * math.pi / k, c * 2 * math.pi / k + 1.75 * math.pi, per) + rng.normal(0, noise, per)
            xs.append(np.stack([r * np.sin(t), r * np.cos(t)], axis=1))
            ys.append(np.full(per, c))
        x, y = np.concatenate(xs), np.concatenate(ys)
    elif g == "sine":
        xv = rng.uniform(-1, 1, n)
        return pd.DataFrame({"x": xv.astype(np.float32),
                             "target": (np.sin(3 * xv) + rng.normal(0, noise, n)).astype(np.float32)})
    else:  # line
        xv = rng.uniform(-1, 1, n)
        return pd.DataFrame({"x": xv.astype(np.float32),
                             "target": (0.7 * xv - 0.2 + rng.normal(0, noise, n)).astype(np.float32)})
    x = _normalize(np.asarray(x, dtype=np.float64))
    return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "label": np.asarray(y, dtype=np.int64)})


def from_drawn(spec: DrawnSpec) -> pd.DataFrame:
    labels = sorted({p.label for p in spec.points})
    if len(labels) < 2:
        raise ValueError("dibuja puntos de al menos 2 clases")
    remap = {v: i for i, v in enumerate(labels)}
    return pd.DataFrame({
        "x1": np.array([p.x for p in spec.points], dtype=np.float32),
        "x2": np.array([p.y for p in spec.points], dtype=np.float32),
        "label": np.array([remap[p.label] for p in spec.points], dtype=np.int64),
    })
