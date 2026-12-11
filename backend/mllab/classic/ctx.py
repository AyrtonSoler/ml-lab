"""Shared runtime for classic algorithms: visible steps, boundary frames and live metrics."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from ..telemetry import Telemetry
from .data import GRID, Data, View


class Ctx:
    def __init__(self, data: Data, view: View, tel: Telemetry, params, seed: int, delay_ms: int, device: str):
        self.data = data
        self.view = view
        self.tel = tel
        self.p = params
        self.seed = seed
        self.delay = delay_ms / 1000
        self.device = device
        self._grid: np.ndarray | None = None
        self.n_jobs = 4  # bounded: the host stays responsive

    # ------------------------------------------------------------------ data shortcuts
    @property
    def Xtr(self) -> np.ndarray:  # noqa: N802
        return self.data.X["train"]

    @property
    def ytr(self) -> np.ndarray | None:
        return self.data.y.get("train")

    @property
    def Xva(self) -> np.ndarray | None:  # noqa: N802
        return self.data.X.get("val")

    @property
    def yva(self) -> np.ndarray | None:
        return self.data.y.get("val")

    @property
    def classification(self) -> bool:
        return self.data.task == "classification"

    @property
    def n_classes(self) -> int:
        return len(self.data.classes or [])

    # ------------------------------------------------------------------ pacing
    def step(self, force_wait: bool = True) -> None:
        """End of a visible step: apply UI commands (pause/stop) and wait so humans can follow."""
        self.tel.poll()
        if self.delay and force_wait:
            end = time.monotonic() + self.delay
            while time.monotonic() < end:
                time.sleep(min(0.05, end - time.monotonic()))
                self.tel.poll()

    def metric(self, step: int, **values: float) -> None:
        self.tel.metric(step, **{k: v for k, v in values.items() if v is not None and np.isfinite(v)})

    # ------------------------------------------------------------------ frames
    @property
    def grid(self) -> np.ndarray:
        if self._grid is None:
            self._grid = self.view.grid() if self.view.mode != "curve" else self.view.curve_x()
        return self._grid

    def frame(
        self,
        step: int,
        predict: Callable[[np.ndarray], np.ndarray],
        proba: Callable[[np.ndarray], np.ndarray] | None = None,
        force: bool = False,
        label: str = "",
        as_classes: bool = False,
    ) -> None:
        """Decision regions (classification), value heatmap (regression 2D) or curve (regression 1D)."""
        if not (force or self.tel.due("boundary", hz=8)):
            return
        g = self.grid
        payload: dict = {"step": step, "label": label}
        if self.view.mode == "curve" and as_classes:
            return
        if self.view.mode == "curve":
            payload["curve"] = {"x": np.round(g[:, 0], 5).tolist(), "y": np.round(predict(g), 5).tolist()}
        elif self.classification or as_classes:
            if proba is not None:
                pr = proba(g)
                cls, conf = pr.argmax(1), pr.max(1)
                k = max(self.n_classes, 2)
                conf = (conf - 1 / k) / (1 - 1 / k)  # 0 at chance, 1 at certainty
            else:
                cls, conf = predict(g).astype(int), np.ones(len(g))
            payload.update(
                size=GRID, cls=cls.astype(np.uint8).tolist(), conf=(np.clip(conf, 0, 1) * 255).astype(np.uint8).tolist()
            )
        else:
            v = predict(g)
            lo, hi = float(np.min(v)), float(np.max(v))
            payload.update(
                size=GRID, value=((v - lo) / ((hi - lo) or 1) * 255).astype(np.uint8).tolist(), vmin=lo, vmax=hi
            )
        self.tel.send("boundary", payload)

    def clusters(
        self, step: int, labels: np.ndarray, centers: np.ndarray | None, idx: np.ndarray, force: bool = False
    ) -> None:
        """Cluster assignment of the drawn (sampled) training points + centroids in view space."""
        if not (force or self.tel.due("clusters", hz=8)):
            return
        pts = self.view.to2d(self.Xtr[idx]) if self.view.d >= 2 else np.c_[self.Xtr[idx, 0], np.zeros(len(idx))]
        payload = {
            "step": step,
            "x": np.round(pts[:, 0], 5).tolist(),
            "y": np.round(pts[:, 1], 5).tolist(),
            "labels": labels[idx].astype(int).tolist(),
        }
        if centers is not None:
            c2 = self.view.to2d(centers) if self.view.d >= 2 else np.c_[centers[:, 0], np.zeros(len(centers))]
            payload["centers"] = np.round(c2, 5).tolist()
        self.tel.send("clusters", payload)
