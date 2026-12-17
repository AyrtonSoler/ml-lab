"""Saves a trained classic model as data, for export: see bundle_runtime/classic_save.py (the same code ships in
exported bundles, so a model trained again outside the lab is saved and read the same way)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..bundle_runtime.classic_save import NOT_SAVED, save_model
from .algorithms import Result
from .data import Data

__all__ = ["NOT_SAVED", "save"]


def save(algo: str, res: Result, data: Data, params: Any, folder: Path) -> bool:
    """Writes the model to folder. False when this algorithm has nothing to save."""
    classes = data.classes
    if data.task == "classification" and not classes:  # image folders without class names
        classes = [str(i) for i in range(int(max(v.max() for v in data.y.values())) + 1)]
    return save_model(
        algo, res.model if res else None, folder, task=data.task, classes=classes,
        n_features=int(data.X["train"].shape[1]),
        params=params.model_dump() if hasattr(params, "model_dump") else dict(params or {}),
        first_row=data.X["train"][:1], pre=res.pre if res else None, raw=res.raw if res else None,
        feature_names=data.feature_names if not data.image_shape else None,
        input_info=({"kind": "image", "shape": list(data.image_shape), "scale": "pixels / 255"}
                    if data.image_shape else {"kind": "tabular", "target": data.target}))
