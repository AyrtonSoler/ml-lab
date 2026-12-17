"""Turns raw rows into the numbers the model was trained on, with the values learned from the training split.

The steps are the ones ML Lab applied while training, in the same order:
  numeric columns      fill missing values, then scale:  (x - sub) / div * mul + add
  categorical columns  one-hot (one 0/1 column per known category; an unseen category is all zeros) or ordinal
                       codes (the category's position; unseen = -1), scaled like numbers. A missing value is a
                       category of its own (null in the list) when the training data had gaps in that column

`preprocess.json` holds those values. Only numpy is needed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def load_spec(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _columns(data: Any, names: list[str]) -> tuple[dict[str, list], int]:
    """Columns by name from a pandas DataFrame, a dict of columns, a list of row dicts or a single row dict."""
    if hasattr(data, "columns") and hasattr(data, "__getitem__"):  # pandas (or polars) DataFrame
        cols = {c: list(data[c]) for c in names if c in data.columns}
        n = len(data)
    elif isinstance(data, dict):
        first = next(iter(data.values()), None)
        if isinstance(first, (list, tuple, np.ndarray)):
            cols, n = {c: list(data[c]) for c in names if c in data}, len(first)
        else:  # one row
            cols, n = {c: [data[c]] for c in names if c in data}, 1
    else:
        rows = list(data)
        cols = {c: [r.get(c) for r in rows] for c in names if any(c in r for r in rows)}
        n = len(rows)
    missing = [c for c in names if c not in cols]
    if missing:
        raise KeyError(f"missing columns: {', '.join(missing)}")
    return cols, n


def _is_missing(v: Any) -> bool:
    """None, NaN, or pandas' NA and NaT (recognized by type name, so pandas is not needed)."""
    if v is None or type(v).__name__ in ("NAType", "NaTType"):
        return True
    return isinstance(v, float) and math.isnan(v)


def _number(v: Any) -> float:
    if _is_missing(v):
        return math.nan
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "false"):
            return 1.0 if s == "true" else 0.0
        return float(s) if s else math.nan
    return float(v)


def _category(v: Any) -> str | None:
    """Categories are compared as text, as in training (pandas' astype("string"))."""
    return None if _is_missing(v) else str(v)


def _scale(x: np.ndarray, s: dict) -> np.ndarray:
    return (x - s.get("sub", 0.0)) / s.get("div", 1.0) * s.get("mul", 1.0) + s.get("add", 0.0)


def transform(spec: dict, data: Any) -> np.ndarray:
    """Raw rows -> float32 matrix (rows, features), the model's input."""
    used = [c["name"] for c in spec["numeric"] + spec["categorical"] if not c.get("dropped")]
    cols, n = _columns(data, used)
    out: list[np.ndarray] = []
    for c in spec["numeric"]:
        if c.get("dropped"):
            continue
        x = np.array([_number(v) for v in cols[c["name"]]], dtype=np.float64)
        x[np.isnan(x)] = c["fill"]
        out.append(_scale(x, c))
    for c in spec["categorical"]:
        if c.get("dropped"):
            continue
        vals = [_category(v) for v in cols[c["name"]]]
        if c["encoding"] == "onehot":
            for cat in c["categories"]:
                out.append(np.array([v == cat for v in vals], dtype=np.float64))
        else:
            index = {cat: i for i, cat in enumerate(c["categories"])}
            codes = np.array([index.get(v, -1) for v in vals], dtype=np.float64)
            out.append(_scale(codes, c))
    if not out:
        return np.zeros((n, 0), dtype=np.float32)
    return np.stack(out, axis=1).astype(np.float32)
