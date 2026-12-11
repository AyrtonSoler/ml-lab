"""Dataset profiling: per-column statistics, histograms, correlations and target summary."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HIST_BINS = 30
TOP_VALUES = 20
MAX_CORR_COLS = 40
CLASSIFICATION_MAX_CLASSES = 30


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, 6)


def column_kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    nun = s.nunique(dropna=True)
    if nun <= max(50, len(s) // 20):
        return "categorical"
    return "text"


def task_for(s: pd.Series) -> str:
    kind = column_kind(s)
    if kind in ("categorical", "boolean", "text"):
        return "classification"
    nun = s.nunique(dropna=True)
    if pd.api.types.is_integer_dtype(s) and nun <= CLASSIFICATION_MAX_CLASSES:
        return "classification"
    if nun <= 2:
        return "classification"
    return "regression"


def profile_tabular(df: pd.DataFrame, target: str | None) -> dict:
    cols = []
    for c in df.columns:
        s = df[c]
        kind = column_kind(s)
        info: dict[str, Any] = {"name": c, "kind": kind, "dtype": str(s.dtype),
                                "missing": int(s.isna().sum()), "unique": int(s.nunique(dropna=True))}
        if kind == "numeric":
            v = s.dropna().astype(float)
            v = v[np.isfinite(v)]
            if len(v):
                q = v.quantile([0.25, 0.5, 0.75])
                counts, edges = np.histogram(v, bins=min(HIST_BINS, max(1, int(v.nunique()))))
                info.update(mean=_num(v.mean()), std=_num(v.std()), min=_num(v.min()), q25=_num(q[0.25]),
                            median=_num(q[0.5]), q75=_num(q[0.75]), max=_num(v.max()),
                            hist={"counts": counts.tolist(), "edges": [_num(e) for e in edges]})
        else:
            vc = s.astype("string").value_counts(dropna=True)
            top = vc.head(TOP_VALUES)
            info["top"] = [{"value": str(k), "count": int(n)} for k, n in top.items()]
            info["others"] = int(vc.iloc[TOP_VALUES:].sum()) if len(vc) > TOP_VALUES else 0
        cols.append(info)

    numeric = [c["name"] for c in cols if c["kind"] == "numeric"][:MAX_CORR_COLS]
    corr = None
    if len(numeric) >= 2:
        m = df[numeric].astype(float).corr().round(4)
        corr = {"columns": numeric, "matrix": [[_num(x) for x in row] for row in m.to_numpy()]}

    tgt = None
    if target and target in df.columns:
        task = task_for(df[target])
        tgt = {"name": target, "task": task}
        if task == "classification":
            vc = df[target].astype("string").value_counts(dropna=True)
            tgt["classes"] = [{"value": str(k), "count": int(n)} for k, n in vc.head(100).items()]
    return {"kind": "tabular", "rows": int(df.shape[0]), "columns": cols, "correlation": corr, "target": tgt}


def profile_images(folder: Path, meta: dict) -> dict:
    x = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(folder / "labels.npy", allow_pickle=False)
    sample = np.asarray(x[np.linspace(0, len(x) - 1, min(len(x), 2000)).astype(int)], dtype=np.float32) / 255
    counts = np.bincount(y, minlength=len(meta.get("classes", [])))
    out = {
        "kind": "image", "rows": int(len(x)), "shape": list(x.shape[1:]),
        "classes": [{"value": n, "count": int(counts[i]) if i < len(counts) else 0}
                    for i, n in enumerate(meta.get("classes", []))],
        "pixel_mean": [round(float(v), 4) for v in sample.mean(axis=(0, 1, 2))],
        "pixel_std": [round(float(v), 4) for v in sample.std(axis=(0, 1, 2))],
    }
    split_path = folder / "split.npy"
    if split_path.exists():
        sp = np.load(split_path, allow_pickle=False)
        out["split"] = {"train": int((sp == 0).sum()), "test": int((sp == 1).sum())}
    return out


def profile_text(folder: Path) -> dict:
    text = (folder / "text.txt").read_text(encoding="utf-8")
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])
    n = len(text)
    probs = np.array([c for _, c in top], dtype=np.float64) / n
    return {
        "kind": "text", "chars": n, "lines": text.count("\n") + 1, "words": len(text.split()),
        "vocab": len(counts), "chars_top": [{"ch": ch, "count": c} for ch, c in top[:120]],
        # entropy of the character distribution = what a model that ignores context could reach (bits/char)
        "unigram_bits": round(float(-(probs * np.log2(probs)).sum()), 3),
        "sample": text[:4000],
    }
