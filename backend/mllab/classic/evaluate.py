"""Final evaluation: metrics, confusion matrix, ROC/PR curves, residuals, feature importance, cluster quality."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .data import Data, sample_idx

MAX_CURVE = 120


def _r(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, 5) if np.isfinite(f) else None


def _thin(a: np.ndarray, b: np.ndarray) -> tuple[list, list]:
    idx = np.unique(np.linspace(0, len(a) - 1, min(len(a), MAX_CURVE)).astype(int))
    return np.round(a[idx], 4).tolist(), np.round(b[idx], 4).tolist()


def classification(data: Data, predict: Callable, proba: Callable | None) -> dict:
    from sklearn import metrics as m

    out: dict = {"type": "classification", "classes": data.classes, "splits": {}}
    eval_split = "test" if "test" in data.X else ("val" if "val" in data.X else "train")
    for split in ("train", "val", "test"):
        if split not in data.X:
            continue
        y, pred = data.y[split], predict(data.X[split]).astype(int)
        out["splits"][split] = {
            "accuracy": _r(m.accuracy_score(y, pred)),
            "balanced_accuracy": _r(m.balanced_accuracy_score(y, pred)),
            "precision": _r(m.precision_score(y, pred, average="macro", zero_division=0)),
            "recall": _r(m.recall_score(y, pred, average="macro", zero_division=0)),
            "f1": _r(m.f1_score(y, pred, average="macro", zero_division=0)),
        }
    y, X = data.y[eval_split], data.X[eval_split]
    pred = predict(X).astype(int)
    k = len(data.classes or [])
    out["eval_split"] = eval_split
    out["confusion"] = m.confusion_matrix(y, pred, labels=list(range(k))).tolist()
    if proba is not None:
        pr = proba(X)
        roc, prc = [], []
        for c in range(k) if k > 2 else [1]:
            yc = (y == c).astype(int)
            if yc.min() == yc.max():
                continue
            fpr, tpr, _ = m.roc_curve(yc, pr[:, c])
            prec, rec, _ = m.precision_recall_curve(yc, pr[:, c])
            fx, fy = _thin(fpr, tpr)
            rx, ry = _thin(rec[::-1], prec[::-1])
            roc.append({"class": c, "auc": _r(m.auc(fpr, tpr)), "fpr": fx, "tpr": fy})
            prc.append({"class": c, "ap": _r(m.average_precision_score(yc, pr[:, c])), "recall": rx, "precision": ry})
        out["roc"], out["pr"] = roc, prc
    return out


def regression(data: Data, predict: Callable) -> dict:
    from sklearn import metrics as m

    out: dict = {"type": "regression", "splits": {}}
    for split in ("train", "val", "test"):
        if split not in data.X:
            continue
        y, p = data.y[split], predict(data.X[split])
        mse = m.mean_squared_error(y, p)
        out["splits"][split] = {
            "r2": _r(m.r2_score(y, p)),
            "mse": _r(mse),
            "rmse": _r(np.sqrt(mse)),
            "mae": _r(m.mean_absolute_error(y, p)),
        }
    eval_split = "test" if "test" in data.X else ("val" if "val" in data.X else "train")
    y, p = data.y[eval_split], predict(data.X[eval_split])
    idx = sample_idx(len(y), 1500, 0)
    res = y - p
    # Rice rule, kept between 8 and 40 bars: a small test set gets a few wide bars instead of a comb.
    bins = int(np.clip(round(2 * len(res) ** (1 / 3)), 8, 40))
    counts, edges = np.histogram(res, bins=bins)
    out.update(
        eval_split=eval_split,
        residuals={"actual": np.round(y[idx], 4).tolist(), "predicted": np.round(p[idx], 4).tolist()},
        residual_hist={"counts": counts.tolist(), "edges": np.round(edges, 4).tolist()},
    )
    return out


def clustering(data: Data, labels: np.ndarray, extra: dict | None = None) -> dict:
    from sklearn import metrics as m

    X = data.X["train"]
    uniq = sorted(set(labels.tolist()) - {-1})
    out: dict = {
        "type": "clustering",
        "n_clusters": len(uniq),
        "noise": int((labels == -1).sum()),
        "sizes": {str(c): int((labels == c).sum()) for c in uniq},
        **(extra or {}),
    }
    mask = labels != -1
    if 1 < len(uniq) < mask.sum():
        idx = sample_idx(int(mask.sum()), 3000, 0)
        out["silhouette"] = _r(m.silhouette_score(X[mask][idx], labels[mask][idx]))
        out["davies_bouldin"] = _r(m.davies_bouldin_score(X[mask], labels[mask]))
    if data.has_labels and data.task == "classification":
        out["ari"] = _r(m.adjusted_rand_score(data.y["train"], labels))
        out["nmi"] = _r(m.normalized_mutual_info_score(data.y["train"], labels))
    return out


def importance(model, data: Data, names: list[str]) -> list[dict] | None:
    """Built-in importances (trees, boosting), |coefficients| (linear) or permutation importance (others)."""
    vals = None
    kind = "model"
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_") and np.ndim(model.coef_) >= 1:
        c = np.abs(np.asarray(model.coef_, dtype=float))
        vals = c.mean(0) if c.ndim == 2 else c
        kind = "coefficient"
    elif "val" in data.X and data.has_labels and len(names) <= 200:
        from sklearn.inspection import permutation_importance

        idx = sample_idx(len(data.X["val"]), 800, 0)
        r = permutation_importance(model, data.X["val"][idx], data.y["val"][idx], n_repeats=3, random_state=0, n_jobs=2)
        vals = r.importances_mean
        kind = "permutation"
    if vals is None or len(vals) != len(names):
        return None
    order = np.argsort(-vals)[:25]
    return [{"feature": names[i], "value": _r(vals[i]), "method": kind} for i in order]
