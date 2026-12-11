"""What a trained classic model looks like inside, for the "The model" tab: the equation of a linear model, the
first trees of an ensemble, the bell curves of Naive Bayes, the centroids of k-means, the support vectors of an
SVM. Sent once on the "model" channel when training ends. Values are given in the columns' original units
whenever the scaling can be undone (see Prepared.unscale)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .algorithms import Result, export_tree
from .data import Data

TREES_SHOWN = 4
FEATURES_SHOWN = 12
TERMS_SHOWN = 20


def describe(algo: str, res: Result, data: Data, params: Any) -> dict | None:
    try:
        fn = _DESCRIBERS.get(algo)
        return fn(res, data, params) if fn else None
    except Exception:  # a picture of the model is a bonus: never fail a finished run over it
        return None


def _r(v: float, digits: int = 4) -> float:
    return float(f"{float(v):.{digits}g}")


def _orig(data: Data, name: str) -> tuple[float, float] | None:
    """(a, b) with original = a * scaled + b, or None when the column is not a scaled number."""
    return data.unscale.get(name)


# ---------------------------------------------------------------------------------------------------- linear
def _linear(res: Result, data: Data, params: Any) -> dict:
    names = res.importance_names or data.feature_names
    model = res.model
    coef = np.asarray(model.coef_, dtype=float)
    logistic = data.task == "classification"
    if logistic:
        W = coef if coef.ndim == 2 else coef[None, :]  # (classes, features)
        if W.shape[0] != len(data.classes or []):
            W = W.T
        b = np.asarray(res.extra.get("bias", [0.0] * W.shape[0]), dtype=float)
        order = np.argsort(-np.abs(W).max(0))[:FEATURES_SHOWN]
        return {
            "kind": "logistic",
            "classes": data.classes,
            "features": [names[i] for i in order],
            "weights": [[_r(W[c, i]) for i in order] for c in range(W.shape[0])],
            "bias": [_r(v) for v in b],
            "more": max(0, len(names) - len(order)),
        }
    w = coef.ravel()
    if "bias" in res.extra:
        b = float(res.extra["bias"][0])
    else:
        b = float(res.extra.get("intercept", getattr(model, "intercept_", 0.0)))
    order = np.argsort(-np.abs(w))[:TERMS_SHOWN]
    out: dict = {
        "kind": "linear",
        "target": data.target,
        "terms": [{"name": names[i], "weight": _r(w[i])} for i in order],
        "bias": _r(b),
        "more": max(0, len(names) - len(order)),
    }
    # The same line in the columns' own units, when every input is a plain scaled number (degree 1).
    if getattr(params, "degree", 1) == 1 and all(_orig(data, n) for n in names):
        terms, b0 = [], b
        for i, n in enumerate(names):
            a, c = _orig(data, n)  # scaled = (x - c) / a
            terms.append({"name": n, "weight": _r(w[i] / a)})
            b0 -= w[i] * c / a
        out["original"] = {"terms": sorted(terms, key=lambda t: -abs(t["weight"]))[:TERMS_SHOWN], "bias": _r(b0)}
    return out


# ---------------------------------------------------------------------------------------------------- trees
def _sk_trees(res: Result, data: Data, params: Any) -> dict:
    m = res.model
    classes = data.classes if data.task == "classification" else None
    boosted = hasattr(m, "estimators_") and isinstance(m.estimators_, np.ndarray) and m.estimators_.ndim == 2
    trees, labels = [], []
    if boosted:  # gradient boosting: one regression tree per round (and per class above two classes)
        per_round = m.estimators_.shape[1]
        for r in range(min(m.estimators_.shape[0], TREES_SHOWN if per_round == 1 else 2)):
            for c in range(per_round):
                trees.append(export_tree(m.estimators_[r, c], data.feature_names, None, max_nodes=63,
                                         unscale=data.unscale))
                labels.append(f"Round {r + 1}" + (f", {classes[c]}" if per_round > 1 and classes else ""))
        trees = trees[:TREES_SHOWN]
        labels = labels[:TREES_SHOWN]
        for t in trees:
            _as_contribution(t, float(getattr(params, "learning_rate", 1.0)))
        total = int(m.estimators_.shape[0])
        combine = "sum"
    else:
        for i, est in enumerate(m.estimators_[:TREES_SHOWN]):
            trees.append(export_tree(est, data.feature_names, classes, max_nodes=63, unscale=data.unscale))
            labels.append(f"Tree {i + 1}")
        total = len(m.estimators_)
        combine = "vote" if classes else "average"
    return {"kind": "trees", "trees": trees, "labels": labels, "total": total, "combine": combine}


def _as_contribution(tree: dict, rate: float) -> None:
    """Boosting leaves hold a number added to the score (after the learning rate), not a class."""
    for n in tree["nodes"]:
        n["note"] = ""  # the impurity of a boosting tree is measured on gradients: nothing a reader can use
        if n["leaf"]:
            v = float(n["prediction"]) * rate
            n["prediction"] = f"{'+' if v >= 0 else '−'}{abs(_r(v, 3))}"
            n["note"] = "added to the score"


def _xgb_trees(res: Result, data: Data, params: Any) -> dict | None:
    booster = res.raw
    df = booster.trees_to_dataframe()
    k = len(data.classes or []) if data.task == "classification" else 1
    per_round = k if k > 2 else 1
    trees, labels = [], []
    for t in sorted(df["Tree"].unique())[:TREES_SHOWN]:
        rows = df[df["Tree"] == t]
        ids = {rid: i for i, rid in enumerate(rows["ID"])}
        nodes = []
        for _, r in rows.iterrows():
            leaf = r["Feature"] == "Leaf"
            name = _feature_name(data, str(r["Feature"])) if not leaf else None
            # Cover counts rows only for squared error; for classification it is a weight, so it is left out.
            cover = int(r["Cover"]) if data.task == "regression" and not np.isnan(r["Cover"]) else None
            nodes.append(_node(
                ids[r["ID"]], leaf, cover,
                name, None if leaf else _unscaled(data, name, float(r["Split"])),
                None if leaf else ids.get(r["Yes"]), None if leaf else ids.get(r["No"]),
                float(r["Gain"]) if leaf else None, "<",
            ))
        trees.append(_finish(nodes))
        labels.append(_round_label(int(t), per_round, data))
    return {"kind": "trees", "trees": trees, "labels": labels, "total": int(df["Tree"].nunique() // per_round),
            "combine": "sum"}


def _lgbm_trees(res: Result, data: Data, params: Any) -> dict | None:
    booster = res.raw
    df = booster.trees_to_dataframe()
    k = len(data.classes or []) if data.task == "classification" else 1
    per_round = k if k > 2 else 1
    trees, labels = [], []
    for t in sorted(df["tree_index"].unique())[:TREES_SHOWN]:
        rows = df[df["tree_index"] == t]
        ids = {rid: i for i, rid in enumerate(rows["node_index"])}
        nodes = []
        for _, r in rows.iterrows():
            leaf = r["left_child"] is None or (isinstance(r["left_child"], float) and np.isnan(r["left_child"]))
            name = None if leaf else _feature_name(data, str(r["split_feature"]))
            nodes.append(_node(
                ids[r["node_index"]], leaf, int(r["count"]), name,
                None if leaf else _unscaled(data, name, float(r["threshold"])),
                None if leaf else ids.get(r["left_child"]), None if leaf else ids.get(r["right_child"]),
                float(r["value"]) if leaf else None, "≤",
            ))
        trees.append(_finish(nodes))
        labels.append(_round_label(int(t), per_round, data))
    return {"kind": "trees", "trees": trees, "labels": labels, "total": int(df["tree_index"].nunique() // per_round),
            "combine": "sum"}


def _feature_name(data: Data, raw: str) -> str:
    """Boosters name columns f3 or Column_3; map them back to the dataset's names."""
    for prefix in ("Column_", "f"):
        if raw.startswith(prefix) and raw[len(prefix):].isdigit():
            i = int(raw[len(prefix):])
            if i < len(data.feature_names):
                return data.feature_names[i]
    return raw


def _unscaled(data: Data, name: str | None, v: float) -> float:
    a, b = _orig(data, name or "") or (1.0, 0.0)
    return _r(a * v + b)


def _node(i, leaf, samples, feature, threshold, left, right, value, op) -> dict:
    return {
        "id": i, "depth": 0, "leaf": bool(leaf), "samples": samples, "impurity": 0.0,
        "prediction": (f"{'+' if value >= 0 else '−'}{abs(_r(value, 3))}" if leaf else None),
        "note": "added to the score" if leaf else "",
        "dist": None, "feature": feature, "threshold": threshold, "left": left, "right": right, "op": op,
    }


def _finish(nodes: list[dict]) -> dict:
    by = {n["id"]: n for n in nodes}
    depth = 0

    def walk(i: int | None, d: int) -> None:
        nonlocal depth
        if i is None or i not in by:
            return
        by[i]["depth"] = d
        depth = max(depth, d)
        walk(by[i]["left"], d + 1)
        walk(by[i]["right"], d + 1)

    walk(0, 0)
    return {"nodes": nodes, "truncated": False, "depth": depth, "leaves": sum(n["leaf"] for n in nodes)}


def _round_label(t: int, per_round: int, data: Data) -> str:
    if per_round == 1:
        return f"Round {t + 1}"
    return f"Round {t // per_round + 1}, {(data.classes or [])[t % per_round]}"


# ---------------------------------------------------------------------------------------------------- others
def _nb(res: Result, data: Data, params: Any) -> dict:
    m = res.model
    mean, var = np.asarray(m.theta_), np.asarray(m.var_)
    spread = mean.std(0) / np.sqrt(var.mean(0) + 1e-12)  # columns that separate the classes best come first
    order = np.argsort(-spread)[:8]
    feats = []
    for i in order:
        name = data.feature_names[i]
        a, b = _orig(data, name) or (1.0, 0.0)
        feats.append({
            "name": name,
            "mean": [_r(a * mean[c, i] + b) for c in range(len(mean))],
            "std": [_r(abs(a) * np.sqrt(var[c, i])) for c in range(len(mean))],
        })
    return {"kind": "naive_bayes", "classes": data.classes, "prior": [_r(v) for v in m.class_prior_],
            "features": feats, "more": max(0, len(data.feature_names) - len(order))}


def _kmeans(res: Result, data: Data, params: Any) -> dict:
    C = np.asarray(res.raw, dtype=float)
    names = data.feature_names[:FEATURES_SHOWN]
    sizes = np.bincount(res.labels, minlength=len(C)).tolist() if res.labels is not None else None
    original = []
    for j, n in enumerate(names):
        a, b = _orig(data, n) or (1.0, 0.0)
        original.append([_r(a * C[c, j] + b) for c in range(len(C))])
    return {
        "kind": "kmeans", "features": names, "sizes": sizes,
        "scaled": [[_r(C[c, j], 3) for j in range(len(names))] for c in range(len(C))],
        "original": [[original[j][c] for j in range(len(names))] for c in range(len(C))],
        "more": max(0, len(data.feature_names) - len(names)),
    }


def _svm(res: Result, data: Data, params: Any) -> dict:
    m = res.model
    counts = getattr(m, "n_support_", None)
    return {
        "kind": "svm", "kernel": getattr(params, "kernel", None), "classes": data.classes,
        "per_class": counts.tolist() if counts is not None else None,
        "total": int(len(m.support_vectors_)), "trained_on": res.extra.get("trained_on"),
    }


_DESCRIBERS = {
    "linear": _linear, "logistic": _linear, "random_forest": _sk_trees, "gradient_boosting": _sk_trees,
    "xgboost": _xgb_trees, "lightgbm": _lgbm_trees, "naive_bayes": _nb, "kmeans": _kmeans, "svm": _svm,
}
