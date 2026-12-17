"""Writes a trained classic model as data: classic.json + classic.npz (no pickle), or the booster's own file.
classic_model.py reads the folder back with numpy alone. ML Lab saves its models with this file, and train.py
uses it too, so a model trained again is read the same way.

Needs numpy; the model objects come from scikit-learn, XGBoost or LightGBM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

NOT_SAVED = {"dbscan": "DBSCAN", "tsne": "t-SNE", "umap": "UMAP"}


def _labels(est, n_classes: int) -> np.ndarray:
    """Positions of the estimator's classes_ among all the dataset's classes (some may be missing in train)."""
    return np.asarray(est.classes_).astype(np.int64)


def _trees(estimators: list, classification: bool) -> dict[str, np.ndarray]:
    """Several sklearn trees in one set of flat arrays, child indices shifted to the shared numbering."""
    left, right, feat, thr, val, roots = [], [], [], [], [], []
    off = 0
    for e in estimators:
        t = e.tree_
        roots.append(off)
        leaf = t.children_left == -1
        left.append(np.where(leaf, -1, t.children_left + off))
        right.append(np.where(leaf, -1, t.children_right + off))
        feat.append(np.where(leaf, 0, t.feature))
        thr.append(t.threshold)
        val.append(t.value[:, 0, :] if classification else t.value[:, 0, :1])
        off += t.node_count
    return {"left": np.concatenate(left).astype(np.int64), "right": np.concatenate(right).astype(np.int64),
            "feature": np.concatenate(feat).astype(np.int64), "threshold": np.concatenate(thr).astype(np.float64),
            "value": np.concatenate(val).astype(np.float64), "roots": np.asarray(roots, dtype=np.int64)}


def _poly(pre) -> dict[str, np.ndarray]:
    if pre is None:
        return {}
    pf, sc = pre[0], pre[1]
    return {"powers": pf.powers_.astype(np.float64), "poly_mean": sc.mean_.astype(np.float64),
            "poly_scale": sc.scale_.astype(np.float64)}


def save_model(algo: str, m: Any, folder: Path, *, task: str, classes: list[str] | None, n_features: int,
               params: dict, first_row: np.ndarray, pre: Any = None, raw: Any = None,
               feature_names: list[str] | None = None, input_info: dict | None = None) -> bool:
    """Writes the model to folder. False when this algorithm has nothing to save.

    m: the fitted estimator (for gradient-descent linear models, an object with W, b); pre: the fitted polynomial
    step (PolynomialFeatures + StandardScaler) if any; raw: the booster (XGBoost, LightGBM) or the centroids
    (k-means); first_row: one training row (gradient boosting reads its starting value from it)."""
    if algo in NOT_SAVED:
        return False
    folder = Path(folder)
    classification = task == "classification"
    n_classes = len(classes or [])
    meta: dict[str, Any] = {"version": 1, "algo": algo, "task": task, "classes": classes, "n_features": n_features,
                            "feature_names": feature_names, "input": input_info or {"kind": "tabular"}}
    arrays: dict[str, np.ndarray] = {}

    if algo in ("linear", "logistic"):
        meta["kind"] = "linear"
        arrays.update(_poly(pre))
        if getattr(m, "W", None) is not None:  # gradient descent (ours): features are cast to float32
            arrays["W"], arrays["b"] = m.W.astype(np.float64), np.asarray(m.b, dtype=np.float64)
            meta["poly_float32"] = pre is not None
        else:  # exact solution (sklearn)
            arrays["W"] = np.asarray(m.coef_, dtype=np.float64).reshape(-1, 1)
            arrays["b"] = np.asarray([m.intercept_], dtype=np.float64)
    elif algo == "knn":
        meta.update(kind="knn", k=int(m.n_neighbors), weights=m.weights, metric=m.metric)
        arrays["X"] = np.asarray(m._fit_X, dtype=np.float64)
        arrays["y"] = (np.asarray(m.classes_)[m._y] if classification else np.asarray(m._y)).astype(
            np.int64 if classification else np.float64)
        if classification:
            arrays["labels"] = _labels(m, n_classes)
    elif algo == "tree":
        meta["kind"] = "tree"
        arrays.update(_trees([m], classification))
        if classification:
            arrays["labels"] = _labels(m, n_classes)
    elif algo == "random_forest":
        meta["kind"] = "forest"
        arrays.update(_trees(list(m.estimators_), classification))
        if classification:
            arrays["labels"] = _labels(m, n_classes)
    elif algo == "gradient_boosting":
        meta.update(kind="gboost", learning_rate=float(m.learning_rate))
        arrays.update(_trees([e for row in m.estimators_ for e in row], False))
        arrays["init"] = np.asarray(m._raw_predict_init(np.asarray(first_row).reshape(1, -1))[0], dtype=np.float64)
        if classification:
            arrays["labels"] = _labels(m, n_classes)
    elif algo == "svm":
        meta.update(kind="svm", kernel=m.kernel, gamma=float(m._gamma), coef0=float(m.coef0), degree=int(m.degree))
        arrays["support_vectors"] = np.asarray(m.support_vectors_, dtype=np.float64)
        arrays["dual_coef"] = np.asarray(m._dual_coef_, dtype=np.float64)  # libsvm's own signs
        arrays["intercept"] = np.asarray(m._intercept_, dtype=np.float64)
        if classification:
            arrays["n_support"] = np.asarray(m.n_support_, dtype=np.int64)
            arrays["labels"] = _labels(m, n_classes)
    elif algo == "naive_bayes":
        meta["kind"] = "nb"
        arrays.update(theta=m.theta_.astype(np.float64), var=m.var_.astype(np.float64),
                      log_prior=np.log(m.class_prior_).astype(np.float64), labels=_labels(m, n_classes))
    elif algo == "kmeans":
        meta["kind"] = "kmeans"
        arrays["centroids"] = np.asarray(raw, dtype=np.float64)
    elif algo == "pca":
        meta["kind"] = "pca"
        arrays.update(mean=m.mean_.astype(np.float64), components=m.components_.astype(np.float64),
                      explained=m.explained_variance_ratio_.astype(np.float64))
    elif algo == "xgboost":
        meta["kind"] = "xgboost"
    elif algo == "lightgbm":
        meta["kind"] = "lightgbm"
    else:
        return False

    folder.mkdir(parents=True, exist_ok=True)
    if algo == "xgboost":
        raw.save_model(str(folder / "booster.json"))
    elif algo == "lightgbm":
        raw.save_model(str(folder / "booster.txt"))
    if arrays:
        np.savez_compressed(folder / "classic.npz", **arrays)
    meta["params"] = dict(params or {})
    (folder / "classic.json").write_text(json.dumps(meta), encoding="utf-8")
    return True
