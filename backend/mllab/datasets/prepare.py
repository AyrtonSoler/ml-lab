"""Preprocessing recipes: splits, missing values, scaling and categorical encoding.

Every transformation is fitted on the training split only and then applied to validation/test, so no
information leaks from the evaluation data (and the UI says so).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from .profile import column_kind, task_for

MAX_ONEHOT = 50


class Recipe(BaseModel):
    model_config = {"extra": "forbid"}

    target: str | None = None
    features: list[str] | None = None  # None = every column except the target
    task: Literal["auto", "classification", "regression"] = "auto"
    val: float = Field(0.15, ge=0.0, le=0.4)
    test: float = Field(0.15, ge=0.0, le=0.5)
    stratify: bool = True
    seed: int = Field(0, ge=0, le=2**31 - 1)
    use_predefined_split: bool = True  # image datasets that ship train/test (MNIST, CIFAR…)
    missing: Literal["drop", "mean", "median", "most_frequent", "zero"] = "median"
    scaling: Literal["none", "standard", "minmax", "robust"] = "standard"
    encoding: Literal["onehot", "ordinal"] = "onehot"

    @model_validator(mode="after")
    def _fractions(self):
        if self.val + self.test >= 0.8:
            raise ValueError("validation plus test must leave at least 20% for training")
        return self


@dataclass
class Prepared:
    task: str
    feature_names: list[str]
    classes: list[str] | None
    X: dict[str, np.ndarray] = field(default_factory=dict)  # train / val / test
    y: dict[str, np.ndarray] = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    # Numeric feature -> (a, b) so that the original value is a * scaled + b. Lets a tree say "age <= 42"
    # instead of "age <= 0.31". Missing for unscaled and encoded columns.
    unscale: dict[str, tuple[float, float]] = field(default_factory=dict)
    # The fitted steps as plain data (see bundle_runtime/preprocess.py): what an exported model needs to read raw rows.
    transform: dict = field(default_factory=dict)
    pipeline: object = None  # the fitted ColumnTransformer itself (in memory only)


def _split_indices(n: int, y: np.ndarray | None, r: Recipe) -> dict[str, np.ndarray]:
    from sklearn.model_selection import train_test_split

    idx = np.arange(n)
    strat = y if (r.stratify and y is not None) else None
    out: dict[str, np.ndarray] = {}
    rest = idx
    if r.test > 0:
        rest, out["test"] = _tts(train_test_split, idx, strat, r.test, r.seed)
    if r.val > 0:
        s2 = strat[rest] if strat is not None else None
        rest, out["val"] = _tts(train_test_split, rest, s2, r.val / (1 - r.test), r.seed)
    out["train"] = rest
    return out


def _tts(fn, idx, strat, frac, seed):
    try:
        return fn(idx, test_size=frac, random_state=seed, stratify=strat)
    except ValueError:  # a class too small to stratify: fall back to a plain random split
        return fn(idx, test_size=frac, random_state=seed)


def prepare_tabular(df: pd.DataFrame, r: Recipe) -> Prepared:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

    if r.target and r.target not in df.columns:
        raise ValueError(f"there is no target column '{r.target}'")
    feats = r.features or [c for c in df.columns if c != r.target]
    missing_cols = [c for c in feats if c not in df.columns]
    if missing_cols:
        raise ValueError(f"these columns do not exist: {', '.join(missing_cols[:5])}")
    if r.target in feats:
        raise ValueError("the target column cannot also be a feature")
    if not feats:
        raise ValueError("choose at least one feature")

    rows_before = len(df)
    work = df[[*feats, *( [r.target] if r.target else [])]].copy()
    if r.target:
        work = work[work[r.target].notna()]
    if r.missing == "drop":
        work = work.dropna()
    if len(work) < 10:
        raise ValueError("fewer than 10 rows are left after dropping missing values")

    task = "none"
    classes = None
    y = None
    if r.target:
        task = task_for(work[r.target]) if r.task == "auto" else r.task
        if task == "classification":
            cats = pd.Categorical(work[r.target].astype("string"))
            classes = [str(c) for c in cats.categories]
            y = cats.codes.astype(np.int64)
        else:
            y = pd.to_numeric(work[r.target], errors="coerce").to_numpy(np.float32)
            if np.isnan(y).any():
                raise ValueError("the regression target has non-numeric values")

    num = [c for c in feats if column_kind(work[c]) in ("numeric", "boolean")]
    cat = [c for c in feats if c not in num]
    # Text columns with a different value in most rows (dates, ids, free text) have no categories to learn from,
    # and their codes only add one huge feature. They are left out unless the features were picked by hand.
    left_out = [] if r.features else [c for c in cat if work[c].nunique() > max(MAX_ONEHOT, len(work) // 2)]
    if left_out:
        cat = [c for c in cat if c not in left_out]
        feats = [c for c in feats if c not in left_out]
        if not feats:
            raise ValueError(f"every feature looks like an id or free text ({', '.join(left_out[:3])}). "
                             "Pick the features by hand to use them anyway")
    for c in num:
        work[c] = work[c].astype(float)
    for c in cat:
        work[c] = work[c].astype("string").astype(object).where(work[c].notna(), None)

    def make_scaler():
        return {"none": "passthrough", "standard": StandardScaler(), "minmax": MinMaxScaler(),
                "robust": RobustScaler()}[r.scaling]
    scaler = make_scaler()
    impute_num = {"mean": "mean", "median": "median", "most_frequent": "most_frequent", "zero": "constant",
                  "drop": "median"}[r.missing]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy=impute_num, fill_value=0.0)), ("scale", scaler)])
    onehot = r.encoding == "onehot" and all(work[c].nunique() <= MAX_ONEHOT for c in cat)
    encoder = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if onehot
               else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")), ("encode", encoder)]
    if not onehot:  # category codes run from 0 to the number of categories, so they get scaled like numbers
        cat_steps.append(("scale", make_scaler()))
    cat_pipe = Pipeline(cat_steps)
    ct = ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)], verbose_feature_names_out=False)

    splits = _split_indices(len(work), y if task == "classification" else None, r)
    X_all = work[feats]
    ct.fit(X_all.iloc[splits["train"]])  # fitted on train only
    names = [str(n) for n in ct.get_feature_names_out()]
    prep = Prepared(task=task, feature_names=names, classes=classes, pipeline=ct)
    prep.transform = transform_spec(ct, num, cat, onehot, names)
    for k, ix in splits.items():
        prep.X[k] = np.asarray(ct.transform(X_all.iloc[ix]), dtype=np.float32)
        if y is not None:
            prep.y[k] = y[ix]

    fitted = {}
    if num and r.scaling != "none":
        sc = ct.named_transformers_["num"].named_steps["scale"]
        back = sc.inverse_transform(np.vstack([np.zeros(len(num)), np.ones(len(num))]))
        prep.unscale = {c: (float(back[1, j] - back[0, j]), float(back[0, j])) for j, c in enumerate(num)}
        for attr in ("mean_", "scale_", "data_min_", "data_max_", "center_"):
            if hasattr(sc, attr):
                fitted[attr.rstrip("_")] = {c: round(float(v), 5) for c, v in zip(num, getattr(sc, attr), strict=False)}
    prep.summary = {
        "task": task, "classes": classes, "rows_used": len(work), "rows_dropped": rows_before - len(work),
        "numeric": num, "categorical": cat, "left_out": left_out, "encoding": "onehot" if onehot else "ordinal",
        "features_out": len(names), "feature_names": names[:200],
        "splits": {k: _split_info(prep, k) for k in prep.X},
        "scaler_fitted_on": "train", "scaler_params": fitted,
        "preview": {"columns": names[:30], "rows": np.round(prep.X["train"][:10, :30], 4).tolist()},
    }
    return prep


def _scaler_entry(sc, j: int) -> dict:
    """Column j of a fitted scaler as (x - sub) / div * mul + add, using the same operations sklearn does."""
    from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

    if isinstance(sc, StandardScaler):
        return {"sub": float(sc.mean_[j]), "div": float(sc.scale_[j])}
    if isinstance(sc, RobustScaler):
        return {"sub": float(sc.center_[j]), "div": float(sc.scale_[j])}
    if isinstance(sc, MinMaxScaler):
        return {"mul": float(sc.scale_[j]), "add": float(sc.min_[j])}
    return {}  # passthrough


def transform_spec(ct, num: list[str], cat: list[str], onehot: bool, names_out: list[str]) -> dict:
    """The fitted ColumnTransformer of prepare_tabular as plain JSON data, in its output order."""
    spec: dict = {"version": 1, "numeric": [], "categorical": [], "features_out": names_out}
    if num:
        pipe = ct.named_transformers_["num"]
        imp, sc = pipe.named_steps["impute"], pipe.named_steps["scale"]
        j = 0
        for c, fill in zip(num, imp.statistics_, strict=True):
            if np.isnan(fill):  # every training value was missing: SimpleImputer drops the column
                spec["numeric"].append({"name": c, "dropped": True})
                continue
            spec["numeric"].append({"name": c, "fill": float(fill), **_scaler_entry(sc, j)})
            j += 1
    if cat:
        pipe = ct.named_transformers_["cat"]
        enc, sc = pipe.named_steps["encode"], pipe.named_steps.get("scale")
        j = 0
        # Missing text reaches the imputer as None, which SimpleImputer (missing_values=nan) does not treat as
        # missing: "no value" becomes a category of its own (null here), and the imputer never fills anything.
        for c in cat:
            entry = {"name": c, "encoding": "onehot" if onehot else "ordinal",
                     "categories": [None if v is None else str(v) for v in enc.categories_[j]]}
            if not onehot and sc is not None:
                entry.update(_scaler_entry(sc, j))
            spec["categorical"].append(entry)
            j += 1
    return spec


def _split_info(p: Prepared, k: str) -> dict:
    info: dict = {"rows": int(len(p.X[k]))}
    if p.task == "classification" and k in p.y:
        counts = np.bincount(p.y[k], minlength=len(p.classes or []))
        info["class_counts"] = counts.tolist()
    elif p.task == "regression" and k in p.y:
        info["target_mean"] = round(float(p.y[k].mean()), 5)
        info["target_std"] = round(float(p.y[k].std()), 5)
    return info


def prepare_images(folder: Path, meta: dict, r: Recipe) -> dict:
    """For image datasets F1 only computes the split and normalization statistics (arrays stay on disk)."""
    y = np.load(folder / "labels.npy", allow_pickle=False)
    x = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
    split_path = folder / "split.npy"
    if r.use_predefined_split and split_path.exists():
        sp = np.load(split_path, allow_pickle=False)
        train_all, test = np.where(sp == 0)[0], np.where(sp == 1)[0]
        from sklearn.model_selection import train_test_split

        if r.val > 0:
            train, val = _tts(train_test_split, train_all, y[train_all] if r.stratify else None, r.val, r.seed)
        else:
            train, val = train_all, np.array([], dtype=int)
        splits = {"train": train, "val": val, "test": test}
    else:
        splits = _split_indices(len(y), y if r.stratify else None, r)
    sample = splits["train"][np.linspace(0, len(splits["train"]) - 1, min(len(splits["train"]), 5000)).astype(int)]
    px = np.asarray(x[np.sort(sample)], dtype=np.float32) / 255
    n_cls = len(meta.get("classes", []))
    return {
        "task": "classification", "classes": meta.get("classes"), "shape": meta.get("shape"),
        "splits": {k: {"rows": int(len(v)), "class_counts": np.bincount(y[v], minlength=n_cls).tolist()}
                   for k, v in splits.items() if len(v)},
        "normalization_fitted_on": "train",
        "pixel_mean": [round(float(v), 4) for v in px.mean(axis=(0, 1, 2))],
        "pixel_std": [round(float(v), 4) for v in px.std(axis=(0, 1, 2))],
        "predefined_split": bool(r.use_predefined_split and split_path.exists()),
    }
