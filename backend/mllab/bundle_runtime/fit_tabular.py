"""Learns the preparation of a table from its training rows, exactly as ML Lab does (ML Lab itself runs this file).

Given which columns are numeric and which are categories, it fits scikit-learn's imputers, scalers and encoders on
the training split and describes the result as plain data (the format preprocess.py reads). It also makes the
train / validation / test split the lab uses, so the same data and seed give the same split.

Needs numpy, pandas and scikit-learn.
"""

from __future__ import annotations

import numpy as np


def split_indices(n: int, y: np.ndarray | None, val: float, test: float, seed: int,
                  stratify: bool = True) -> dict[str, np.ndarray]:
    """Row positions of each split. Stratified by class when possible."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(n)
    strat = y if (stratify and y is not None) else None
    out: dict[str, np.ndarray] = {}
    rest = idx
    if test > 0:
        rest, out["test"] = tts(train_test_split, idx, strat, test, seed)
    if val > 0:
        s2 = strat[rest] if strat is not None else None
        rest, out["val"] = tts(train_test_split, rest, s2, val / (1 - test), seed)
    out["train"] = rest
    return out


def tts(fn, idx, strat, frac, seed):
    try:
        return fn(idx, test_size=frac, random_state=seed, stratify=strat)
    except ValueError:  # a class too small to stratify: fall back to a plain random split
        return fn(idx, test_size=frac, random_state=seed)


def cast(frame, numeric: list[str], categorical: list[str]):
    """Numbers as floats; categories as text, with missing values as None (see preprocess.py)."""
    work = frame[numeric + categorical].copy()
    for c in numeric:
        work[c] = work[c].astype(float)
    for c in categorical:
        work[c] = work[c].astype("string").astype(object).where(work[c].notna(), None)
    return work


def make_pipeline(numeric: list[str], categorical: list[str], missing: str, scaling: str, onehot: bool):
    """The (unfitted) scikit-learn ColumnTransformer for these columns and options."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

    def make_scaler():
        return {"none": "passthrough", "standard": StandardScaler(), "minmax": MinMaxScaler(),
                "robust": RobustScaler()}[scaling]

    impute_num = {"mean": "mean", "median": "median", "most_frequent": "most_frequent", "zero": "constant",
                  "drop": "median"}[missing]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy=impute_num, fill_value=0.0)), ("scale", make_scaler())])
    encoder = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if onehot
               else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")), ("encode", encoder)]
    if not onehot:  # category codes run from 0 to the number of categories, so they get scaled like numbers
        cat_steps.append(("scale", make_scaler()))
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", Pipeline(cat_steps), categorical)],
                             verbose_feature_names_out=False)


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


def describe(ct, numeric: list[str], categorical: list[str], onehot: bool) -> dict:
    """A fitted ColumnTransformer from make_pipeline as plain JSON data, in its output order."""
    names_out = [str(n) for n in ct.get_feature_names_out()]
    spec: dict = {"version": 1, "numeric": [], "categorical": [], "features_out": names_out}
    if numeric:
        pipe = ct.named_transformers_["num"]
        imp, sc = pipe.named_steps["impute"], pipe.named_steps["scale"]
        j = 0
        for c, fill in zip(numeric, imp.statistics_, strict=True):
            if np.isnan(fill):  # every training value was missing: SimpleImputer drops the column
                spec["numeric"].append({"name": c, "dropped": True})
                continue
            spec["numeric"].append({"name": c, "fill": float(fill), **_scaler_entry(sc, j)})
            j += 1
    if categorical:
        pipe = ct.named_transformers_["cat"]
        enc, sc = pipe.named_steps["encode"], pipe.named_steps.get("scale")
        # Missing text reaches the imputer as None, which SimpleImputer (missing_values=nan) does not treat as
        # missing: "no value" becomes a category of its own (null here), and the imputer never fills anything.
        for j, c in enumerate(categorical):
            entry = {"name": c, "encoding": "onehot" if onehot else "ordinal",
                     "categories": [None if v is None else str(v) for v in enc.categories_[j]]}
            if not onehot and sc is not None:
                entry.update(_scaler_entry(sc, j))
            spec["categorical"].append(entry)
    return spec


def fit(train_rows, numeric: list[str], categorical: list[str], missing: str, scaling: str, onehot: bool):
    """Fits on the training rows only. Returns (fitted ColumnTransformer, its description for preprocess.py)."""
    ct = make_pipeline(numeric, categorical, missing, scaling, onehot)
    ct.fit(cast(train_rows, numeric, categorical))
    return ct, describe(ct, numeric, categorical, onehot)
