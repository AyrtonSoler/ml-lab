"""The preprocessing shipped in exported bundles (plain JSON + numpy) gives the same numbers as the fitted sklearn
pipeline the lab trained with, for every recipe option, on raw rows with gaps, booleans and unseen categories."""

import itertools

import numpy as np
import pandas as pd
import pytest

from mllab.bundle_runtime import preprocess as P
from mllab.datasets.prepare import Recipe, prepare_tabular


def _frame(n=300, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.normal(40, 12, n).round(1),
        "income": rng.lognormal(10, 1, n),
        "member": rng.random(n) > 0.4,
        "city": rng.choice(["Puebla", "Veracruz", "Jalisco", "CDMX"], n),
        "plan": rng.choice(["basic", "pro"], n),
        "y": rng.choice(["a", "b", "c"], n),
    })
    df.loc[rng.random(n) < 0.1, "age"] = np.nan
    df.loc[rng.random(n) < 0.1, "city"] = None
    return df


def _work(df: pd.DataFrame, prep) -> pd.DataFrame:
    """What prepare_tabular hands to its ColumnTransformer (same casts)."""
    num = [c["name"] for c in prep.transform["numeric"]]
    cat = [c["name"] for c in prep.transform["categorical"]]
    w = df[num + cat].copy()
    for c in num:
        w[c] = w[c].astype(float)
    for c in cat:
        w[c] = w[c].astype("string").astype(object).where(w[c].notna(), None)
    return w


@pytest.mark.parametrize("missing,scaling,encoding", list(itertools.product(
    ["median", "mean", "most_frequent", "zero", "drop"], ["standard", "minmax", "robust", "none"],
    ["onehot", "ordinal"])))
def test_spec_matches_sklearn(missing, scaling, encoding):
    df = _frame()
    prep = prepare_tabular(df, Recipe(target="y", missing=missing, scaling=scaling, encoding=encoding))
    raw = df.drop(columns="y")
    want = np.asarray(prep.pipeline.transform(_work(raw, prep)), dtype=np.float32)
    got = P.transform(prep.transform, raw)
    assert got.shape == want.shape and got.shape[1] == len(prep.feature_names)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_row_dicts_and_unseen_values():
    df = _frame()
    prep = prepare_tabular(df, Recipe(target="y"))
    rows = [
        {"age": 30, "income": 20000, "member": True, "city": "Puebla", "plan": "pro"},
        {"age": None, "income": "15000", "member": "false", "city": "Monterrey", "plan": "basic"},  # unseen city
    ]
    got = P.transform(prep.transform, rows)
    frame = pd.DataFrame(rows).astype({"income": float, "age": float})
    frame["member"] = [True, False]
    want = np.asarray(prep.pipeline.transform(_work(frame, prep)), dtype=np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    # one row as a dict, and columns as a dict, give the same
    np.testing.assert_allclose(P.transform(prep.transform, rows[0]), got[:1])
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    np.testing.assert_allclose(P.transform(prep.transform, cols), got)
    with pytest.raises(KeyError, match="city"):
        P.transform(prep.transform, [{"age": 1, "income": 2, "member": True, "plan": "pro"}])


def test_spec_is_plain_json():
    import json

    prep = prepare_tabular(_frame(), Recipe(target="y"))
    assert json.loads(json.dumps(prep.transform)) == prep.transform
