import numpy as np
import pandas as pd

from mllab.datasets.prepare import Recipe, prepare_tabular


def _frame(n=200):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return pd.DataFrame({
        "date": [f"2020-01-{i:04d}" for i in range(n)],  # a different string in every row
        "x": x,
        "color": rng.choice(["red", "blue"], size=n),
        "y": 2 * x + rng.normal(scale=0.1, size=n),
    })


def test_id_like_text_is_left_out():
    p = prepare_tabular(_frame(), Recipe(target="y"))
    assert p.summary["left_out"] == ["date"]
    assert not any(n.startswith("date") for n in p.feature_names)


def test_id_like_text_kept_when_picked_and_scaled():
    p = prepare_tabular(_frame(), Recipe(target="y", features=["date", "x"], scaling="standard"))
    assert p.summary["left_out"] == []
    col = p.feature_names.index("date")
    assert abs(float(p.X["train"][:, col].mean())) < 0.5  # ordinal codes are scaled, not 0..n


def test_only_id_like_features_is_an_error():
    df = _frame()[["date", "y"]]
    try:
        prepare_tabular(df, Recipe(target="y"))
    except ValueError as e:
        assert "id or free text" in str(e)
    else:
        raise AssertionError("expected an error")
