"""Classic model bundles, unzipped and run in a separate isolated Python: predict.py reads raw rows and answers as
the lab's model does, and train.py, given the same data, trains a model that answers exactly the same."""

import json
import multiprocessing as mp
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from mllab import bundle

from .classic_worker import lab_predictions, train_run
from .test_bundle_nn import _py, _script
from .test_classic import ISOLATED, folders  # noqa: F401 - fixture

_train_run = train_run


CASES = [
    ("iris", "logistic", {"epochs": 30, "degree": 2}),
    ("iris", "knn", {"sweep": False}),
    ("iris", "tree", {"max_depth": 3}),
    ("iris", "random_forest", {"n_estimators": 25}),
    ("iris", "gradient_boosting", {"n_estimators": 12}),
    ("iris", "svm", {}),
    ("iris", "naive_bayes", {}),
    ("iris", "kmeans", {"k": 3}),
    ("iris", "pca", {"n_components": 2}),
    ("iris", "xgboost", {"n_estimators": 10}),
    ("iris", "lightgbm", {"n_estimators": 10}),
    ("diabetes", "linear", {"solver": "exact", "degree": 2, "penalty": "l2", "alpha": 0.3}),
    ("diabetes", "linear", {"epochs": 40, "batch_size": 32}),
    ("diabetes", "random_forest", {"n_estimators": 15, "max_depth": 6}),
    ("digits", "knn", {"k": 3, "sweep": False}),
]


@pytest.mark.parametrize("ds,algo,params", CASES, ids=[f"{d}-{a}-{i}" for i, (d, a, _) in enumerate(CASES)])
def test_bundle_predicts_and_retrains_the_same_model(folders, tmp_path, ds, algo, params):  # noqa: F811
    folder, meta = folders[ds]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    args = (str(folder), meta, ds, algo, params, str(run_dir))
    if algo in ISOLATED:
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
            run = ex.submit(_train_run, *args).result(timeout=300)
    else:
        run = _train_run(*args)
    with zipfile.ZipFile(bundle.build(run, run_dir)) as z:
        z.extractall(tmp_path / "x")
    (b,) = list((tmp_path / "x").iterdir())
    image = (folder / "images.npy").exists()
    if image:
        data = tmp_path / "data.npz"
        np.savez(data, images=np.load(folder / "images.npy"), labels=np.load(folder / "labels.npy"))
        rows_code = f"np.load({str(folder / 'images.npy')!r})[:200]"
    else:
        data = folder / "data.parquet"
        rows_code = f"pd.read_parquet({str(data)!r})"

    ask = """
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, {b!r})
from predict import Predictor
p = Predictor({b!r})
rows = {rows}
out = {{"pred": p.predict(rows)}}
try:
    out["proba"] = p.predict_proba(rows).tolist()
except ValueError:
    pass
print(json.dumps(out))
"""
    before = json.loads(_py(ask.format(b=str(b), rows=rows_code), tmp_path))

    # the lab's own predictions for the same raw rows: the saved model, read in a process of its own when it
    # needs a booster library (they cannot share a process with torch on macOS)
    largs = (str(run_dir), str(folder), image)
    if algo in ISOLATED:
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
            ref = ex.submit(lab_predictions, *largs).result(timeout=300)
    else:
        ref = lab_predictions(*largs)
    lab = np.array(ref["pred"])
    if ref["kind"] == "pca":
        np.testing.assert_allclose(np.array(before["pred"]), lab, atol=1e-6)
    elif ref["task"] == "classification" and ref["kind"] != "kmeans":
        assert before["pred"] == [ref["classes"][i] for i in lab]
    else:
        np.testing.assert_allclose(np.array(before["pred"], dtype=float), lab, rtol=1e-6)

    out = _script([str(b / "train.py"), str(data), "--out", str(tmp_path / "new")], tmp_path)
    assert "saved to" in out
    after = json.loads(_py(ask.format(b=str(tmp_path / "new"), rows=rows_code), tmp_path))
    if ref["kind"] == "pca" or ref["task"] == "regression":
        np.testing.assert_allclose(np.array(after["pred"]), np.array(before["pred"]), rtol=1e-5, atol=1e-6)
    else:
        assert after["pred"] == before["pred"]
    if "proba" in before:
        np.testing.assert_allclose(np.array(after["proba"]), np.array(before["proba"]), atol=1e-6)


def test_models_without_a_rule_for_new_rows_explain(folders, tmp_path):  # noqa: F811
    folder, meta = folders["iris"]
    run = _train_run(str(folder), meta, "iris", "dbscan", {}, str(tmp_path))
    with pytest.raises(bundle.BundleError, match="no rule for new ones"):
        bundle.build(run, tmp_path)
