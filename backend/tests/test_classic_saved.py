"""Saved classic models (classic.json + classic.npz, read back by bundle_runtime/classic_model.py with numpy) predict
what the trained model predicted, for every algorithm that can be saved, on classification and regression."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from mllab.classic.algorithms import ALGORITHMS
from mllab.classic.ctx import Ctx
from mllab.classic.data import View, load
from mllab.classic.saved import save
from mllab.datasets.prepare import Recipe

from .test_classic import ISOLATED, Tel, folders  # noqa: F401 - fixture


def compare(folder: str, meta: dict, algo: str, params: dict, out: str) -> dict:
    """Trains in this process, saves, reloads with the bundle runtime; returns both sets of predictions."""
    from mllab.bundle_runtime.classic_model import ClassicModel

    kind = "image" if (Path(folder) / "images.npy").exists() else "tabular"
    inputs = {"dataset_dir": folder, "dataset_kind": kind, "meta": meta}
    data = load(inputs, Recipe(target=meta.get("target")), 3000, 0)
    a = ALGORITHMS[algo]
    p = a.params.model_validate(params)
    ctx = Ctx(data, View(data.X["train"], 0), Tel(), p, 0, 0, "cpu")
    res = a.run(ctx)
    assert save(algo, res, data, p, Path(out))
    m = ClassicModel.load(out)
    X = data.X.get("test", data.X["train"])
    got = {"pred": m.predict(X)}
    want = {}
    if algo == "pca":
        want["pred"] = res.model.transform(X)
        got["pred"] = m.transform(X)
    elif algo == "kmeans":
        want["pred"] = res.predict(X)
    else:
        want["pred"] = res.predict(X)
        if res.proba is not None:
            want["proba"], got["proba"] = res.proba(X), m.predict_proba(X)
    return {"want": want, "got": got, "task": data.task, "meta": json.loads((Path(out) / "classic.json").read_text())}


CASES = [
    ("iris", "logistic", {"epochs": 40}),
    ("iris", "logistic", {"epochs": 20, "degree": 2}),
    ("iris", "knn", {"k": 7, "sweep": False}),
    ("iris", "knn", {"k": 4, "weights": "distance", "metric": "manhattan", "sweep": False}),
    ("iris", "tree", {"max_depth": 4}),
    ("iris", "random_forest", {"n_estimators": 15}),
    ("iris", "gradient_boosting", {"n_estimators": 15}),
    ("iris", "svm", {}),
    ("iris", "svm", {"kernel": "poly", "degree": 2}),
    ("iris", "naive_bayes", {}),
    ("iris", "kmeans", {"k": 3}),
    ("iris", "pca", {"n_components": 3}),
    ("iris", "xgboost", {"n_estimators": 15}),
    ("iris", "lightgbm", {"n_estimators": 15}),
    ("digits", "svm", {"kernel": "rbf", "max_train": 600}),
    ("digits", "naive_bayes", {}),
    ("diabetes", "linear", {"epochs": 50}),
    ("diabetes", "linear", {"solver": "exact", "degree": 2, "penalty": "l2", "alpha": 0.5}),
    ("diabetes", "linear", {"solver": "exact", "penalty": "l1", "alpha": 0.1}),
    ("diabetes", "knn", {"k": 5, "sweep": False, "weights": "distance"}),
    ("diabetes", "tree", {"max_depth": 5}),
    ("diabetes", "random_forest", {"n_estimators": 10}),
    ("diabetes", "gradient_boosting", {"n_estimators": 10}),
    ("diabetes", "svm", {"kernel": "linear"}),
    ("diabetes", "xgboost", {"n_estimators": 10}),
    ("diabetes", "lightgbm", {"n_estimators": 10}),
]


@pytest.mark.parametrize("ds,algo,params", CASES, ids=[f"{d}-{a}-{i}" for i, (d, a, _) in enumerate(CASES)])
def test_saved_model_predicts_the_same(folders, tmp_path, ds, algo, params):  # noqa: F811
    folder, meta = folders[ds]
    args = (str(folder), meta, algo, params, str(tmp_path / "model"))
    if algo in ISOLATED:
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
            r = ex.submit(compare, *args).result(timeout=300)
    else:
        r = compare(*args)
    want, got = r["want"], r["got"]
    if r["task"] == "classification" and algo not in ("kmeans", "pca"):
        np.testing.assert_array_equal(got["pred"], want["pred"])
    else:
        np.testing.assert_allclose(got["pred"], want["pred"], rtol=1e-5, atol=1e-5)
    if "proba" in want:
        if algo == "naive_bayes":
            # sklearn computes in the input's float32 and can overflow (rows that do not sum to 1); the runtime
            # uses float64. Compare the rows sklearn got right, at float32 precision.
            ok = np.abs(want["proba"].sum(1) - 1) < 1e-4
            assert ok.mean() > 0.95
            np.testing.assert_allclose(got["proba"][ok], want["proba"][ok], atol=1e-4)
            np.testing.assert_allclose(got["proba"].sum(1), 1)
        else:
            np.testing.assert_allclose(got["proba"], want["proba"], rtol=1e-5, atol=1e-6)
    assert r["meta"]["params"] and r["meta"]["kind"]


def test_unsaveable_algorithms_say_so(folders, tmp_path):  # noqa: F811
    folder, meta = folders["iris"]
    data = load({"dataset_dir": str(folder), "dataset_kind": "tabular", "meta": meta}, Recipe(), 3000, 0)
    assert not save("dbscan", None, data, {}, tmp_path / "m") and not (tmp_path / "m").exists()


def test_classic_job_saves_model_and_preparation(folders, tmp_path):  # noqa: F811
    from mllab.bundle_runtime import preprocess
    from mllab.bundle_runtime.classic_model import ClassicModel
    from mllab.jobs import classic

    folder, meta = folders["iris"]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = classic.Config(algo="tree", params={"max_depth": 3}, dataset="iris", delay_ms=0)
    classic.run(cfg, "cpu", Tel(), run_dir, {"dataset_dir": str(folder), "dataset_kind": "tabular", "meta": meta})
    import pandas as pd

    raw = pd.read_parquet(folder / "data.parquet")
    spec = preprocess.load_spec(run_dir / "preprocess.json")
    model = ClassicModel.load(run_dir / "model")
    pred = model.predict(preprocess.transform(spec, raw))
    truth = raw[meta["target"]].astype(str).map({c: i for i, c in enumerate(model.classes)})
    assert (pred == truth.to_numpy()).mean() > 0.9  # raw rows in, sensible answers out
