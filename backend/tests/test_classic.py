"""Every classic algorithm runs end to end (in-process, no pacing) and produces a sensible evaluation."""

import json
import multiprocessing as mp
import queue
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mllab.classic.algorithms import ALGORITHMS
from mllab.datasets import Limits, builtin
from mllab.jobs import classic
from mllab.telemetry import Telemetry


class Tel(Telemetry):
    def __init__(self):
        super().__init__("t", queue.Queue(100000), queue.Queue())
        self.subscribed = {"boundary", "clusters", "embedding", "points", "tree", "overlay"}

    def messages(self, channel: str | None = None) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self._out.get_nowait())
            except queue.Empty:
                break
        return [m for m in out if channel is None or m.get("channel") == channel]


@pytest.fixture(scope="module")
def folders(tmp_path_factory) -> dict[str, tuple[Path, dict]]:
    root = tmp_path_factory.mktemp("ds")
    out = {}
    for key in ("iris", "diabetes", "digits"):
        res = builtin.materialize(key, root / key, root / "cache", Limits())
        out[key] = (root / key, res.meta)
    # 1-feature regression for the curve view
    x = np.linspace(-2, 2, 200)
    d = root / "curve"
    d.mkdir()
    pd.DataFrame({"x": x, "y": np.sin(x * 2) + 0.05 * np.random.default_rng(0).normal(size=200)}).to_parquet(
        d / "data.parquet")
    out["curve"] = (d, {"target": "y"})
    from sklearn.datasets import make_friedman1

    xf, yf = make_friedman1(1500, n_features=6, noise=0.5, random_state=0)
    d = root / "friedman"
    d.mkdir()
    pd.DataFrame(np.c_[xf, yf], columns=[*(f"x{i}" for i in range(6)), "y"]).to_parquet(d / "data.parquet")
    out["friedman"] = (d, {"target": "y"})
    return out


# On macOS, XGBoost/LightGBM and PyTorch ship OpenMP runtimes that deadlock or crash in one process. Production runs
# each job in its own process; tests do the same for those algorithms (pytest itself loads torch elsewhere).
ISOLATED = {"xgboost", "lightgbm"}


class Recorded:
    def __init__(self, msgs: list[dict]):
        self._msgs = msgs

    def messages(self, channel: str | None = None) -> list[dict]:
        return [m for m in self._msgs if channel is None or m.get("channel") == channel]


def _run_inline(folder: Path, meta: dict, ds: str, algo: str, params: dict, cfg: dict):
    kind = "image" if (folder / "images.npy").exists() else "tabular"
    c = classic.Config(algo=algo, params=params, dataset=ds, delay_ms=0, **cfg)
    tel = Tel()
    run_dir = folder.parent / f"run-{ds}-{algo}"
    run_dir.mkdir(exist_ok=True)
    summary = classic.run(c, "cpu", tel, run_dir, {"dataset_dir": str(folder), "dataset_kind": kind, "meta": meta})
    report = json.loads((run_dir / "eval.json").read_text())
    return summary, report, tel.messages()


def _run(folders, ds: str, algo: str, params: dict | None = None, **cfg):
    folder, meta = folders[ds]
    args = (folder, meta, ds, algo, params or {}, cfg)
    if algo in ISOLATED:
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
            summary, report, msgs = ex.submit(_run_inline, *args).result(timeout=300)
    else:
        summary, report, msgs = _run_inline(*args)
    return summary, report, Recorded(msgs)


SUPERVISED_FAST = {
    "logistic": {"epochs": 60},
    "knn": {"k_max": 8},
    "tree": {"max_depth": 4},
    "random_forest": {"n_estimators": 20},
    "gradient_boosting": {"n_estimators": 20},
    "xgboost": {"n_estimators": 20},
    "lightgbm": {"n_estimators": 20},
    "svm": {},
    "naive_bayes": {},
}


@pytest.mark.parametrize("algo", list(SUPERVISED_FAST))
def test_classifiers_on_iris(folders, algo):
    summary, report, tel = _run(folders, "iris", algo, SUPERVISED_FAST[algo])
    assert report["type"] == "classification"
    assert summary["accuracy"] > 0.7, summary
    assert np.array(report["confusion"]).sum() == report["rows"]["test"]
    if algo not in ("naive_bayes", "svm"):
        assert tel.messages("boundary"), "the final frame is always sent"
    assert report["view"] == "pca"
    model = tel.messages("model")
    if algo in MODEL_KIND:
        assert model and model[-1]["data"]["kind"] == MODEL_KIND[algo], model
    else:
        assert not model


MODEL_KIND = {"logistic": "logistic", "random_forest": "trees", "gradient_boosting": "trees", "xgboost": "trees",
              "lightgbm": "trees", "svm": "svm", "naive_bayes": "naive_bayes"}


@pytest.mark.parametrize("algo", ["random_forest", "gradient_boosting", "xgboost", "lightgbm"])
def test_ensemble_trees_are_drawable(folders, algo):
    _, _, tel = _run(folders, "iris", algo, SUPERVISED_FAST[algo])
    m = tel.messages("model")[-1]["data"]
    assert 1 <= len(m["trees"]) <= 4 and len(m["labels"]) == len(m["trees"])
    for t in m["trees"]:
        by = {n["id"]: n for n in t["nodes"]}
        assert 0 in by and not by[0]["leaf"]
        for n in t["nodes"]:
            if not n["leaf"]:
                assert n["left"] in by and n["right"] in by
                assert 0 <= n["threshold"] <= 8, n  # centimeters, not standardized units


def test_linear_model_gives_the_line_in_original_units(folders):
    _, _, tel = _run(folders, "curve", "linear", {"solver": "exact"})
    m = tel.messages("model")[-1]["data"]
    assert m["kind"] == "linear" and m["target"] == "y"
    # y ~ sin(2x) on [-2, 2]: the best straight line has a small positive slope in x's own units.
    (term,) = m["original"]["terms"]
    assert term["name"] == "x" and -1 < term["weight"] < 1


def test_kmeans_describes_centroids(folders):
    _, _, tel = _run(folders, "iris", "kmeans", {"k": 3})
    m = tel.messages("model")[-1]["data"]
    assert m["kind"] == "kmeans" and len(m["original"]) == 3 and sum(m["sizes"]) > 0
    assert all(0 <= v <= 8 for row in m["original"] for v in row)


@pytest.mark.parametrize("algo,params", [("linear", {"epochs": 200}), ("linear", {"solver": "exact"}),
                                         ("knn", {"k": 15, "k_max": 5}), ("random_forest", {"n_estimators": 20}),
                                         ("xgboost", {"n_estimators": 100, "max_depth": 2}),
                                         ("lightgbm", {"n_estimators": 30}),
                                         ("tree", {"max_depth": 3}), ("svm", {"C": 10})])
def test_regressors(folders, algo, params):
    summary, report, _ = _run(folders, "friedman", algo, params)
    assert report["type"] == "regression"
    assert summary["r2"] > 0.5, summary
    assert report.get("importance") or algo in ("knn", "svm")


def test_polynomial_curve_view(folders):
    summary, report, tel = _run(folders, "curve", "linear", {"degree": 5, "epochs": 400, "lr": 0.1})
    assert report["view"] == "curve"
    frames = tel.messages("boundary")
    assert frames and "curve" in frames[-1]["data"]
    assert summary["r2"] > 0.8


def test_tree_streams_structure(folders):
    _, report, tel = _run(folders, "iris", "tree", {"max_depth": 3})
    trees = tel.messages("tree")
    assert [t["data"]["depth"] for t in trees] == [1, 2, 3]
    assert trees[-1]["data"]["nodes"][0]["feature"]
    # Thresholds come back in centimeters, not in standardized units (Iris measurements are all between 0.1 and 8).
    splits = [n for n in trees[-1]["data"]["nodes"] if not n["leaf"]]
    assert all(0.1 <= n["threshold"] <= 8 for n in splits)


def test_kmeans_converges_and_scores_against_labels(folders):
    _, report, tel = _run(folders, "iris", "kmeans", {"k": 3})
    assert report["type"] == "clustering" and report["n_clusters"] == 3
    assert report["ari"] > 0.4 and report["silhouette"] > 0.2
    clusters = tel.messages("clusters")
    assert len(clusters) >= 2 and len(clusters[-1]["data"]["centers"]) == 3


def test_dbscan(folders):
    _, report, _ = _run(folders, "iris", "dbscan", {"eps": 0.8, "min_samples": 5})
    assert report["type"] == "clustering" and report["n_clusters"] >= 2


@pytest.mark.parametrize("algo,params", [("pca", {}), ("umap", {"max_points": 500})])
def test_embeddings_on_digits(folders, algo, params):
    _, report, tel = _run(folders, "digits", algo, params, max_rows=800)
    emb = tel.messages("embedding")
    assert emb and len(emb[-1]["data"]["x"]) == len(emb[-1]["data"]["labels"])
    if algo == "pca":
        assert report["extra"]["image_components"][0]["shape"] == [8, 8, 1]


TSNE_CHILD = """
import json, sys, numpy as np
from sklearn.datasets import load_digits
from mllab.classic.tsne import run_tsne
X = load_digits().data[:300] / 16
frames = []
Y = run_tsne(X, perplexity=30, iterations=200, learning_rate=0, exaggeration=12, seed=0, device="cpu",
             on_frame=lambda i, Y, kl: frames.append(i))
print(json.dumps({"frames": frames, "shape": list(Y.shape), "finite": bool(np.isfinite(Y).all())}))
"""


def test_tsne_streams_frames_in_its_own_process():
    # Same isolation as production (one process per job): torch must not share a process with XGBoost/LightGBM.
    out = subprocess.run([sys.executable, "-c", TSNE_CHILD], capture_output=True, text=True, timeout=120,  # noqa: S603
                         check=True)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["shape"] == [300, 2] and res["finite"]
    assert res["frames"][0] == 10 and res["frames"][-1] == 200


def test_wrong_task_is_explained(folders):
    with pytest.raises(ValueError, match="cannot do"):
        _run(folders, "diabetes", "logistic")
    with pytest.raises(ValueError):
        classic.Config(algo="knn", params={"k": 0}, dataset="x")
    with pytest.raises(ValueError):
        classic.Config(algo="exec", dataset="x")


def test_catalog_schemas_are_bounded():
    for a in ALGORITHMS.values():
        schema = a.params.model_json_schema()
        assert schema.get("additionalProperties") is False, a.key


def test_classic_job_through_api_runner_and_report(app_client):
    from .conftest import ADMIN_PW, GUEST_PW, login
    from .test_datasets import _wait_builtin

    login(app_client, "guest", GUEST_PW)
    app_client.post("/api/datasets/builtin/iris")
    assert _wait_builtin(app_client, "iris")["status"] == "ready"
    algos = {a["key"]: a for a in app_client.get("/api/classic/algorithms").json()}
    assert {"kmeans", "xgboost", "tsne", "random_forest"} <= set(algos)

    bad = {"kind": "classic", "config": {"algo": "knn", "dataset": "builtin-iris", "params": {"k": 0}}}
    assert app_client.post("/api/jobs", json=bad).status_code == 422
    job = {"kind": "classic", "config": {"algo": "lightgbm", "dataset": "builtin-iris", "delay_ms": 0,
                                         "params": {"n_estimators": 30}}}
    r = app_client.post("/api/jobs", json=job)
    assert r.status_code == 201 and r.json()["device"] == "cpu"  # non-GPU algorithms never take the GPU
    run_id = r.json()["run"]
    end = time.time() + 90
    while time.time() < end:
        run = app_client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("done", "failed", "stopped"):
            break
        time.sleep(0.3)
    assert run["status"] == "done", run
    assert run["summary"]["accuracy"] > 0.8
    rep = app_client.get(f"/api/runs/{run_id}/report").json()
    assert rep["eval"]["confusion"] and rep["eval"]["importance"]
    assert rep["visuals"]["points"]["mode"] == "pca" and "boundary" in rep["visuals"]

    login(app_client, "guest2", GUEST_PW)
    assert app_client.get(f"/api/runs/{run_id}/report").status_code == 404
    login(app_client, "owner", ADMIN_PW)
    assert app_client.get(f"/api/runs/{run_id}/report").status_code == 200
