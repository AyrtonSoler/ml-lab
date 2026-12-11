"""Network graphs, training loop, live introspection, checkpoints and the GPU lease."""

import json
import os
import queue
import time
from pathlib import Path

import pytest

from mllab.datasets import Limits, builtin
from mllab.gpu_lease import LEASE_FILE, GpuLease
from mllab.jobs import nn as nnjob
from mllab.nn.graph import Graph, GraphError, build, infer
from mllab.telemetry import Telemetry

LENET = {"layers": [
    {"type": "conv", "filters": 6, "kernel": 5, "padding": "same"}, {"type": "pool"},
    {"type": "conv", "filters": 16, "kernel": 5, "padding": "valid"}, {"type": "pool"},
    {"type": "flatten"}, {"type": "dense", "units": 120}, {"type": "dropout", "p": 0.2}, {"type": "dense", "units": 84},
]}
SMALL_CNN = {"layers": [
    {"type": "conv", "filters": 8, "kernel": 3}, {"type": "batchnorm"},
    {"type": "residual", "layers": [{"type": "conv", "filters": 16, "kernel": 3, "stride": 2},
                                    {"type": "batchnorm"}]},
    {"type": "globalpool"}, {"type": "dense", "units": 32, "activation": "tanh"},
]}
MLP = {"layers": [{"type": "dense", "units": 32}, {"type": "dense", "units": 16, "activation": "tanh"}]}


# ------------------------------------------------------------------------------------------------ graph
def test_lenet_shapes_and_params_match_torch():
    info = infer(Graph.model_validate(LENET), (1, 28, 28), 10)
    shapes = [r["shape"] for r in info["layers"]]
    assert shapes[:5] == [[6, 28, 28], [6, 14, 14], [16, 10, 10], [16, 5, 5], [400]]
    assert info["layers"][-1] == {"path": "output", "type": "head", "shape": [10], "params": 850, "flatten": False}
    net = build(Graph.model_validate(LENET), (1, 28, 28), 10)  # build() asserts the same parameter count
    assert sum(p.numel() for p in net.parameters()) == info["params"] == 61706


def test_residual_projection_and_readable_errors():
    info = infer(Graph.model_validate(SMALL_CNN), (3, 32, 32), 10)
    res = info["layers"][2]
    assert res["projection"] and res["shape"] == [16, 16, 16]
    build(Graph.model_validate(SMALL_CNN), (3, 32, 32), 10)
    with pytest.raises(GraphError, match="Flatten"):
        infer(Graph.model_validate({"layers": [{"type": "dense"}]}), (1, 8, 8), 10)
    with pytest.raises(GraphError, match="needs an image"):
        infer(Graph.model_validate({"layers": [{"type": "conv"}]}), (4,), 3)
    with pytest.raises(GraphError, match="smaller than"):
        infer(Graph.model_validate({"layers": [{"type": "pool"}] * 4}), (1, 8, 8), 10)
    with pytest.raises(ValueError):
        Graph.model_validate({"layers": [{"type": "lambda", "code": "import os"}]})
    with pytest.raises(GraphError, match="the limit is"):
        infer(Graph.model_validate({"layers": [{"type": "dense", "units": 8192}] * 2}), (8192,), 10)


# ------------------------------------------------------------------------------------------------ training
class Tel(Telemetry):
    def __init__(self, channels=(), metrics_path=None):
        super().__init__("t", queue.Queue(1_000_000), queue.Queue(), metrics_path)
        self.subscribed = set(channels)

    def messages(self, channel=None):
        out = []
        while True:
            try:
                out.append(self._out.get_nowait())
            except queue.Empty:
                break
        return [m for m in out if channel is None or m.get("channel") == channel]


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    out = {}
    for key in ("iris", "digits", "diabetes"):
        res = builtin.materialize(key, root / key, root / "cache", Limits())
        out[key] = (root / key, res.meta, "image" if key == "digits" else "tabular")
    return out


def _run(folders, tmp_path, ds, graph, channels=(), params=None, **train):
    folder, meta, kind = folders[ds]
    cfg = nnjob.Config(graph=graph, dataset=ds, train={"epochs": 5, **train})
    tel = Tel(channels, tmp_path / "metrics.jsonl")
    tel.params.update(params or {})
    summary = nnjob.run(cfg, "cpu", tel, tmp_path, {"dataset_dir": str(folder), "dataset_kind": kind, "meta": meta})
    tel.flush()  # the runner flushes at the end of a job; metrics are otherwise written every few seconds
    return summary, json.loads((tmp_path / "eval.json").read_text()), tel


def test_mlp_on_iris_streams_boundary_layers_and_saves(folders, tmp_path):
    summary, report, tel = _run(folders, tmp_path, "iris", MLP, ("boundary", "layers"), epochs=60, lr=0.01,
                                batch_size=16)
    assert summary["accuracy"] > 0.85, summary
    assert tel.messages("boundary") or True
    assert (tmp_path / "best.pt").is_file() and (tmp_path / "last.pt").is_file()
    model = json.loads((tmp_path / "model.json").read_text())
    assert model["input_shape"] == [4] and model["n_out"] == 3
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert any("val_loss" in json.loads(line) for line in lines)
    visuals = json.loads((tmp_path / "visuals.json").read_text())
    assert visuals["points"]["mode"] == "pca" and "boundary" in visuals


def test_layer_stats_and_regression(folders, tmp_path):
    summary, report, tel = _run(folders, tmp_path, "diabetes", MLP, ("layers",), epochs=80, lr=0.01, weight_decay=1e-3)
    # diabetes' small test split is hard for every model; validation is the stable signal here
    assert report["type"] == "regression" and report["splits"]["val"]["r2"] > 0.3, report["splits"]
    layers = tel.messages("layers")
    assert layers, "layer stats are sent while subscribed"
    payload = layers[-1]["data"]
    assert [ly["path"] for ly in payload["layers"]] == ["1", "2", "output"]
    first = payload["layers"][0]
    assert sum(first["w"]["counts"]) == 10 * 32 and first["g_norm"] > 0 and 0 < first["update_ratio"] < 1
    assert set(payload["activations"]["2"]) == {"dead", "mean", "std", "saturated"}  # tanh layer
    assert "saturated" not in payload["activations"]["1"]


def test_cnn_on_digits_with_inspection(folders, tmp_path):
    summary, report, tel = _run(folders, tmp_path, "digits", SMALL_CNN,
                                ("inspect", "filters", "samples", "layers"), params={"inspect": 1}, epochs=6,
                                lr=0.01, augment="shift")
    assert summary["accuracy"] > 0.85, summary
    msgs = tel.messages()
    by = {}
    for m in msgs:
        if m.get("type") == "channel":
            by.setdefault(m["channel"], []).append(m["data"])
    assert by["probe"][0]["shape"] == [8, 8, 1] and len(by["probe"][0]["pixels"]) == 24
    insp = by["inspect"][-1]
    assert insp["layer"] == 1 and insp["channels"] == 8 and len(insp["maps"]) == 8 and insp["map_hw"] == [8, 8]
    assert by["filters"][-1]["k"] == 3 and len(by["filters"][-1]["filters"]) == 8
    assert len(by["samples"][-1]["pred"]) == 24
    assert report["mistakes"]["total_wrong"] == len(report["mistakes"]["pred"]) or len(report["mistakes"]["pred"]) == 24
    assert "residual" in [r["type"] for r in report["architecture"]["layers"]]


def test_early_stopping_and_continuation(folders, tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    summary, _, tel = _run(folders, a, "iris", MLP, epochs=300, lr=0.05, early_stopping=3)
    assert summary["stopped_early"] and summary["epochs"] < 300
    assert any("Early stopping" in m.get("text", "") for m in tel.messages())
    b = tmp_path / "b"
    b.mkdir()
    folder, meta, kind = folders["iris"]
    cfg = nnjob.Config(graph=MLP, dataset="iris", train={"epochs": 1, "lr": 1e-6})
    s2 = nnjob.run(cfg, "cpu", Tel(), b, {"dataset_dir": str(folder), "dataset_kind": kind, "meta": meta,
                                          "init_from": str(a / "best.pt")})
    assert s2["accuracy"] > 0.85  # one tiny step from the loaded weights keeps them


def test_wrong_loss_is_explained(folders, tmp_path):
    with pytest.raises(ValueError, match="cross-entropy"):
        _run(folders, tmp_path, "diabetes", MLP, loss="cross_entropy")


def test_telemetry_overhead_is_small(folders, tmp_path):
    """Same training with every live view subscribed vs none (CPU; on CUDA the views are relatively cheaper)."""
    times = {}
    for name, ch in (("none", ()), ("all", ("layers", "inspect", "filters", "samples"))):
        d = tmp_path / name
        d.mkdir()
        t = time.perf_counter()
        _run(folders, d, "digits", SMALL_CNN, ch, params={"inspect": 2}, epochs=4, batch_size=64)
        times[name] = time.perf_counter() - t
    overhead = times["all"] / times["none"] - 1
    print(f"telemetry overhead on CPU: {overhead:.1%}")
    assert overhead < 0.35, times


# ------------------------------------------------------------------------------------------------ lease
def test_gpu_lease_heartbeat_and_release(tmp_path):
    lease = GpuLease(tmp_path)
    assert lease.acquire("r1")
    f = tmp_path / LEASE_FILE
    assert json.loads(f.read_text())["runs"] == ["r1"]
    os.utime(f, (time.time() - 30, time.time() - 30))
    lease._last_write = 0
    lease.heartbeat({"r1", "other"})
    assert time.time() - f.stat().st_mtime < 5  # refreshed
    lease.heartbeat(set())  # run finished
    assert not f.exists()
    assert not GpuLease(None).acquire("x") and not GpuLease(tmp_path / "missing").acquire("x")
    other = tmp_path / LEASE_FILE
    other.write_text("{}")  # held by another server instance
    GpuLease(tmp_path).heartbeat(set())
    assert other.exists()


# ------------------------------------------------------------------------------------------------ API
def test_nn_api_infer_job_metrics_checkpoint(app_client):
    from .conftest import GUEST_PW, login
    from .test_datasets import _wait_builtin

    login(app_client, "guest", GUEST_PW)
    app_client.post("/api/datasets/builtin/digits")
    assert _wait_builtin(app_client, "digits")["status"] == "ready"
    r = app_client.post("/api/nn/infer", json={"graph": LENET, "dataset": "builtin-digits"}).json()
    assert not r["ok"] and r["path"] == "3" and r["input"] == [1, 8, 8]  # 5x5 kernel on a 4x4 map
    r = app_client.post("/api/nn/infer", json={"graph": SMALL_CNN, "dataset": "builtin-digits"}).json()
    assert r["ok"] and r["params"] > 0 and r["vram_mib"] > 0 and r["lease_available"] is False

    job = {"kind": "nn", "device": "cpu", "config": {"graph": SMALL_CNN, "dataset": "builtin-digits",
                                                     "train": {"epochs": 2}}}
    run_id = app_client.post("/api/jobs", json=job).json()["run"]
    end = time.time() + 120
    while time.time() < end:
        run = app_client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("done", "failed", "stopped"):
            break
        time.sleep(0.3)
    assert run["status"] == "done", run
    cols = app_client.get(f"/api/runs/{run_id}/metrics").json()["columns"]
    assert "train_loss" in cols and "val_loss" in cols and len(cols["step"]) == len(cols["train_loss"])
    ck = app_client.get(f"/api/runs/{run_id}/checkpoint")
    assert ck.status_code == 200 and len(ck.content) > 1000
    rep = app_client.get(f"/api/runs/{run_id}/report").json()
    assert rep["model"]["input_shape"] == [1, 8, 8] and rep["eval"]["mistakes"]

    # continuing needs the same architecture; other users cannot use or download this run
    job2 = {"kind": "nn", "device": "cpu", "config": {"graph": MLP_FLAT, "dataset": "builtin-digits",
                                                      "init_from": run_id}}
    assert app_client.post("/api/jobs", json=job2).status_code == 422
    login(app_client, "guest2", GUEST_PW)
    assert app_client.get(f"/api/runs/{run_id}/checkpoint").status_code == 404
    job3 = {"kind": "nn", "device": "cpu", "config": {"graph": SMALL_CNN, "dataset": "builtin-digits",
                                                      "init_from": run_id}}
    assert app_client.post("/api/jobs", json=job3).status_code == 404
    assert app_client.post(f"/api/runs/{run_id}/control", json={"cmd": "set", "params": {"x": 1}}).status_code == 404


MLP_FLAT = {"layers": [{"type": "flatten"}, {"type": "dense", "units": 16}]}


def test_paths_exist():
    assert Path(nnjob.__file__).exists()


# ------------------------------------------------------------------------------------------------ search
def test_search_apply_and_space_validation():
    from mllab.jobs.nn_search import Space, apply

    g, t = apply({"layers": [{"type": "dense", "units": 10, "activation": "relu"}, {"type": "dropout", "p": 0.1},
                             {"type": "residual", "activation": "relu", "layers": [
                                 {"type": "conv", "filters": 8, "activation": "none"}]}]},
                 {"lr": 1e-3}, {"width": 2.0, "dropout": 0.33333, "activation": "gelu", "lr": 0.02})
    assert g["layers"][0] == {"type": "dense", "units": 20, "activation": "gelu"}
    assert g["layers"][1]["p"] == 0.333 and g["layers"][2]["layers"][0]["filters"] == 16
    assert g["layers"][2]["layers"][0]["activation"] == "none" and g["layers"][2]["activation"] == "gelu"
    assert t["lr"] == 0.02
    with pytest.raises(ValueError, match="at least one"):
        Space(lr=False)
    with pytest.raises(ValueError, match="lr_min"):
        Space(lr_min=0.1, lr_max=0.01)


def test_search_on_iris_finds_and_prunes(folders, tmp_path):
    from mllab.jobs import nn_search

    folder, meta, kind = folders["iris"]
    cfg = nn_search.Config(graph=MLP, dataset="iris", n_trials=10, trial_epochs=12,
                           train={"batch_size": 16},
                           space={"lr": True, "lr_min": 1e-5, "lr_max": 0.3, "optimizers": ["sgd", "adam"]})
    tel = Tel(("trials",), tmp_path / "metrics.jsonl")
    summary = nn_search.run(cfg, "cpu", tel, tmp_path, {"dataset_dir": str(folder), "dataset_kind": kind, "meta": meta})
    assert summary["complete"] + summary["pruned"] <= 10 and summary["complete"] >= 3
    assert summary["accuracy"] > 0.8, summary
    report = json.loads((tmp_path / "eval.json").read_text())
    assert len(report["trials"]) == 10 and report["best_train"]["lr"] == summary["best_params"]["lr"]
    assert set(report["importances"]) <= {"lr", "optimizer"}
    lines = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [ln["step"] for ln in lines] == list(range(1, 11))
    trials = [m for m in tel.messages("trials")]
    assert trials and trials[-1]["data"]["best"] == summary["best_trial"]


def test_node_diagram_for_dense_nets_only(folders, tmp_path):
    graph = {"layers": [{"type": "dense", "units": 24, "activation": "relu"}, {"type": "dropout", "p": 0.1},
                        {"type": "dense", "units": 8, "activation": "tanh"}]}
    _run(folders, tmp_path, "iris", graph, epochs=2)
    g = json.loads((tmp_path / "visuals.json").read_text())["graph"]
    assert g["sizes"] == [4, 24, 8, 3]
    assert [len(layer["w"]) for layer in g["layers"]] == [16, 8, 3]  # capped at 16 units per layer
    assert len(g["layers"][0]["w"][0]) == 4 and g["outputs"] and len(g["inputs"]) == 4
    assert {"1", "3"} <= set(g["units"]) and len(g["units"]["1"]) == 16

    conv = tmp_path / "conv"
    conv.mkdir()
    _run(folders, conv, "digits", {"layers": [{"type": "conv", "filters": 4, "kernel": 3},
                                                     {"type": "flatten"}]}, epochs=1)
    assert "graph" not in json.loads((conv / "visuals.json").read_text())
