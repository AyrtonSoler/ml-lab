"""Sequence models: text language models, forecasting, row-by-row images, live views and generation."""

import json
import time

import pytest

from mllab.datasets import Limits, builtin
from mllab.jobs import seq as seqjob
from mllab.nn import seq as S

from .test_nn import Tel


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    root = tmp_path_factory.mktemp("seqds")
    out = {}
    for key in ("sumas", "ondas", "digits"):
        res = builtin.materialize(key, root / key, root / "cache", Limits())
        out[key] = (root / key, res.meta, res.kind)
    return out


def _run(folders, tmp_path, ds, channels=(), **cfg):
    folder, meta, kind = folders[ds]
    c = seqjob.Config(dataset=ds, **cfg)
    tel = Tel(channels, tmp_path / "metrics.jsonl")
    summary = seqjob.run(c, "cpu", tel, tmp_path, {"dataset_dir": str(folder), "dataset_kind": kind, "meta": meta})
    msgs = tel.messages()
    by: dict = {}
    for m in msgs:
        if m.get("type") == "channel":
            by.setdefault(m["channel"], []).append(m["data"])
    return summary, json.loads((tmp_path / "eval.json").read_text()), by


def test_model_validation_and_param_count():
    with pytest.raises(ValueError, match="multiple of"):
        S.SeqModel(arch="transformer", hidden=100, heads=3)
    cfg = S.SeqModel(arch="transformer", hidden=64, heads=4, layers=2)
    m = S.build(cfg, "text", 32, 20, 20)
    assert sum(p.numel() for p in m.parameters()) == S.count_params(cfg, "text", 32, 20, 20)
    assert m.head.weight is m.inp.weight  # tied
    for arch in ("rnn", "lstm", "gru"):
        c = S.SeqModel(arch=arch, hidden=16, layers=2)
        assert S.count_params(c, "forecast", 10, 1, 1) > 0


def test_lstm_learns_sums_text(folders, tmp_path):
    summary, report, by = _run(folders, tmp_path, "sumas", ("hidden", "generate", "embedding"), window=24,
                               max_rows=4000, model={"arch": "lstm", "hidden": 96, "layers": 1, "embed": 16},
                               train={"epochs": 4, "steps_per_epoch": 120, "batch_size": 64, "lr": 0.01})
    # digits and operators carry ~3.7 bits each when read in isolation; a model with context must do much better
    assert report["unigram_bits"] > 3 and report["splits"]["val"]["bpc"] < 2.7, report["splits"]
    assert "+" in report["sample"]["text"] and "=" in report["sample"]["text"]
    h = by["hidden"][-1]
    assert h["t"] == 24 and len(h["tokens"]) == 24 and set(h["gates"]) == {"input", "forget", "output", "cell"}
    assert len(h["gates"]["forget"]) == 24 and len(h["units"]) == 64 or h["hidden_size"] == 96
    assert by["generate"] and by["embedding"][-1]["points"]
    model, meta = S.load_for_inference(tmp_path)
    g = S.generate(model, meta["vocab"], meta["block"], "12+3", 6, temperature=0.5, details=True)
    assert len(g["steps"]) == 6 and len(g["steps"][0]["top"]) == 5
    probs = [p for _, p in g["steps"][0]["top"]]
    assert probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1.0001 and g["steps"][0]["p"] > 0


def test_transformer_text_attention(folders, tmp_path):
    summary, report, by = _run(folders, tmp_path, "sumas", ("attention",), window=32, max_rows=3000,
                               model={"arch": "transformer", "hidden": 64, "heads": 4, "layers": 2, "dropout": 0.0},
                               train={"epochs": 3, "steps_per_epoch": 100, "batch_size": 32, "lr": 0.003})
    assert report["splits"]["val"]["bpc"] < 3.0, report["splits"]
    att = by["attention"][-1]
    assert len(att["maps"]) == 8 and att["causal"] and att["t"] == 32
    first = att["maps"][0]["map"]
    import base64

    m = list(base64.b64decode(first))
    assert len(m) == 32 * 32 and m[1] == 0  # causal: position 0 cannot look at position 1


def test_gru_forecast_beats_naive(folders, tmp_path):
    summary, report, by = _run(folders, tmp_path, "ondas", ("forecast",), window=48,
                               model={"arch": "gru", "hidden": 48, "layers": 1, "dropout": 0.0},
                               train={"epochs": 6, "batch_size": 64, "lr": 0.01})
    test = report["splits"]["test"]
    assert test["r2"] > 0.8 and test["rmse"] < test["naive_rmse"], test
    f = by["forecast"][-1]
    assert len(f["rollout"]) > 50 and len(f["true"]) == len(f["one_step"]) and f["column"] == "value"


def test_rows_classification(folders, tmp_path):
    summary, report, by = _run(folders, tmp_path, "digits", ("hidden",), model={"arch": "gru", "hidden": 64,
                                                                                 "layers": 1},
                               train={"epochs": 8, "batch_size": 32, "lr": 0.01})
    assert summary["accuracy"] > 0.8, summary
    assert report["type"] == "rows" and report["confusion"]
    assert by["hidden"][-1]["t"] == 8 and by["hidden"][-1]["image"]["shape"] == [8, 8, 1]


def test_text_upload_and_api(app_client):
    from .conftest import GUEST_PW, login

    login(app_client, "guest", GUEST_PW)
    text = ("hola mundo. " * 200 + "adiós.\n") * 3
    r = app_client.post("/api/datasets/upload?filename=cuento.txt&as_text=true", content=text.encode())
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["kind"] == "text"
    assert app_client.get(f"/api/datasets/{ds['id']}/text?limit=10").json()["text"] == "hola mundo"
    prof = app_client.get(f"/api/datasets/{ds['id']}").json()["profile"]
    assert prof["vocab"] == len(set(text)) and prof["chars_top"][0]["ch"] in "o "
    bad = app_client.post("/api/datasets/upload?filename=x.txt&as_text=true", content=b"\xff\xfe" + b"a" * 2000)
    assert bad.status_code == 422

    cfg = {"dataset": ds["id"], "window": 16, "model": {"arch": "gru", "hidden": 32, "layers": 1},
           "train": {"epochs": 1, "steps_per_epoch": 20, "batch_size": 16}}
    inf = app_client.post("/api/seq/infer", json=cfg).json()
    assert inf["mode"] == "text" and inf["n_in"] == len(set(text)) and inf["params"] > 0
    run_id = app_client.post("/api/jobs", json={"kind": "seq", "device": "cpu", "config": cfg}).json()["run"]
    end = time.time() + 90
    while time.time() < end:
        run = app_client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("done", "failed", "stopped"):
            break
        time.sleep(0.3)
    assert run["status"] == "done", run
    g = app_client.post(f"/api/runs/{run_id}/generate", json={"prompt": "hola", "length": 20}).json()
    assert len(g["text"]) == 20 and len(g["steps"]) == 20
    # continuing requires the same model; other users cannot generate from this run
    other = {**cfg, "model": {"arch": "lstm", "hidden": 32, "layers": 1}, "init_from": run_id}
    assert app_client.post("/api/jobs", json={"kind": "seq", "device": "cpu", "config": other}).status_code == 422
    login(app_client, "guest2", GUEST_PW)
    assert app_client.post(f"/api/runs/{run_id}/generate", json={"prompt": "a"}).status_code == 404


def test_db_migration_allows_text(tmp_path):
    import sqlite3

    from mllab.db import Database

    path = tmp_path / "old.sqlite3"
    # an "old" database: original CHECK constraint, user_version 0
    conn = sqlite3.connect(path)
    from mllab import db as dbmod

    conn.executescript(dbmod.SCHEMA.replace("('tabular', 'image', 'text')", "('tabular', 'image')"))
    conn.execute("INSERT INTO datasets VALUES ('a', NULL, 'x', 'image', 'builtin', 1, 1, 1, '{}', 0)")
    conn.commit()
    conn.close()
    d = Database(path)
    with d.connect() as c:
        c.execute("INSERT INTO datasets VALUES ('b', NULL, 'y', 'text', 'builtin', 1, 1, 1, '{}', 0)")
        assert [r[0] for r in c.execute("SELECT id FROM datasets ORDER BY id")] == ["a", "b"]
        assert c.execute("PRAGMA user_version").fetchone()[0] == 1
