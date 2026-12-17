"""Exports (ONNX checked against PyTorch with ONNX's reference evaluator; torch.export), HTML reports, deletion."""

import json

import numpy as np
import pytest
import torch

from mllab import export as E
from mllab import report
from mllab.datasets import Limits, builtin
from mllab.jobs import nn as nnjob
from mllab.jobs import rl, seq, vae

from .test_nn import SMALL_CNN, Tel
from .test_rl import Tel as RLTel


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("exp")
    out = {}
    for key in ("digits", "sumas"):
        res = builtin.materialize(key, root / key, root / "cache", Limits())
        out[key] = {"dataset_dir": str(root / key), "dataset_kind": res.kind, "meta": res.meta}
    return out


def _check(run: dict, run_dir, atol=1e-3):
    module, example, desc = E.build_module(run, run_dir)
    with torch.no_grad():
        want = module(example).numpy()
    path, desc2 = E.export(run, run_dir, "onnx")
    assert desc2 == desc and path.stat().st_size > 1000
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = onnx.load(str(path))
    props = {p.key: p.value for p in model.metadata_props}
    assert props["kind"] == run["kind"] and "input" in props
    got = ReferenceEvaluator(model).run(None, {"input": example.numpy()})[0]
    np.testing.assert_allclose(got, want, atol=atol, rtol=1e-3)
    pt2, _ = E.export(run, run_dir, "pt2")
    with torch.no_grad():
        np.testing.assert_allclose(torch.export.load(str(pt2)).module()(example).numpy(), want, atol=1e-5)
    # cached: a second export does not rebuild the file
    mtime = path.stat().st_mtime
    assert E.export(run, run_dir, "onnx")[0].stat().st_mtime == mtime
    return desc


def test_export_image_cnn(ds, tmp_path):
    cfg = nnjob.Config(graph={"layers": SMALL_CNN["layers"]}, dataset="digits", train={"epochs": 1})
    nnjob.run(cfg, "cpu", Tel(), tmp_path, ds["digits"])
    desc = _check({"id": "a" * 12, "kind": "nn", "config": cfg.model_dump()}, tmp_path)
    assert "[0, 1]" in desc["input"] and len(desc["classes"]) == 10


def test_export_char_transformer(ds, tmp_path):
    cfg = seq.Config(dataset="sumas", window=16, max_rows=2000,
                     model={"arch": "transformer", "hidden": 32, "heads": 2, "layers": 1},
                     train={"epochs": 1, "steps_per_epoch": 10})
    seq.run(cfg, "cpu", Tel(), tmp_path, ds["sumas"])
    desc = _check({"id": "b" * 12, "kind": "seq", "config": cfg.model_dump()}, tmp_path)
    assert len(desc["vocab"]) == 13


def test_export_vae_decoder(ds, tmp_path):
    cfg = vae.Config(dataset="digits", epochs=1, hidden=[32])
    vae.run(cfg, "cpu", Tel(), tmp_path, ds["digits"])
    _check({"id": "c" * 12, "kind": "vae", "config": cfg.model_dump()}, tmp_path)


@pytest.mark.parametrize("algo", ["dqn", "ppo", "neuro"])
def test_export_rl_policy(tmp_path, algo):
    cfg = rl.Config(env="atrapa", algo=algo, steps=1500, warmup=200, generations=2, population=6, hidden=[8])
    rl.run(cfg, "cpu", RLTel(), tmp_path)
    run = {"id": "d" * 12, "kind": "rl", "config": cfg.model_dump()}
    _check(run, tmp_path)
    if algo == "neuro":  # the exported net acts like the evolved one
        from mllab.rl import agents, envs

        agent = agents.Neuro(envs.Atrapa, cfg, 0)
        agent.best_w = torch.load(tmp_path / "policy.pt", weights_only=True)["weights"].numpy()
        module, _, _ = E.build_module(run, tmp_path)
        o = envs.Atrapa(5).reset()
        np.testing.assert_allclose(module(torch.from_numpy(o)[None])[0].detach().numpy(), agent.policy(o)[1],
                                   atol=1e-5)


def test_html_report_is_static_and_escaped(tmp_path):
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps({"step": i, "train_loss": 1 / (i + 1)})
                                                      for i in range(20)))
    ev = {"splits": {"test": {"accuracy": 0.9}}, "confusion": [[3, 1], [0, 4]], "classes": ["<b>a</b>", "b"],
          "eval_split": "test"}
    (tmp_path / "eval.json").write_text(json.dumps(ev))
    run = {"id": "e" * 12, "kind": "nn", "status": "done", "device": "cpu", "created_at": 0, "ended_at": 5,
           "config": {"name": "<script>alert(1)</script>"}, "summary": {"accuracy": 0.9}}
    page = report.render(run, tmp_path)
    assert "<script" not in page and "&lt;script&gt;" in page and "&lt;b&gt;a&lt;/b&gt;" in page
    assert "<polyline" in page and "Confusion matrix" in page


def test_export_report_and_delete_api(app_client):
    from .conftest import ADMIN_PW, GUEST_PW, login
    from .test_security import _wait_done

    login(app_client, "guest", GUEST_PW)
    r = app_client.post("/api/jobs", json={"kind": "rl", "config": {"env": "pendulo", "algo": "neuro", "generations": 2,
                                                                     "population": 6, "hidden": [8]}})
    run_id = r.json()["run"]
    assert _wait_done(app_client, run_id, 60)["status"] == "done"
    assert app_client.get("/api/export/formats").json() == {"onnx": True, "pt2": True}
    ex = app_client.get(f"/api/runs/{run_id}/export?format=pt2")
    assert ex.status_code == 200 and "x-model-info" in ex.headers and len(ex.content) > 500
    page = app_client.get(f"/api/runs/{run_id}/report.html")
    assert page.status_code == 200 and "script-src" not in page.headers["content-security-policy"]
    assert "default-src 'none'" in page.headers["content-security-policy"]
    code = app_client.get(f"/api/runs/{run_id}/code")
    assert code.status_code == 200
    files = {f["path"]: f for f in code.json()["files"]}
    assert code.json()["files"][0]["path"] == "README.md" and files["play.py"]["text"].startswith('"""')
    assert files["policy.pt"]["text"] is None and files["policy.pt"]["size"] > 100
    z = app_client.get(f"/api/runs/{run_id}/code.zip")
    assert z.status_code == 200 and z.headers["content-type"] == "application/zip" and z.content[:2] == b"PK"
    login(app_client, "owner", ADMIN_PW)
    assert any(e["action"] == "run.export" and e["detail"].get("format") == "code"
               for e in app_client.get("/api/admin/audit").json())
    login(app_client, "guest2", GUEST_PW)
    assert app_client.get(f"/api/runs/{run_id}/export").status_code == 404
    assert app_client.get(f"/api/runs/{run_id}/code").status_code == 404
    assert app_client.get(f"/api/runs/{run_id}/code.zip").status_code == 404
    assert app_client.delete(f"/api/runs/{run_id}").status_code == 404
    login(app_client, "guest", GUEST_PW)
    assert app_client.delete(f"/api/runs/{run_id}").status_code == 200
    assert app_client.get(f"/api/runs/{run_id}").status_code == 404
