"""Sequence, autoencoder and reinforcement learning bundles, unzipped and run in a separate isolated Python: the
model answers as in the lab, and train.py, on the CPU with the same data, makes the same weights."""

import json

import numpy as np
import pytest
import torch

from mllab import bundle
from mllab.datasets import Limits, builtin
from mllab.jobs import rl, seq, vae

from .test_bundle_nn import _py, _script, _unzip
from .test_nn import Tel
from .test_rl import Tel as RLTel


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("more")
    out = {}
    for key in ("digits", "sumas", "ondas"):
        res = builtin.materialize(key, root / key, root / "cache", Limits())
        out[key] = {"dataset_dir": str(root / key), "dataset_kind": res.kind, "meta": res.meta}
    folder = root / "digits"
    np.savez(root / "digits.npz", images=np.load(folder / "images.npy"), labels=np.load(folder / "labels.npy"))
    out["digits_npz"] = root / "digits.npz"
    return out


def _same_weights(a, b):
    wa = torch.load(a, map_location="cpu", weights_only=True)
    wb = torch.load(b, map_location="cpu", weights_only=True)
    assert wa.keys() == wb.keys()
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], rtol=0, atol=1e-6, msg=k)


def _bundle(run, run_dir, tmp_path):
    return _unzip(bundle.build(run, run_dir), tmp_path / "x")


def test_text_bundle_generates_like_the_lab_and_retrains(ds, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = seq.Config(dataset="sumas", window=16, max_rows=2000,
                     model={"arch": "lstm", "hidden": 32, "layers": 2, "embed": 16},
                     train={"epochs": 2, "steps_per_epoch": 15, "batch_size": 16})
    seq.run(cfg, "cpu", Tel(), run_dir, ds["sumas"])
    run = {"id": "a" * 16, "kind": "seq", "status": "done", "config": cfg.model_dump(), "summary": {}}
    b = _bundle(run, run_dir, tmp_path)
    assert {"seq_model.py", "weights.pt", "predict.py", "train.py", "README.md"} <= {p.name for p in b.iterdir()}

    from mllab.nn.seq import generate, load_for_inference

    model, meta = load_for_inference(run_dir)
    want = generate(model, meta["vocab"], meta["block"], "12+", 40, 0.8)["text"]
    got = _py(f"""
import sys
sys.path.insert(0, {str(b)!r})
from predict import Predictor
p = Predictor({str(b)!r})
print(p.generate("12+", chars=40, temperature=0.8), end="")
print("|" + str(len(p.next_char("12+")) == 5), end="")
""", tmp_path)
    assert got == want + "|True"
    assert _script([str(b / "predict.py"), "12+", "--chars", "10"], tmp_path).strip()

    text = (ds["sumas"]["dataset_dir"]) + "/text.txt"
    out = _script([str(b / "train.py"), text, "--out", str(tmp_path / "new"), "--device", "cpu"], tmp_path)
    assert "saved to" in out
    _same_weights(b / "weights.pt", tmp_path / "new" / "weights.pt")


def test_forecast_bundle_and_retrain(ds, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = seq.Config(dataset="ondas", window=24, model={"arch": "transformer", "hidden": 16, "heads": 2, "layers": 1},
                     train={"epochs": 2, "batch_size": 32})
    seq.run(cfg, "cpu", Tel(), run_dir, ds["ondas"])
    run = {"id": "b" * 16, "kind": "seq", "status": "done", "config": cfg.model_dump(), "summary": {}}
    b = _bundle(run, run_dir, tmp_path)
    meta = json.loads((b / "model_meta.json").read_text())
    data = ds["ondas"]["dataset_dir"] + "/data.parquet"

    from mllab.nn.seq import load_for_inference

    model, m = load_for_inference(run_dir)
    import pandas as pd

    y = pd.read_parquet(data)[meta["column"]].to_numpy(np.float64)
    x = torch.tensor((y[-m["block"]:] - m["mean"]) / m["std"], dtype=torch.float32)[None, :, None]
    with torch.no_grad():
        want = float(model(x)[0, -1, 0]) * m["std"] + m["mean"]
    out = _script([str(b / "predict.py"), data, "--steps", "3"], tmp_path).splitlines()
    assert len(out) == 3 and abs(float(out[0].split(",")[1]) - want) < 1e-4 * max(1, abs(want))

    _script([str(b / "train.py"), data, "--out", str(tmp_path / "new"), "--device", "cpu"], tmp_path)
    _same_weights(b / "weights.pt", tmp_path / "new" / "weights.pt")


def test_rows_bundle_classifies_and_retrains(ds, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = seq.Config(dataset="digits", model={"arch": "gru", "hidden": 24, "layers": 1},
                     train={"epochs": 2, "batch_size": 64})
    seq.run(cfg, "cpu", Tel(), run_dir, ds["digits"])
    run = {"id": "c" * 16, "kind": "seq", "status": "done", "config": cfg.model_dump(), "summary": {}}
    b = _bundle(run, run_dir, tmp_path)
    images = np.load(ds["digits"]["dataset_dir"] + "/images.npy")[:50]
    np.save(tmp_path / "imgs.npy", images)
    got = json.loads(_py(f"""
import json, sys
import numpy as np
sys.path.insert(0, {str(b)!r})
from predict import Predictor
p = Predictor({str(b)!r})
print(json.dumps(p.predict_proba(np.load({str(tmp_path / 'imgs.npy')!r})).tolist()))
""", tmp_path))

    from mllab.nn.seq import load_for_inference

    model, m = load_for_inference(run_dir)
    h, w, c = m["img_shape"]
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255).sub(m["mean"]).div(m["std"])
    with torch.no_grad():
        want = torch.softmax(model(x.permute(0, 2, 1, 3).reshape(50, h, c * w)), -1).numpy()
    np.testing.assert_allclose(np.array(got), want, atol=1e-5)

    _script([str(b / "train.py"), str(ds["digits_npz"]), "--out", str(tmp_path / "new"), "--device", "cpu"], tmp_path)
    _same_weights(b / "weights.pt", tmp_path / "new" / "weights.pt")


def test_vae_bundle_encodes_decodes_and_retrains(ds, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = vae.Config(dataset="digits", epochs=2, hidden=[32], latent=2)
    vae.run(cfg, "cpu", Tel(), run_dir, ds["digits"])
    run = {"id": "d" * 16, "kind": "vae", "status": "done", "config": cfg.model_dump(), "summary": {"val_loss": 1.0}}
    b = _bundle(run, run_dir, tmp_path)
    model, meta = vae.load_decoder(run_dir)
    with torch.no_grad():
        want = vae.to_image(model["dec"](torch.tensor([[0.3, -0.7]]))[0], meta["shape"])
    got = np.array(json.loads(_py(f"""
import json, sys
sys.path.insert(0, {str(b)!r})
from predict import Autoencoder
ae = Autoencoder({str(b)!r})
print(json.dumps(ae.decode([0.3, -0.7])[0].tolist()))
""", tmp_path)), dtype=np.uint8)
    np.testing.assert_array_equal(got, want)
    _script([str(b / "predict.py"), "sample", "4", "--out", str(tmp_path / "s.png")], tmp_path)
    assert (tmp_path / "s.png").stat().st_size > 50

    _script([str(b / "train.py"), str(ds["digits_npz"]), "--out", str(tmp_path / "new"), "--device", "cpu"], tmp_path)
    _same_weights(b / "weights.pt", tmp_path / "new" / "weights.pt")


@pytest.mark.parametrize("algo", ["dqn", "ppo", "neuro"])
def test_rl_bundle_plays_and_retrains(tmp_path, algo):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = rl.Config(env="atrapa", algo=algo, steps=1500, warmup=200, generations=2, population=6, hidden=[8])
    summary = rl.run(cfg, "cpu", RLTel(), run_dir)
    run = {"id": "e" * 16, "kind": "rl", "status": "done", "config": cfg.model_dump(), "summary": summary}
    b = _bundle(run, run_dir, tmp_path)
    out = _script([str(b / "play.py"), "--games", "10", "--seed", str(cfg.seed + 10_000)], tmp_path)
    mean = float(out.strip().splitlines()[-1].split()[1])
    assert mean == pytest.approx(summary["eval_return"], abs=1e-3)  # the same games the lab scored it on

    _script([str(b / "train.py"), "--out", str(tmp_path / "new")], tmp_path)
    _same_weights(b / "policy.pt", tmp_path / "new" / "policy.pt")


def test_old_rows_runs_ask_to_retrain(ds, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = seq.Config(dataset="digits", model={"arch": "rnn", "hidden": 8, "layers": 1}, train={"epochs": 1})
    seq.run(cfg, "cpu", Tel(), run_dir, ds["digits"])
    meta = json.loads((run_dir / "model.json").read_text())
    del meta["img_shape"]
    (run_dir / "model.json").write_text(json.dumps(meta))
    with pytest.raises(bundle.BundleError, match="Train it again"):
        bundle.files({"id": "f" * 16, "kind": "seq", "config": cfg.model_dump()}, run_dir)
