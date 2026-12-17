"""Network bundles work outside the lab: unzipped, run in a separate Python process, predict.py gives the lab's
answers from raw rows or images, and train.py trains a new model that predict.py can use."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from mllab import bundle
from mllab import export as E
from mllab.bundle_runtime.fit_tabular import cast
from mllab.datasets import Limits, builtin
from mllab.datasets.prepare import Recipe, prepare_tabular
from mllab.jobs import nn as nnjob

from .test_bundle_preprocess import _frame
from .test_nn import MLP, SMALL_CNN, Tel


def _unzip(zip_path: Path, dest: Path) -> Path:
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    (folder,) = list(dest.iterdir())
    return folder


def _py(code: str, cwd: Path) -> str:
    """Runs code in a fresh, isolated interpreter (no mllab on the path), from a folder outside the bundle."""
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=cwd, capture_output=True, text=True,  # noqa: S603
                       timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def _script(args: list[str], cwd: Path) -> str:
    r = subprocess.run([sys.executable, "-I", *args], cwd=cwd, capture_output=True, text=True,  # noqa: S603
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def tabular_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("tab")
    ds = root / "ds"
    ds.mkdir()
    df = _frame(400)
    df.to_parquet(ds / "data.parquet")
    run_dir = root / "run"
    run_dir.mkdir()
    cfg = nnjob.Config(graph=MLP, dataset="t", recipe={"target": "y"}, train={"epochs": 3})
    nnjob.run(cfg, "cpu", Tel(), run_dir, {"dataset_dir": str(ds), "dataset_kind": "tabular", "meta": {}})
    run = {"id": "abcdef0123456789", "kind": "nn", "status": "done", "config": cfg.model_dump(), "summary": {}}
    return run, run_dir, df


def test_tabular_bundle_predicts_like_the_lab(tabular_run, tmp_path):
    run, run_dir, df = tabular_run
    folder = _unzip(bundle.build(run, run_dir), tmp_path / "x")
    names = {p.name for p in folder.iterdir()}
    assert {"model.py", "weights.pt", "predict.py", "train.py", "preprocess.py", "preprocess.json",
            "model_meta.json", "train_config.json", "README.md", "requirements.txt", "fit_tabular.py"} <= names

    # the lab's answer, by another road: the fitted sklearn pipeline and the lab's own module
    prep = prepare_tabular(df, Recipe(target="y"))
    spec = json.loads((run_dir / "preprocess.json").read_text())
    num = [c["name"] for c in spec["numeric"]]
    cat = [c["name"] for c in spec["categorical"]]
    X = np.asarray(prep.pipeline.transform(cast(df, num, cat)), dtype=np.float32)
    net, _, _ = E.build_module(run, run_dir)
    with torch.no_grad():
        want = torch.softmax(net(torch.from_numpy(X)), 1).numpy()

    raw = tmp_path / "rows.csv"
    df.to_csv(raw, index=False)
    out = _py(f"""
import json, sys
import pandas as pd
sys.path.insert(0, {str(folder)!r})
from predict import Predictor
p = Predictor()
rows = pd.read_csv({str(raw)!r})
print(json.dumps({{"proba": p.predict_proba(rows).tolist(), "pred": p.predict(rows)}}))
""", tmp_path)
    got = json.loads(out)
    np.testing.assert_allclose(np.array(got["proba"]), want, atol=1e-5)
    assert got["pred"] == [prep.classes[i] for i in want.argmax(1)]

    cli = _script([str(folder / "predict.py"), str(raw)], tmp_path).strip().splitlines()
    assert cli[0] == "row,prediction" and len(cli) == len(df) + 1
    assert [line.split(",")[1] for line in cli[1:]] == got["pred"]


def test_tabular_train_py_makes_a_working_model(tabular_run, tmp_path):
    run, run_dir, df = tabular_run
    folder = _unzip(bundle.build(run, run_dir), tmp_path / "x")
    data = tmp_path / "data.csv"
    df.to_csv(data, index=False)
    out = _script([str(folder / "train.py"), str(data), "--epochs", "2", "--out", str(tmp_path / "new"),
                   "--device", "cpu"], tmp_path)
    assert "epoch   2" in out and "saved to" in out
    report = json.loads(out.strip().splitlines()[-2])
    assert {"val_loss", "val_acc", "test_acc"} <= set(report)
    new = tmp_path / "new"
    assert (new / "weights.pt").is_file() and (new / "preprocess.json").is_file()
    cli = _script([str(new / "predict.py"), str(data), "--proba"], tmp_path).splitlines()
    assert cli[0] == "row,a,b,c" and len(cli) == len(df) + 1


@pytest.fixture(scope="module")
def image_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("img")
    res = builtin.materialize("digits", root / "digits", root / "cache", Limits())
    run_dir = root / "run"
    run_dir.mkdir()
    cfg = nnjob.Config(graph=SMALL_CNN, dataset="digits", train={"epochs": 1, "augment": "flip_shift"})
    nnjob.run(cfg, "cpu", Tel(), run_dir, {"dataset_dir": str(root / "digits"), "dataset_kind": "image",
                                            "meta": res.meta})
    run = {"id": "0123456789abcdef", "kind": "nn", "status": "done", "config": cfg.model_dump(), "summary": {}}
    return run, run_dir, root / "digits"


def test_image_bundle_predicts_and_retrains(image_run, tmp_path):
    run, run_dir, ds = image_run
    folder = _unzip(bundle.build(run, run_dir), tmp_path / "x")
    images = np.load(ds / "images.npy")[:40]  # (N, H, W, C) uint8
    np.save(tmp_path / "imgs.npy", images)
    module, _, _ = E.build_module(run, run_dir)  # normalization inside, float pixels in [0, 1]
    with torch.no_grad():
        x = torch.from_numpy(images.astype(np.float32) / 255).permute(0, 3, 1, 2)
        want = torch.softmax(module(x), 1).numpy()
    out = _py(f"""
import json, sys
import numpy as np
sys.path.insert(0, {str(folder)!r})
from predict import Predictor
print(json.dumps(Predictor().predict_proba(np.load({str(tmp_path / "imgs.npy")!r})).tolist()))
""", tmp_path)
    np.testing.assert_allclose(np.array(json.loads(out)), want, atol=1e-5)

    # a PNG through the command line gives the same class as the array
    from PIL import Image

    Image.fromarray(images[0, :, :, 0]).save(tmp_path / "one.png")
    cli = _script([str(folder / "predict.py"), str(tmp_path / "one.png")], tmp_path).splitlines()
    meta = json.loads((folder / "model_meta.json").read_text())
    assert cli[1].split(",")[1] == meta["classes"][int(want[0].argmax())]

    labels = np.load(ds / "labels.npy")
    np.savez(tmp_path / "train.npz", images=np.load(ds / "images.npy"), labels=labels)
    out = _script([str(folder / "train.py"), str(tmp_path / "train.npz"), "--epochs", "1",
                   "--out", str(tmp_path / "new"), "--device", "cpu"], tmp_path)
    assert "test_acc" in out
    cli = _script([str(tmp_path / "new" / "predict.py"), str(tmp_path / "one.png")], tmp_path).splitlines()
    assert len(cli) == 2


def test_listing_and_cache(tabular_run):
    run, run_dir, _ = tabular_run
    first = bundle.build(run, run_dir)
    mtime = first.stat().st_mtime
    assert bundle.build(run, run_dir).stat().st_mtime == mtime  # cached
    files = bundle.listing(run, run_dir)
    assert files[0]["path"] == "README.md" and "train.py" in files[0]["text"]
    weights = next(f for f in files if f["path"] == "weights.pt")
    assert weights["text"] is None and weights["size"] > 1000
    model = next(f for f in files if f["path"] == "model.py")
    compile(model["text"], "model.py", "exec")


def test_old_tabular_runs_ask_to_retrain(tabular_run, tmp_path):
    run, run_dir, _ = tabular_run
    old = tmp_path / "old"
    old.mkdir()
    for n in ("model.json", "best.pt"):
        (old / n).write_bytes((run_dir / n).read_bytes())
    with pytest.raises(bundle.BundleError, match="Train it again"):
        bundle.build(run, old)
