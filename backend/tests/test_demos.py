"""Demos: explaining an image classifier (saliency, Grad-CAM, layers) and the autoencoder's latent space."""

import base64

import numpy as np

from .conftest import GUEST_PW, login
from .test_datasets import _wait_builtin
from .test_nn import SMALL_CNN
from .test_security import _wait_done


def _digits(client):
    client.post("/api/datasets/builtin/digits")
    assert _wait_builtin(client, "digits")["status"] == "ready"


def test_explain_drawn_digit(app_client):
    login(app_client, "guest", GUEST_PW)
    _digits(app_client)
    job = {"kind": "nn", "device": "cpu", "config": {"graph": SMALL_CNN, "dataset": "builtin-digits",
                                                     "train": {"epochs": 6}}}
    run_id = app_client.post("/api/jobs", json=job).json()["run"]
    assert _wait_done(app_client, run_id, 120)["status"] == "done"

    one = np.zeros((8, 8, 1), np.uint8)  # a vertical stroke, roughly a "1"
    one[1:7, 3:5] = 255
    r = app_client.post(f"/api/runs/{run_id}/explain", json={"pixels": base64.b64encode(one.tobytes()).decode()})
    assert r.status_code == 200, r.text
    ex = r.json()
    assert len(ex["probs"]) == 10 and abs(sum(ex["probs"]) - 1) < 1e-3 and ex["target"] == int(np.argmax(ex["probs"]))
    sal = np.frombuffer(base64.b64decode(ex["saliency"]), np.uint8)
    assert sal.size == 64 and sal.max() == 255
    assert ex["gradcam"] and len(base64.b64decode(ex["gradcam"]["map"])) == 64
    assert ex["layers"][0]["kind"] == "maps" and ex["layers"][-1]["kind"] in ("maps", "vector")
    assert [ly["type"] for ly in ex["layers"]] == [ly["type"] for ly in SMALL_CNN["layers"]]  # named for the UI
    # asking about another class works too; wrong sizes and other users are refused
    other = app_client.post(f"/api/runs/{run_id}/explain", json={"pixels": base64.b64encode(one.tobytes()).decode(),
                                                                 "target": 7}).json()
    assert other["target"] == 7
    bad = app_client.post(f"/api/runs/{run_id}/explain", json={"pixels": base64.b64encode(b"x" * 10).decode()})
    assert bad.status_code == 422
    login(app_client, "guest2", GUEST_PW)
    assert app_client.post(f"/api/runs/{run_id}/explain", json={"pixels": ""}).status_code == 404


def test_vae_latent_space(app_client):
    login(app_client, "guest", GUEST_PW)
    _digits(app_client)
    job = {"kind": "vae", "device": "cpu", "config": {"dataset": "builtin-digits", "epochs": 8, "hidden": [128],
                                                      "batch_size": 128}}
    r = app_client.post("/api/jobs", json=job)
    assert r.status_code == 201, r.text
    run_id = r.json()["run"]
    assert _wait_done(app_client, run_id, 120)["status"] == "done"
    rep = app_client.get(f"/api/runs/{run_id}/report").json()
    vis = rep["visuals"]
    assert len(vis["latent"]["x"]) == len(vis["latent"]["label"]) > 100
    assert len(vis["manifold"]["tiles"]) == 121 and len(vis["recon"]["rec"]) == 10
    d = app_client.post(f"/api/runs/{run_id}/decode", json={"points": [[0, 0], [1.5, -1]]}).json()
    assert d["shape"] == [8, 8, 1] and len(base64.b64decode(d["images"][0])) == 64
    a, b = (np.frombuffer(base64.b64decode(x), np.uint8) for x in d["images"])
    assert np.abs(a.astype(int) - b).sum() > 0  # different points, different images
    assert app_client.post(f"/api/runs/{run_id}/decode", json={"points": [[1e9, 0]]}).status_code == 422
    # an image job on a table is refused
    bad = app_client.post("/api/jobs", json={"kind": "vae", "config": {"dataset": "builtin-iris"}})
    assert bad.status_code in (404, 422)
