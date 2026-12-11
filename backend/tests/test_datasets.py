import io
import pickle
import time
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from .conftest import ADMIN_PW, GUEST_PW, login

CSV = b"a,b,color,label\n" + b"".join(
    f"{i % 7},{(i * 3) % 11},{'rojo' if i % 2 else 'azul'},{'si' if i % 3 else 'no'}\n".encode() for i in range(120))


def upload(client: TestClient, data: bytes, filename: str, name: str | None = None):
    params = {"filename": filename} | ({"name": name} if name else {})
    return client.post("/api/datasets/upload", params=params, content=data,
                       headers={"content-type": "application/octet-stream"})


def png_bytes(color: tuple[int, int, int], size=(20, 12)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_csv_upload_profile_rows_and_scatter(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    r = upload(app_client, CSV, "mis datos.csv")
    assert r.status_code == 201, r.text
    ds = r.json()
    assert (ds["kind"], ds["rows"], ds["cols"]) == ("tabular", 120, 4)
    assert ds["meta"]["target"] == "label"

    prof = app_client.get(f"/api/datasets/{ds['id']}").json()["profile"]
    cols = {c["name"]: c for c in prof["columns"]}
    assert cols["a"]["kind"] == "numeric" and cols["a"]["max"] == 6
    assert cols["color"]["kind"] == "categorical" and {t["value"] for t in cols["color"]["top"]} == {"rojo", "azul"}
    assert prof["target"]["task"] == "classification"
    assert prof["correlation"]["columns"] == ["a", "b"]

    rows = app_client.get(f"/api/datasets/{ds['id']}/rows", params={"offset": 100, "limit": 50}).json()
    assert rows["total"] == 120 and len(rows["rows"]) == 20 and rows["columns"] == ["a", "b", "color", "label"]
    sc = app_client.get(f"/api/datasets/{ds['id']}/scatter", params={"x": "a", "y": "b", "color": "label"}).json()
    assert len(sc["x"]) == 120 and sc["color"]["kind"] == "categorical"


def test_rejected_uploads(app_client: TestClient, settings):
    login(app_client, "guest", GUEST_PW)
    assert upload(app_client, pickle.dumps({"x": 1}), "model.pkl").status_code == 422
    assert upload(app_client, b"\x00\x01binary", "fake.csv").status_code == 422
    assert upload(app_client, b"not a parquet", "x.parquet").status_code == 422

    # NPZ with object arrays (pickle inside) is refused.
    buf = io.BytesIO()
    np.savez(buf, X=np.array([{"a": 1}, {"b": 2}], dtype=object))
    assert upload(app_client, buf.getvalue(), "evil.npz").status_code == 422

    # Size limit (guest: 100 MB by default; lowered here) -> 413 before storing anything.
    settings.max_upload_mb_user = 1
    assert upload(app_client, b"a,b\n" + b"1,2\n" * 400_000, "big.csv").status_code == 413
    assert list((settings.cache_dir / "uploads").glob("*")) == []


def test_image_zip_ignores_traversal_and_labels_by_folder(app_client: TestClient, settings):
    login(app_client, "guest", GUEST_PW)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(3):
            z.writestr(f"perros/{i}.png", png_bytes((200, 10, 10)))
            z.writestr(f"gatos/{i}.png", png_bytes((10, 10, 200)))
        z.writestr("../../escape/evil.png", png_bytes((0, 0, 0)))
        z.writestr("__MACOSX/perros/._0.png", b"junk")
        z.writestr("leeme.txt", b"hola")
    r = upload(app_client, buf.getvalue(), "mascotas.zip")
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["kind"] == "image" and ds["meta"]["classes"] == ["escape", "gatos", "perros"]
    assert ds["rows"] == 7
    assert not any(p.name == "evil.png" for p in settings.data_dir.rglob("*"))  # nothing extracted to disk
    imgs = app_client.get(f"/api/datasets/{ds['id']}/images", params={"label": 2}).json()
    assert imgs["total"] == 3 and imgs["shape"] == [12, 20, 3]


def test_datasets_are_private(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    ds_id = upload(app_client, CSV, "privado.csv").json()["id"]

    login(app_client, "guest2", GUEST_PW)
    assert app_client.get(f"/api/datasets/{ds_id}").status_code == 404
    assert app_client.get(f"/api/datasets/{ds_id}/rows").status_code == 404
    assert app_client.delete(f"/api/datasets/{ds_id}").status_code == 404
    assert all(d["id"] != ds_id for d in app_client.get("/api/datasets").json()["datasets"])
    job = {"kind": "toy_mlp", "device": "cpu", "config": {"dataset": ds_id, "steps": 5}}
    assert app_client.post("/api/jobs", json=job).status_code == 404

    login(app_client, "owner", ADMIN_PW)
    assert app_client.get(f"/api/datasets/{ds_id}").status_code == 200


def _wait_builtin(client: TestClient, key: str, timeout=60) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        b = next(b for b in client.get("/api/datasets").json()["builtin"] if b["key"] == key)
        if b["status"] == "ready" or b["status"].startswith("error"):
            return b
        time.sleep(0.2)
    raise AssertionError("built-in did not materialize")


def test_builtin_bundled_and_download_permissions(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    assert app_client.post("/api/datasets/builtin/mnist").status_code == 403  # internet downloads: admin only
    assert app_client.post("/api/datasets/builtin/nope").status_code == 404
    assert app_client.post("/api/datasets/builtin/iris").status_code == 202
    assert _wait_builtin(app_client, "iris")["status"] == "ready"
    ds = app_client.get("/api/datasets/builtin-iris").json()
    assert ds["rows"] == 150 and ds["profile"]["target"]["task"] == "classification"
    assert app_client.delete("/api/datasets/builtin-iris").status_code == 403  # guests can't delete built-ins

    app_client.post("/api/datasets/builtin/digits")
    assert _wait_builtin(app_client, "digits")["status"] == "ready"
    imgs = app_client.get("/api/datasets/builtin-digits/images", params={"limit": 4}).json()
    assert imgs["shape"] == [8, 8, 1] and len(imgs["items"]) == 4


def test_prepare_fits_scaler_on_train_only(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(10, 3, 400), "cat": rng.choice(["a", "b", "c"], 400),
                       "y": rng.integers(0, 2, 400)})
    df.loc[::17, "x"] = np.nan
    ds_id = upload(app_client, df.to_csv(index=False).encode(), "d.csv").json()["id"]
    recipe = {"target": "y", "val": 0.2, "test": 0.2, "scaling": "standard", "missing": "median", "seed": 3}
    r = app_client.post(f"/api/datasets/{ds_id}/prepare", json=recipe)
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["task"] == "classification" and s["scaler_fitted_on"] == "train"
    assert {k: v["rows"] for k, v in s["splits"].items()} == {"train": 240, "val": 80, "test": 80}
    assert s["features_out"] == 4  # x + one-hot(a, b, c)

    # The scaler mean must be the TRAIN mean (after imputation), not the full-dataset mean.
    from sklearn.model_selection import train_test_split

    idx = np.arange(400)
    rest, _test = train_test_split(idx, test_size=0.2, random_state=3, stratify=df["y"])
    train, _val = train_test_split(rest, test_size=0.25, random_state=3, stratify=df["y"].to_numpy()[rest])
    xt = df["x"].to_numpy()[train]
    xt = np.where(np.isnan(xt), np.nanmedian(xt), xt)
    assert s["scaler_params"]["mean"]["x"] == pytest.approx(xt.mean(), abs=1e-4)
    assert s["scaler_params"]["mean"]["x"] != pytest.approx(np.nanmean(df["x"]), abs=1e-4)

    bad = app_client.post(f"/api/datasets/{ds_id}/prepare", json={"target": "nope"})
    assert bad.status_code == 422
    assert app_client.post(f"/api/datasets/{ds_id}/prepare", json={"val": 0.4, "test": 0.5}).status_code == 422


def test_synthetic_drawn_and_training_on_dataset(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    r = app_client.post("/api/datasets/synthetic",
                        json={"name": "lunas", "spec": {"generator": "moons", "points": 200, "noise": 0.1}})
    assert r.status_code == 201
    moons = r.json()
    assert moons["cols"] == 3 and moons["meta"]["target"] == "label"

    pts = [{"x": -0.5, "y": 0.1 * i, "label": 0} for i in range(5)] + [{"x": 0.5, "y": 0.1 * i, "label": 3}
                                                                       for i in range(5)]
    drawn = app_client.post("/api/datasets/drawn", json={"name": "a mano", "spec": {"points": pts}})
    assert drawn.status_code == 201
    bad = app_client.post("/api/datasets/drawn", json={"name": "x", "spec": {"points": [{"x": 9, "y": 0}] * 5}})
    assert bad.status_code == 422

    job = {"kind": "toy_mlp", "device": "cpu", "config": {"dataset": moons["id"], "steps": 300, "hidden": [8]}}
    run_id = app_client.post("/api/jobs", json=job).json()["run"]
    end = time.time() + 60
    while time.time() < end:
        run = app_client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("done", "failed"):
            break
        time.sleep(0.2)
    assert run["status"] == "done", run
    assert run["summary"]["acc"] > 0.8
