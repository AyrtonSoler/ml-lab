"""Limits that protect the host machine from a guest (or anyone who can reach the sign-in page)."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.websockets import WebSocketDisconnect

from mllab import server
from mllab.config import Settings
from mllab.server import _client_ip

from .conftest import ADMIN_PW, GUEST_PW, login
from .test_datasets import upload
from .test_security import SMALL_JOB, _wait_done


def test_huge_bodies_are_refused_before_reading(app_client: TestClient, settings):
    big = b"x" * (settings.max_body_mb * 2**20 + 1)
    r = app_client.post("/api/auth/login", content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413

    def chunks():  # no Content-Length: the streamed size is counted
        for _ in range(settings.max_body_mb + 1):
            yield b" " * 2**20

    r = app_client.post("/api/auth/login", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_one_client_cannot_try_name_after_name(app_client: TestClient):
    codes = [app_client.post("/api/auth/login", json={"username": f"nobody{i}", "password": "x" * 12}).status_code
             for i in range(25)]
    assert codes[:20] == [401] * 20
    assert set(codes[20:]) == {429}


def _request(headers: dict[str, str], host: str) -> Request:
    return Request({"type": "http", "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
                    "client": (host, 1234)})


def test_forwarded_for_uses_the_proxys_entry():
    s = Settings(trust_proxy_headers=True)
    # A client can send its own X-Forwarded-For; the proxy appends the real address at the end.
    assert _client_ip(_request({"x-forwarded-for": "1.2.3.4, 100.90.80.70"}, "127.0.0.1"), s) == "100.90.80.70"
    # Only a proxy on loopback is trusted.
    assert _client_ip(_request({"x-forwarded-for": "1.2.3.4"}, "100.1.1.1"), s) == "100.1.1.1"
    assert _client_ip(_request({"x-forwarded-for": "1.2.3.4"}, "127.0.0.1"), Settings()) == "127.0.0.1"


def _npy_header_only(shape: tuple[int, ...]) -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {"descr": "<f8", "fortran_order": False, "shape": shape})
    return buf.getvalue()


def test_npz_that_declares_gigabytes_is_refused(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("X.npy", _npy_header_only((200_000, 100_000)))  # 160 GB if anyone allocated it
    r = upload(app_client, buf.getvalue(), "bomb.npz")
    assert r.status_code == 422
    assert "too large" in r.json()["detail"]


def test_parquet_over_the_uncompressed_limit_is_refused(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    buf = io.BytesIO()
    pd.DataFrame({"a": np.zeros(100_000), "b": np.zeros(100_000)}).to_parquet(buf)  # tiny on disk, 1.6 MB in memory
    app_client.app.state.st.datasets.limits.zip_max_uncompressed = 2**20
    r = upload(app_client, buf.getvalue(), "zeros.parquet")
    assert r.status_code == 422
    assert "too large" in r.json()["detail"]


def test_guest_disk_limits(app_client: TestClient, settings):
    login(app_client, "guest", GUEST_PW)
    run_id = app_client.post("/api/jobs", json=SMALL_JOB).json()["run"]
    assert _wait_done(app_client, run_id)["status"] == "done"

    settings.guest_runs_mb = 0  # their saved runs already use more than this
    r = app_client.post("/api/jobs", json=SMALL_JOB)
    assert r.status_code == 429 and "Delete some" in r.json()["detail"]

    settings.guest_runs_mb = 10_240
    settings.min_free_disk_gb = 10**9  # the disk is "almost full"
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 507
    assert upload(app_client, b"a,b\n1,2\n", "x.csv").status_code == 507
    assert app_client.get(f"/api/runs/{run_id}/code.zip").status_code == 507  # the ZIP would be written to disk


def test_quiet_websocket_closes_when_the_account_is_disabled(app_client: TestClient, monkeypatch):
    monkeypatch.setattr(server, "WS_RECHECK_SECONDS", 0.2)
    login(app_client, "guest", GUEST_PW)
    with app_client.websocket_connect("/api/ws") as ws:
        app_client.cookies.clear()
        login(app_client, "owner", ADMIN_PW)
        guest_id = next(u["id"] for u in app_client.get("/api/admin/users").json() if u["username"] == "guest")
        assert app_client.patch(f"/api/admin/users/{guest_id}", json={"disabled": True}).status_code == 200
        with pytest.raises(WebSocketDisconnect):
            for _ in range(50):
                ws.receive_json()
