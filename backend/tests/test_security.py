import time

from fastapi.testclient import TestClient

from mllab.availability import UNAVAILABLE_FLAG

from .conftest import ADMIN_PW, GUEST_PW, login, set_host_status

SMALL_JOB = {"kind": "toy_mlp", "device": "cpu", "config": {"points": 90, "steps": 30, "hidden": [4]}}


def test_health_is_public_and_minimal(app_client: TestClient):
    r = app_client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert r.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_every_other_route_requires_login(app_client: TestClient):
    checked = 0
    for route in app_client.app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/") or path in ("/api/health", "/api/auth/login", "/api/auth/redeem", "/api/ws"):
            continue
        for method in route.methods - {"HEAD", "OPTIONS"}:
            url = path.replace("{run_id}", "abc")
            r = app_client.request(method, url, json={})
            assert r.status_code == 401, f"{method} {url} -> {r.status_code}"
            checked += 1
    assert checked >= 8


def test_websocket_requires_login(app_client: TestClient):
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect) as e, app_client.websocket_connect("/api/ws") as ws:
        ws.receive_json()
    assert e.value.code == 4401


def test_login_cookie_flags_and_bad_password(app_client: TestClient):
    r = app_client.post("/api/auth/login", json={"username": "owner", "password": "wrong-password"})
    assert r.status_code == 401
    r = app_client.post("/api/auth/login", json={"username": "owner", "password": ADMIN_PW})
    assert r.status_code == 200
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie


def test_login_throttle(app_client: TestClient):
    for _ in range(5):
        app_client.post("/api/auth/login", json={"username": "guest", "password": "nope-nope-nope"})
    r = app_client.post("/api/auth/login", json={"username": "guest", "password": GUEST_PW})
    assert r.status_code == 429


def test_csrf_and_origin_required_for_writes(app_client: TestClient):
    csrf = login(app_client, "owner", ADMIN_PW)
    del app_client.headers["x-csrf-token"]
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 403
    r = app_client.post("/api/jobs", json=SMALL_JOB,
                        headers={"x-csrf-token": csrf, "origin": "https://evil.example"})
    assert r.status_code == 403
    r = app_client.post("/api/jobs", json=SMALL_JOB, headers={"x-csrf-token": csrf, "origin": "http://testserver"})
    assert r.status_code == 201


def test_logout_invalidates_session(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    assert app_client.get("/api/auth/me").status_code == 200
    assert app_client.post("/api/auth/logout").status_code == 200
    assert app_client.get("/api/auth/me").status_code == 401


def test_config_is_validated_no_arbitrary_input(app_client: TestClient):
    login(app_client, "owner", ADMIN_PW)
    bad = [
        {"kind": "os.system", "config": {}},
        {"kind": "toy_mlp", "config": {"hidden": [100000]}},
        {"kind": "toy_mlp", "config": {"__import__": "os"}},
        {"kind": "toy_mlp", "device": "cuda:99", "config": {}},
    ]
    codes = [app_client.post("/api/jobs", json=b).status_code for b in bad]
    assert codes == [404, 422, 422, 422]


def _wait_done(client: TestClient, run_id: str, timeout: float = 60) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("done", "failed", "stopped"):
            return run
        time.sleep(0.2)
    raise AssertionError("run did not finish")


def test_guests_cannot_see_each_others_runs(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    run_id = app_client.post("/api/jobs", json=SMALL_JOB).json()["run"]
    assert _wait_done(app_client, run_id)["status"] == "done"

    login(app_client, "guest2", GUEST_PW)
    assert app_client.get(f"/api/runs/{run_id}").status_code == 404
    assert app_client.post(f"/api/runs/{run_id}/control", json={"cmd": "stop"}).status_code == 404
    assert all(r["id"] != run_id for r in app_client.get("/api/runs").json())

    login(app_client, "owner", ADMIN_PW)
    assert app_client.get(f"/api/runs/{run_id}").status_code == 200


def test_guest_blocked_while_owner_uses_pc(app_client: TestClient, settings):
    set_host_status(settings, state="running", owner_active=True, owner_reason="presence")
    login(app_client, "guest", GUEST_PW)
    r = app_client.post("/api/jobs", json=SMALL_JOB)
    assert r.status_code == 423
    assert r.json()["detail"]["message"] == "El laboratorio no está disponible en este momento"
    assert app_client.get("/api/availability").json()["you_can_train"] is False
    assert "host" not in app_client.get("/api/availability").json()  # guests don't see host details

    login(app_client, "owner", ADMIN_PW)
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 201


def test_unavailable_switch_and_game_mode(app_client: TestClient, settings):
    login(app_client, "guest", GUEST_PW)
    flag = settings.supervisor_status.parent / UNAVAILABLE_FLAG
    flag.touch()
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 423
    flag.unlink()
    set_host_status(settings, state="paused-game")
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 423
    set_host_status(settings, state="running", owner_active=False)
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 201


def test_guest_job_limit(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    long_job = {**SMALL_JOB, "config": {**SMALL_JOB["config"], "steps": 50000}}
    run_id = app_client.post("/api/jobs", json=long_job).json()["run"]
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 429
    app_client.post(f"/api/runs/{run_id}/control", json={"cmd": "stop"})
    assert _wait_done(app_client, run_id)["status"] == "stopped"
