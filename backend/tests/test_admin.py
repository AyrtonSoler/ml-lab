"""F7: invitations, admin panel, guest quotas."""

import time

from fastapi.testclient import TestClient

from mllab.auth import Accounts
from mllab.config import Settings
from mllab.db import Database
from mllab.runner import JobManager

from .conftest import ADMIN_PW, GUEST_PW, login


def _fresh(client: TestClient):
    client.cookies.clear()
    client.headers.pop("x-csrf-token", None)


def test_invitation_flow(app_client: TestClient):
    login(app_client, "owner", ADMIN_PW)
    r = app_client.post("/api/admin/invites", json={"hours": 2, "note": "amigo"})
    assert r.status_code == 201
    code, inv_id = r.json()["code"], r.json()["id"]
    assert len(code) >= 30
    listed = app_client.get("/api/admin/invites").json()
    assert listed[0]["state"] == "open" and "code" not in listed[0] and "token_hash" not in listed[0]

    _fresh(app_client)
    bad = app_client.post("/api/auth/redeem", json={"code": "x" * 32, "username": "nuevo", "password": "p" * 12})
    assert bad.status_code == 400
    weak = app_client.post("/api/auth/redeem", json={"code": code, "username": "nuevo", "password": "corta"})
    assert weak.status_code == 400  # the invitation is not consumed by a rejected password
    ok = app_client.post("/api/auth/redeem", json={"code": code, "username": "nuevo", "password": "p" * 12})
    assert ok.status_code == 200 and ok.json()["user"]["role"] == "user"
    app_client.headers["x-csrf-token"] = ok.json()["csrf"]
    assert app_client.get("/api/auth/me").json()["user"]["username"] == "nuevo"
    assert app_client.get("/api/admin/users").status_code == 403  # guests never reach the admin API
    assert app_client.post("/api/admin/invites", json={}).status_code == 403

    _fresh(app_client)
    again = app_client.post("/api/auth/redeem", json={"code": code, "username": "otro", "password": "p" * 12})
    assert again.status_code == 400  # single use
    login(app_client, "owner", ADMIN_PW)
    assert app_client.get("/api/admin/invites").json()[0]["state"] == "used"
    assert app_client.delete(f"/api/admin/invites/{inv_id}").status_code == 404  # used: cannot revoke

    code2 = app_client.post("/api/admin/invites", json={"hours": 1}).json()
    assert app_client.delete(f"/api/admin/invites/{code2['id']}").status_code == 200
    _fresh(app_client)
    revoked = app_client.post("/api/auth/redeem",
                              json={"code": code2["code"], "username": "otro", "password": "p" * 12})
    assert revoked.status_code == 400


def test_invite_expiry_and_throttle(settings: Settings):
    settings.ensure_dirs()
    acc = Accounts(Database(settings.db_path))
    admin = acc.create_user("owner", ADMIN_PW, "admin")
    _, code = acc.create_invite(admin.id, hours=1 / 3600 / 100)  # expires almost at once
    time.sleep(0.05)
    try:
        acc.redeem_invite(code, "tarde", "p" * 12)
        raise AssertionError("expired invitation accepted")
    except Exception as e:  # noqa: BLE001
        assert "expired" in str(e)


def test_redeem_is_throttled(app_client: TestClient):
    codes = [app_client.post("/api/auth/redeem", json={"code": f"{i:032d}", "username": "x" * 5,
                                                         "password": "p" * 12}).status_code for i in range(12)]
    assert codes[0] == 400 and 429 in codes


def test_admin_users_disable_and_audit(app_client: TestClient):
    login(app_client, "guest", GUEST_PW)
    _fresh(app_client)
    login(app_client, "owner", ADMIN_PW)
    users = {u["username"]: u for u in app_client.get("/api/admin/users").json()}
    assert users["guest"]["last_login"] and users["guest"]["sessions"] == 1 and "pw_hash" not in users["guest"]
    gid, me = users["guest"]["id"], users["owner"]["id"]
    assert app_client.patch(f"/api/admin/users/{me}", json={"disabled": True}).status_code == 400
    assert app_client.patch(f"/api/admin/users/{gid}", json={"disabled": True}).status_code == 200
    _fresh(app_client)
    r = app_client.post("/api/auth/login", json={"username": "guest", "password": GUEST_PW})
    assert r.status_code == 401
    login(app_client, "owner", ADMIN_PW)
    assert app_client.patch(f"/api/admin/users/{gid}", json={"disabled": False}).status_code == 200
    actions = [a["action"] for a in app_client.get("/api/admin/audit?limit=50").json()]
    assert "admin.user" in actions and "login.ok" in actions
    assert app_client.patch("/api/admin/users/9999", json={"logout": True}).status_code == 404


def test_unavailable_switch_blocks_guests(app_client: TestClient):
    from .test_security import SMALL_JOB

    login(app_client, "owner", ADMIN_PW)
    av = app_client.post("/api/admin/availability", json={"unavailable": True}).json()
    assert av["host"]["unavailable_flag"] and not av["guest_allowed"]
    _fresh(app_client)
    login(app_client, "guest", GUEST_PW)
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 423
    assert app_client.post("/api/admin/availability", json={"unavailable": False}).status_code == 403
    _fresh(app_client)
    login(app_client, "owner", ADMIN_PW)
    assert app_client.post("/api/admin/availability", json={"unavailable": False}).json()["guest_allowed"]


def test_guest_run_quota(app_client: TestClient, settings: Settings):
    from .test_security import SMALL_JOB

    settings.guest_max_runs = 1
    login(app_client, "guest", GUEST_PW)
    first = app_client.post("/api/jobs", json=SMALL_JOB)
    assert first.status_code == 201
    from .test_security import _wait_done

    _wait_done(app_client, first.json()["run"])
    r = app_client.post("/api/jobs", json=SMALL_JOB)
    assert r.status_code == 429 and "Delete some" in r.json()["detail"]
    assert app_client.delete(f"/api/runs/{first.json()['run']}").status_code == 200
    assert app_client.post("/api/jobs", json=SMALL_JOB).status_code == 201


def test_guest_time_limit_stops_job(tmp_path):
    db = Database(tmp_path / "db.sqlite3")
    acc = Accounts(db)
    g = acc.create_user("guest", GUEST_PW)
    msgs = []
    jm = JobManager(db, tmp_path / "runs", msgs.append, guest_job_seconds=1.0)
    run_id = jm.start(g.id, False, "toy_mlp", {"steps": 50000, "points": 5000, "hidden": [128, 128]}, "cpu",
                      lambda _d: {})
    deadline = time.time() + 30
    while time.time() < deadline and db.get_run(run_id)["status"] not in ("stopped", "done", "failed"):
        time.sleep(0.2)
    assert db.get_run(run_id)["status"] == "stopped"
    assert any(m.get("type") == "log" and "Guest jobs" in m.get("text", "") for m in msgs)
    jm.shutdown()
