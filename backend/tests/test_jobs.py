import multiprocessing as mp
import time

from fastapi.testclient import TestClient

from mllab.telemetry import Telemetry

from .conftest import ADMIN_PW, GUEST_PW, login, set_host_status
from .test_security import _wait_done


def test_telemetry_rate_limits_and_requires_subscription():
    ctx = mp.get_context("spawn")
    out, cmd = ctx.Queue(2), ctx.Queue()
    tel = Telemetry("r1", out, cmd)
    assert not tel.due("weights", hz=100)  # nobody subscribed: nothing is computed
    tel.subscribed = {"weights"}
    assert tel.due("weights", hz=1)
    assert not tel.due("weights", hz=1)  # too soon
    for _ in range(10):  # bounded queue: extra messages are dropped, never block
        tel.send("weights", {})
    assert tel.dropped >= 8


def test_end_to_end_stream_and_live_control(app_client: TestClient):
    login(app_client, "owner", ADMIN_PW)
    job = {"kind": "toy_mlp", "device": "cpu", "config": {"points": 300, "steps": 50000, "hidden": [8, 8]}}
    run_id = app_client.post("/api/jobs", json=job).json()["run"]

    with app_client.websocket_connect("/api/ws", headers={"origin": "http://testserver"}) as ws:
        ws.send_json({"op": "subscribe", "run": run_id, "channels": ["dataset", "boundary", "weights"]})
        seen: dict[str, int] = {}
        deadline = time.time() + 60
        while time.time() < deadline and not {"metrics", "boundary", "weights", "dataset"} <= set(seen):
            m = ws.receive_json()
            key = m.get("channel") or m["type"]
            seen[key] = seen.get(key, 0) + 1
        assert {"metrics", "boundary", "weights", "dataset"} <= set(seen), seen

        assert app_client.post(f"/api/runs/{run_id}/control", json={"cmd": "set", "params": {"lr": 0.002}}).is_success
        lr = None
        while time.time() < deadline and lr != 0.002:
            m = ws.receive_json()
            if m["type"] == "metrics":
                lr = round(m["points"][-1]["lr"], 6)
        assert lr == 0.002

        assert app_client.post(f"/api/runs/{run_id}/control", json={"cmd": "stop"}).is_success
        while time.time() < deadline:
            m = ws.receive_json()
            if m["type"] == "status" and m["status"] == "stopped":
                break
        else:
            raise AssertionError("no stopped status")


def test_guest_job_paused_when_owner_arrives_and_resumed_after(app_client: TestClient, settings):
    login(app_client, "guest", GUEST_PW)
    job = {"kind": "toy_mlp", "device": "cpu", "config": {"points": 90, "steps": 50000, "hidden": [4]}}
    run_id = app_client.post("/api/jobs", json=job).json()["run"]

    def status_eventually(want: str, timeout: float = 15) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if app_client.get(f"/api/runs/{run_id}").json()["status"] == want:
                return True
            time.sleep(0.2)
        return False

    assert status_eventually("running")
    set_host_status(settings, state="running", owner_active=True, owner_reason="presence")
    assert status_eventually("paused")
    # The guest cannot override it.
    assert app_client.post(f"/api/runs/{run_id}/control", json={"cmd": "resume"}).status_code == 423
    set_host_status(settings, state="running", owner_active=False)
    assert status_eventually("running")
    app_client.post(f"/api/runs/{run_id}/control", json={"cmd": "stop"})
    assert status_eventually("stopped")


def test_finished_2d_run_can_be_reopened(app_client: TestClient):
    login(app_client, "owner", ADMIN_PW)
    job = {"kind": "toy_mlp", "device": "cpu", "config": {"points": 90, "steps": 40, "hidden": [4]}}
    run_id = app_client.post("/api/jobs", json=job).json()["run"]
    assert _wait_done(app_client, run_id)["status"] == "done"
    vis = app_client.get(f"/api/runs/{run_id}/report").json()["visuals"]
    assert {"dataset", "boundary", "weights", "activations"} <= set(vis)
    assert vis["boundary"]["step"] == 40 and len(vis["boundary"]["cls"]) == vis["boundary"]["size"] ** 2
