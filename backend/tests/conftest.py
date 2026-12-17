import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mllab.auth import Accounts
from mllab.config import Settings
from mllab.db import Database
from mllab.server import create_app

ADMIN_PW = "admin-password-123"
GUEST_PW = "guest-password-123"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    sup = tmp_path / "supervisor"
    sup.mkdir()
    # min_free_disk_gb=0: the tests must not depend on the machine's free disk (CI runners have less than the
    # default 20 GB); test_guest_disk_limits raises it to check the limit itself
    return Settings(data_dir=tmp_path / "data", cookie_secure=False, supervisor_status=sup / "status.json",
                    static_dir=tmp_path / "no-frontend", min_free_disk_gb=0)


@pytest.fixture
def app_client(settings: Settings):
    settings.ensure_dirs()
    acc = Accounts(Database(settings.db_path))
    acc.create_user("owner", ADMIN_PW, "admin")
    acc.create_user("guest", GUEST_PW, "user")
    acc.create_user("guest2", GUEST_PW, "user")
    with TestClient(create_app(settings), base_url="http://testserver") as c:
        yield c


def login(client: TestClient, username: str, password: str) -> str:
    r = client.post("/api/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    client.headers["x-csrf-token"] = r.json()["csrf"]
    return r.json()["csrf"]


def set_host_status(settings: Settings, **fields) -> None:
    # Mimic Windows PowerShell 5.1 (UTF-8 with BOM).
    settings.supervisor_status.write_text(json.dumps(fields), encoding="utf-8-sig")
