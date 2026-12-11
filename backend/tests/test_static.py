from fastapi.testclient import TestClient

from mllab.config import Settings
from mllab.server import create_app


def test_page_is_revalidated_and_hashed_assets_are_cached(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>x</title>")
    (dist / "assets" / "index-abc123.js").write_text("console.log(1)")
    (dist / "favicon.svg").write_text("<svg/>")
    s = Settings(data_dir=tmp_path / "data", cookie_secure=False, static_dir=dist)
    s.ensure_dirs()
    with TestClient(create_app(s)) as c:
        # A deploy must reach every browser on its next load, deep links included.
        for path in ("/", "/experiment/classic"):
            r = c.get(path)
            assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
        assert "immutable" in c.get("/assets/index-abc123.js").headers["cache-control"]
        assert c.get("/favicon.svg").headers["cache-control"] == "no-cache"
