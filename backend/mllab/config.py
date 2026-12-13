"""Runtime configuration. Everything machine- or person-specific comes from the environment (MLLAB_*) or .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_data_dir() -> Path:
    return Path.home() / ".mllab"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MLLAB_", env_file=".env", extra="ignore")

    # Network: loopback only by default. Remote access goes through a reverse proxy (e.g. Tailscale Serve).
    host: str = "127.0.0.1"
    port: int = 8700

    data_dir: Path = Field(default_factory=_default_data_dir)

    # Sessions
    session_ttl_hours: int = 12
    cookie_secure: bool = True  # set false only for plain-http development on localhost
    # Extra origins allowed to open the WebSocket / send state-changing requests (same-origin is always allowed).
    allowed_origins: list[str] = []

    # Trust X-Forwarded-For from a reverse proxy on loopback (Tailscale Serve, Caddy...) for per-client throttling.
    trust_proxy_headers: bool = False

    # Built frontend served at / (defaults to ../frontend/dist next to the backend when present).
    static_dir: Path | None = None

    # Login throttling
    login_max_failures: int = 5
    login_lockout_minutes: int = 15

    # Optional integration with a host supervisor (game mode / owner presence). Path to its status.json.
    supervisor_status: Path | None = None
    # Directory where GPU lease / flags are written for the supervisor (defaults to status.json's folder).
    supervisor_dir: Path | None = None

    # Datasets
    max_upload_mb_user: int = 100
    max_upload_mb_admin: int = 2048
    storage_mb_user: int = 1024  # total dataset storage per guest
    image_max_side: int = 64  # uploaded images are downscaled to fit this box
    zip_max_files: int = 60_000
    zip_max_uncompressed_mb: int = 2048
    max_columns: int = 2000

    # Jobs
    max_jobs_per_user: int = 1
    max_jobs_admin: int = 4
    guest_job_minutes: float = 60  # a guest's job is stopped (and kept) after this much running time; 0 = no limit
    guest_max_runs: int = 300  # stored runs per guest; they must delete old ones to start more
    guest_runs_mb: int = 10_240  # disk used by one guest's saved runs (checkpoints, logs)
    min_free_disk_gb: int = 20  # guests cannot upload or train when the data disk has less free space than this
    invite_max_hours: int = 24 * 14

    # Largest request body for everything except dataset uploads, which stream with their own limit.
    max_body_mb: int = 16

    @property
    def db_path(self) -> Path:
        return self.data_dir / "mllab.sqlite3"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.runs_dir, self.datasets_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
