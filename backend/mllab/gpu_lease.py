"""GPU lease: asks the host supervisor (local-llm-node) to stop Ollama while a lab job needs the GPU.

The lease is a file (`lab-gpu.on`) in the supervisor's state folder. The server rewrites it every few seconds
while a leased job runs (heartbeat); the supervisor honors it only while it is fresh, so a crashed or killed
lab never leaves Ollama stopped. Only admin jobs may lease the GPU.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

LEASE_FILE = "lab-gpu.on"
HEARTBEAT_SECONDS = 10  # the supervisor treats the lease as stale after 60 s


class GpuLease:
    def __init__(self, folder: Path | None):
        self.folder = folder
        self.runs: set[str] = set()
        self._last_write = 0.0
        self._written = False  # only remove a lease this server wrote (another instance may hold its own)

    @property
    def enabled(self) -> bool:
        return bool(self.folder and self.folder.is_dir())

    @property
    def path(self) -> Path | None:
        return self.folder / LEASE_FILE if self.folder else None

    def acquire(self, run_id: str) -> bool:
        if not self.enabled:
            return False
        self.runs.add(run_id)
        self._write()
        return True

    def heartbeat(self, active_run_ids: set[str]) -> None:
        """Called periodically: drops finished runs, refreshes or removes the file."""
        self.runs &= active_run_ids
        if not self.enabled:
            return
        if self.runs:
            if time.time() - self._last_write >= HEARTBEAT_SECONDS:
                self._write()
        elif self._written and self.path:
            self.path.unlink(missing_ok=True)
            self._written = False

    def release_all(self) -> None:
        self.runs.clear()
        if self._written and self.path:
            self.path.unlink(missing_ok=True)
            self._written = False

    def _write(self) -> None:
        assert self.path is not None  # noqa: S101
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"runs": sorted(self.runs), "pid": os.getpid(), "heartbeat": time.time()}),
                       encoding="utf-8")
        os.replace(tmp, self.path)
        self._last_write = time.time()
        self._written = True
