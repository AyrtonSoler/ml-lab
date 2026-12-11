"""Server-side job management: one OS process per run (spawn), bounded queues both ways.

Process isolation keeps the API responsive, lets a crashed/killed job free its VRAM completely, and keeps the
API process itself free of any CUDA context.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .db import Database

TERMINAL = {"done", "stopped", "failed", "interrupted"}
OUT_QUEUE_MAX = 512
CMD_QUEUE_MAX = 64

_ctx = mp.get_context("spawn")


def job_entry(run_id: str, kind: str, config: dict, device: str, run_dir: str, inputs: dict, out_q, cmd_q) -> None:
    """Runs inside the child process."""
    from . import jobs
    from .telemetry import StopJob, Telemetry

    tel = Telemetry(run_id, out_q, cmd_q, Path(run_dir) / "metrics.jsonl")
    try:
        cfg = jobs.validate(kind, config)
        tel.status("starting", device=device)
        summary = jobs.load(kind).run(cfg, device, tel, Path(run_dir), inputs)
        tel.status("done", summary=summary)
    except StopJob:
        tel.status("stopped")
    except Exception as e:  # noqa: BLE001 - report any failure to the UI
        tel.log(traceback.format_exc(limit=6))
        tel.status("failed", error=f"{type(e).__name__}: {e}")
    finally:
        tel.flush()
        # Give the feeder thread a moment to push the last messages before the process exits.
        out_q.close()
        out_q.join_thread()


@dataclass
class JobHandle:
    run_id: str
    owner_id: int
    owner_is_admin: bool
    kind: str
    device: str
    process: Any
    out_q: Any
    cmd_q: Any
    status: str = "queued"
    started: float = field(default_factory=time.time)
    run_seconds: float = 0.0  # time spent "running" (not queued, paused or waiting for the GPU)
    last_tick: float = field(default_factory=time.time)
    over_limit: bool = False


class JobManager:
    def __init__(self, db: Database, runs_dir: Path, publish: Callable[[dict], None],
                 guest_job_seconds: float = 0):
        self.guest_job_seconds = guest_job_seconds
        self.db = db
        self.runs_dir = runs_dir
        self.publish = publish  # thread-safe callback into the async hub
        self.jobs: dict[str, JobHandle] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ queries
    def active(self, owner_id: int | None = None) -> list[JobHandle]:
        with self._lock:
            return [j for j in self.jobs.values()
                    if j.status not in TERMINAL and (owner_id is None or j.owner_id == owner_id)]

    def admin_busy(self) -> bool:
        return any(j.owner_is_admin for j in self.active())

    def get(self, run_id: str) -> JobHandle | None:
        with self._lock:
            return self.jobs.get(run_id)

    # ------------------------------------------------------------------ lifecycle
    def start(self, owner_id: int, owner_is_admin: bool, kind: str, config: dict, device: str,
              build_inputs: Callable[[Path], dict] | None = None) -> str:
        """build_inputs(run_dir) prepares server-resolved inputs (e.g. a dataset export) for the job."""
        run_id = uuid.uuid4().hex[:12]
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        inputs = build_inputs(run_dir) if build_inputs else {}
        self.db.create_run(run_id, owner_id, kind, config, device)
        out_q = _ctx.Queue(OUT_QUEUE_MAX)
        cmd_q = _ctx.Queue(CMD_QUEUE_MAX)
        proc = _ctx.Process(target=job_entry, name=f"mllab-{run_id}", daemon=True,
                            args=(run_id, kind, config, device, str(run_dir), inputs, out_q, cmd_q))
        handle = JobHandle(run_id, owner_id, owner_is_admin, kind, device, proc, out_q, cmd_q)
        try:
            proc.start()
        except Exception:
            self.db.update_run(run_id, "failed", summary={"error": "could not start the job process"}, ended=True)
            raise
        with self._lock:
            self.jobs[run_id] = handle
        threading.Thread(target=self._pump, args=(handle,), name=f"pump-{run_id}", daemon=True).start()
        return run_id

    def command(self, run_id: str, cmd: dict[str, Any]) -> bool:
        h = self.get(run_id)
        if not h or h.status in TERMINAL:
            return False
        try:
            h.cmd_q.put_nowait(cmd)
            return True
        except queue.Full:
            return False

    def kill(self, run_id: str) -> None:
        h = self.get(run_id)
        if h and h.process.is_alive():
            h.process.terminate()

    def shutdown(self, timeout: float = 5.0) -> None:
        for h in self.active():
            self.command(h.run_id, {"cmd": "stop"})
        deadline = time.time() + timeout
        for h in list(self.jobs.values()):
            h.process.join(max(0.0, deadline - time.time()))
            if h.process.is_alive():
                h.process.terminate()

    # ------------------------------------------------------------------ pump (one thread per job)
    def _handle_msg(self, h: JobHandle, msg: dict) -> None:
        if msg.get("type") == "status":
            st = msg["status"]
            if st == "starting":
                st = "running"
            h.status = st
            self.db.update_run(h.run_id, st,
                               summary=msg.get("summary") or ({"error": msg["error"]} if "error" in msg else None),
                               ended=st in TERMINAL)
        msg["owner_id"] = h.owner_id
        self.publish(msg)

    def _limit(self, h: JobHandle) -> None:
        now = time.time()
        if h.status == "running":
            h.run_seconds += now - h.last_tick
        h.last_tick = now
        if (not h.owner_is_admin and self.guest_job_seconds and not h.over_limit
                and h.run_seconds > self.guest_job_seconds):
            h.over_limit = True
            self.publish({"type": "log", "run": h.run_id, "owner_id": h.owner_id,
                          "text": f"Guest jobs can run for {self.guest_job_seconds / 60:.0f} minutes. "
                                  "Stopping here and keeping what was trained."})
            self.db.audit(h.owner_id, "job.time_limit", {"run": h.run_id})
            self.command(h.run_id, {"cmd": "stop"})

    def _pump(self, h: JobHandle) -> None:
        while True:
            self._limit(h)
            try:
                self._handle_msg(h, h.out_q.get(timeout=0.5))
                continue
            except queue.Empty:
                pass
            if not h.process.is_alive():
                # Drain anything left, then finalize.
                while True:
                    try:
                        self._handle_msg(h, h.out_q.get_nowait())
                    except queue.Empty:
                        break
                if h.status not in TERMINAL:
                    code = h.process.exitcode
                    self._handle_msg(h, {"type": "status", "run": h.run_id, "status": "failed",
                                         "error": f"process exited with code {code}"})
                h.process.join()
                return
