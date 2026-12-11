"""Job-side telemetry: cheap, rate-limited and never blocking the training loop.

- Scalar metrics are buffered and flushed in batches (~10 Hz).
- Heavy channels (weights, activations, boundaries...) are produced only when a client is subscribed and
  at most `hz` times per second; callers check `due()` before computing anything.
- The outgoing queue is bounded: when the UI or the server lags, messages are dropped, training never waits.
"""

from __future__ import annotations

import json
import math
import queue
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

FLUSH_SECONDS = 0.1


class StopJob(Exception):
    """Raised inside the job when the user asks to stop."""


class Telemetry:
    def __init__(self, run_id: str, out_q, cmd_q, metrics_path: Path | None = None):
        self.run_id = run_id
        # Every metric point is also appended here (JSON lines), so runs can be reopened and compared later.
        self._metrics_file = metrics_path.open("a", encoding="utf-8") if metrics_path else None
        self.on_pause: Callable[[], None] | None = None  # e.g. save a checkpoint before blocking
        self._out = out_q
        self._cmd = cmd_q
        self._buf: list[dict[str, Any]] = []
        self._last_flush = time.monotonic()
        self._last_sent: dict[str, float] = {}
        self.subscribed: set[str] = set()
        self.params: dict[str, Any] = {}  # live-tunable params pushed by the UI
        self.paused = False
        self.stop_requested = False
        self.dropped = 0

    # ------------------------------------------------------------------ outgoing
    def _put(self, msg: dict[str, Any]) -> None:
        msg["run"] = self.run_id
        try:
            self._out.put_nowait(msg)
        except queue.Full:
            self.dropped += 1

    def status(self, status: str, **extra: Any) -> None:
        self.flush()
        self._put({"type": "status", "status": status, **extra})

    def log(self, text: str) -> None:
        self._put({"type": "log", "text": text})

    def metric(self, step: int, **values: float) -> None:
        # NaN/inf (a diverging network) are dropped: they are not valid JSON and would break the browser's parser.
        clean = {k: round(float(v), 7) for k, v in values.items() if v is not None and math.isfinite(float(v))}
        self._buf.append({"step": step, **clean})
        if time.monotonic() - self._last_flush >= FLUSH_SECONDS:
            self.flush()

    def flush(self) -> None:
        if self._buf:
            if self._metrics_file:
                self._metrics_file.write("".join(json.dumps(p) + "\n" for p in self._buf))
                self._metrics_file.flush()
            self._put({"type": "metrics", "points": self._buf})
            self._buf = []
        self._last_flush = time.monotonic()

    def due(self, channel: str, hz: float) -> bool:
        if channel not in self.subscribed:
            return False
        now = time.monotonic()
        if now - self._last_sent.get(channel, 0.0) < 1.0 / hz:
            return False
        self._last_sent[channel] = now
        return True

    def send(self, channel: str, payload: dict[str, Any]) -> None:
        self._put({"type": "channel", "channel": channel, "data": payload})

    # ------------------------------------------------------------------ incoming
    def _apply(self, cmd: dict[str, Any]) -> None:
        kind = cmd.get("cmd")
        if kind == "pause":
            self.paused = True
        elif kind == "resume":
            self.paused = False
        elif kind == "stop":
            self.stop_requested = True
        elif kind == "subscribe":
            self.subscribed = set(cmd.get("channels", []))
        elif kind == "set":
            self.params.update(cmd.get("params", {}))

    def poll(self) -> None:
        """Call once per training step. Applies pending commands; blocks while paused; raises StopJob."""
        while True:
            try:
                self._apply(self._cmd.get_nowait())
            except queue.Empty:
                break
        if self.paused and not self.stop_requested:
            if self.on_pause:
                self.on_pause()
            self.status("paused")
            while self.paused and not self.stop_requested:
                try:
                    self._apply(self._cmd.get(timeout=0.25))
                except queue.Empty:
                    pass
            if not self.stop_requested:
                self.status("running")
        if self.stop_requested:
            raise StopJob
