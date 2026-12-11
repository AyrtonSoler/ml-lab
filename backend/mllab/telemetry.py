"""Job-side telemetry: cheap, rate-limited and never blocking the training loop.

- Scalar metrics are buffered and flushed in batches (~10 Hz).
- Heavy channels (weights, activations, boundaries...) are produced only when a client is subscribed and
  at most `hz` times per second; callers check `due()` before computing anything.
- The outgoing queue is bounded: when the UI or the server lags, messages are dropped, training never waits.
"""

from __future__ import annotations

import queue
import time
from typing import Any

FLUSH_SECONDS = 0.1


class StopJob(Exception):
    """Raised inside the job when the user asks to stop."""


class Telemetry:
    def __init__(self, run_id: str, out_q, cmd_q):
        self.run_id = run_id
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
        self._buf.append({"step": step, **{k: float(v) for k, v in values.items()}})
        if time.monotonic() - self._last_flush >= FLUSH_SECONDS:
            self.flush()

    def flush(self) -> None:
        if self._buf:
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
