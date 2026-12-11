"""Fan-out of job telemetry to WebSocket clients.

Each connection has a bounded queue (oldest messages dropped when a client lags). Heavy channels are only
produced by a job while at least one authorized client subscribes to them; the hub tells the job the union
of channels its viewers want. The last message of each channel is cached and replayed on subscribe.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .auth import User

CONN_QUEUE_MAX = 256
ALLOWED_CHANNELS = {"dataset", "boundary", "weights", "activations", "points", "clusters", "tree", "overlay",
                    "embedding", "model", "layers", "graph", "inspect", "filters", "probe", "samples", "trials",
                    "hidden", "attention", "forecast", "generate", "episode", "population", "latent", "recon",
                    "manifold"}
STICKY_MAX = 400  # cached frames across all runs (dict keeps insertion order: oldest evicted first)


@dataclass(eq=False)
class Conn:
    user: User
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(CONN_QUEUE_MAX))
    subs: dict[str, set[str]] = field(default_factory=dict)  # run_id -> channels

    def push(self, msg: dict[str, Any]) -> None:
        if self.queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()
        self.queue.put_nowait(msg)


class Hub:
    def __init__(self, send_subscription: Callable[[str, list[str]], None]):
        self.conns: set[Conn] = set()
        self._send_sub = send_subscription
        self._sticky: dict[tuple[str, str], dict] = {}
        self._owner: dict[str, int] = {}
        self.loop: asyncio.AbstractEventLoop | None = None

    # ------------------------------------------------------------------ connections
    def add(self, conn: Conn) -> None:
        self.conns.add(conn)

    def remove(self, conn: Conn) -> None:
        self.conns.discard(conn)
        for run_id in list(conn.subs):
            self._resync(run_id)

    def can_see(self, user: User, owner_id: int | None) -> bool:
        return user.is_admin or (owner_id is not None and owner_id == user.id)

    def subscribe(self, conn: Conn, run_id: str, owner_id: int, channels: list[str]) -> None:
        self._owner[run_id] = owner_id
        chans = {c for c in channels if c in ALLOWED_CHANNELS}
        conn.subs[run_id] = chans
        for ch in chans:
            cached = self._sticky.get((run_id, ch))
            if cached:
                conn.push(cached)
        self._resync(run_id)

    def unsubscribe(self, conn: Conn, run_id: str) -> None:
        conn.subs.pop(run_id, None)
        self._resync(run_id)

    def _resync(self, run_id: str) -> None:
        union: set[str] = set()
        for c in self.conns:
            union |= c.subs.get(run_id, set())
        self._send_sub(run_id, sorted(union))

    # ------------------------------------------------------------------ publishing
    def publish_threadsafe(self, msg: dict) -> None:
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self.publish, msg)

    def publish(self, msg: dict) -> None:
        run_id = msg.get("run")
        owner_id = msg.pop("owner_id", None)
        if run_id and owner_id is not None:
            self._owner[run_id] = owner_id
        owner_id = self._owner.get(run_id)

        if msg.get("type") == "channel":
            # Last frame per channel is kept (also after the run ends, so it can still be inspected).
            self._sticky.pop((run_id, msg["channel"]), None)
            self._sticky[(run_id, msg["channel"])] = msg
            while len(self._sticky) > STICKY_MAX:
                self._sticky.pop(next(iter(self._sticky)))

        for c in self.conns:
            if not self.can_see(c.user, owner_id):
                continue
            t = msg.get("type")
            if t in ("status", "notice"):
                c.push(msg)  # run list updates and notices go to every authorized viewer
            elif run_id in c.subs and (t != "channel" or msg.get("channel") in c.subs[run_id]):
                c.push(msg)

    def broadcast(self, msg: dict, predicate: Callable[[User], bool] = lambda _u: True) -> None:
        for c in self.conns:
            if predicate(c.user):
                c.push(msg)
