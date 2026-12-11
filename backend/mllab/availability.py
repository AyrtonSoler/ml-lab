"""Who may use the GPU right now.

Reads the optional host supervisor's status.json (see local-llm-node). Expected fields:
  state:        running | paused-game | paused-manual | paused-lab | cooldown
  owner_active: bool   (owner physically using the PC or "unavailable" switch on)
  owner_reason: str    (presence | unavailable | game | ...)
Missing file or fields mean "no information": nothing is blocked because of them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

GAME_STATES = {"paused-game", "paused-manual"}
UNAVAILABLE_FLAG = "lab-unavailable.on"

GUEST_BLOCKED_MSG = "El laboratorio no está disponible en este momento"


@dataclass(frozen=True)
class HostState:
    state: str | None = None
    owner_active: bool = False
    owner_reason: str | None = None
    unavailable_flag: bool = False

    @property
    def gpu_paused(self) -> bool:
        """A game (or manual game mode) needs the GPU: every GPU job must yield, owner's included."""
        return self.state in GAME_STATES


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    reason: str | None = None
    message: str | None = None


class Availability:
    def __init__(self, status_path: Path | None, flag_dir: Path | None = None, fallback_dir: Path | None = None):
        self.status_path = status_path
        # Without a supervisor the switch still works: its flag then lives in the lab's own data folder.
        self.flag_dir = flag_dir or (status_path.parent if status_path else None) or fallback_dir

    def set_unavailable(self, on: bool) -> None:
        if self.flag_dir is None:
            raise RuntimeError("no folder for the availability flag")
        flag = self.flag_dir / UNAVAILABLE_FLAG
        if on:
            flag.write_text("set from the ML Lab admin panel\n", encoding="utf-8")
        else:
            flag.unlink(missing_ok=True)

    def host(self) -> HostState:
        data: dict = {}
        if self.status_path and self.status_path.is_file():
            try:
                # Windows PowerShell 5.1 writes UTF-8 with BOM.
                data = json.loads(self.status_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                data = {}
        flag = bool(self.flag_dir and (self.flag_dir / UNAVAILABLE_FLAG).exists())
        return HostState(
            state=data.get("state"),
            owner_active=bool(data.get("owner_active")),
            owner_reason=data.get("owner_reason"),
            unavailable_flag=flag,
        )

    def for_guest(self, admin_busy: bool) -> Verdict:
        """Guests may only launch/continue jobs when the owner is not using the PC in any way."""
        h = self.host()
        reason = None
        if h.unavailable_flag:
            reason = "unavailable"
        elif h.gpu_paused:
            reason = "game"
        elif h.owner_active:
            reason = h.owner_reason or "presence"
        elif admin_busy:
            reason = "owner-lab"
        if reason:
            return Verdict(False, reason, GUEST_BLOCKED_MSG)
        return Verdict(True)

    def for_gpu_job(self) -> Verdict:
        """Applies to everyone (owner included): games take the GPU."""
        h = self.host()
        if h.gpu_paused:
            return Verdict(False, "game", "GPU en pausa: hay un juego abierto (modo juego)")
        return Verdict(True)
