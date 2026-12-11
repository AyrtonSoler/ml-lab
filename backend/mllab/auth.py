"""Accounts, sessions, CSRF and login throttling.

- Passwords: argon2id.
- Sessions: random token in an HttpOnly/SameSite=Strict cookie; only its SHA-256 is stored.
- CSRF: per-session token that the client must echo in X-CSRF-Token on every state-changing request.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from dataclasses import dataclass

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from .db import Database

SESSION_COOKIE = "mllab_session"
CSRF_HEADER = "x-csrf-token"
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
MIN_PASSWORD = 10

_ph = PasswordHasher()
# Used to equalize timing when the username does not exist.
_DUMMY_HASH = _ph.hash(secrets.token_urlsafe(16))


@dataclass(frozen=True)
class User:
    id: int
    username: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


@dataclass(frozen=True)
class Session:
    user: User
    csrf: str
    token_hash: str


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class AuthError(Exception):
    pass


class Accounts:
    def __init__(self, db: Database, session_ttl_hours: int = 12):
        self.db = db
        self.ttl = session_ttl_hours * 3600

    # ------------------------------------------------------------------ users
    def create_user(self, username: str, password: str, role: str = "user") -> User:
        if not USERNAME_RE.match(username):
            raise AuthError("username must be 3-32 chars: letters, digits, _ . -")
        if len(password) < MIN_PASSWORD:
            raise AuthError(f"password must have at least {MIN_PASSWORD} characters")
        if role not in ("admin", "user"):
            raise AuthError("invalid role")
        with self.db.connect() as c:
            if c.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                raise AuthError("username already exists")
            cur = c.execute(
                "INSERT INTO users (username, pw_hash, role, created_at) VALUES (?, ?, ?, ?)",
                (username, _ph.hash(password), role, time.time()),
            )
            return User(cur.lastrowid, username, role)

    def set_password(self, username: str, password: str) -> None:
        if len(password) < MIN_PASSWORD:
            raise AuthError(f"password must have at least {MIN_PASSWORD} characters")
        with self.db.connect() as c:
            cur = c.execute("UPDATE users SET pw_hash = ? WHERE username = ?", (_ph.hash(password), username))
            if cur.rowcount == 0:
                raise AuthError("no such user")
            # Changing the password logs out every session of that user.
            c.execute(
                "DELETE FROM sessions WHERE user_id = (SELECT id FROM users WHERE username = ?)", (username,)
            )

    def has_admin(self) -> bool:
        with self.db.connect() as c:
            return c.execute("SELECT 1 FROM users WHERE role = 'admin' AND disabled = 0").fetchone() is not None

    def verify(self, username: str, password: str) -> User | None:
        with self.db.connect() as c:
            row = c.execute(
                "SELECT id, username, pw_hash, role, disabled FROM users WHERE username = ?", (username,)
            ).fetchone()
        if row is None:
            try:
                _ph.verify(_DUMMY_HASH, password)
            except VerificationError:
                pass
            return None
        try:
            _ph.verify(row["pw_hash"], password)
        except (VerificationError, InvalidHashError):
            return None
        if row["disabled"]:
            return None
        if _ph.check_needs_rehash(row["pw_hash"]):
            with self.db.connect() as c:
                c.execute("UPDATE users SET pw_hash = ? WHERE id = ?", (_ph.hash(password), row["id"]))
        return User(row["id"], row["username"], row["role"])

    # ------------------------------------------------------------------ sessions
    def create_session(self, user: User) -> tuple[str, str]:
        token = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(32)
        now = time.time()
        with self.db.connect() as c:
            c.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
            c.execute(
                "INSERT INTO sessions (token_hash, user_id, csrf, created_at, expires_at) VALUES (?, ?, ?, ?, ?)",
                (_hash_token(token), user.id, csrf, now, now + self.ttl),
            )
        return token, csrf

    def get_session(self, token: str | None) -> Session | None:
        if not token:
            return None
        th = _hash_token(token)
        with self.db.connect() as c:
            row = c.execute(
                "SELECT s.csrf, s.expires_at, u.id, u.username, u.role, u.disabled "
                "FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token_hash = ?",
                (th,),
            ).fetchone()
        if row is None or row["expires_at"] < time.time() or row["disabled"]:
            return None
        return Session(User(row["id"], row["username"], row["role"]), row["csrf"], th)

    def delete_session(self, token_hash: str) -> None:
        with self.db.connect() as c:
            c.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))


def csrf_ok(session: Session, header_value: str | None) -> bool:
    return bool(header_value) and hmac.compare_digest(session.csrf, header_value)


class LoginThrottle:
    """Locks a (client, username) pair, and the username globally, after too many failures."""

    def __init__(self, max_failures: int, lockout_minutes: int):
        self.max = max_failures
        self.window = lockout_minutes * 60
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _keys(self, client: str, username: str) -> list[str]:
        u = username.lower()
        return [f"c:{client}|u:{u}", f"u:{u}"]

    def _recent(self, key: str, now: float) -> list[float]:
        ts = [t for t in self._fails.get(key, []) if now - t < self.window]
        self._fails[key] = ts
        return ts

    def blocked(self, client: str, username: str) -> bool:
        now = time.time()
        with self._lock:
            k_pair, k_user = self._keys(client, username)
            # The per-user limit is looser so one attacker cannot lock the owner out from everywhere.
            return len(self._recent(k_pair, now)) >= self.max or len(self._recent(k_user, now)) >= self.max * 4

    def fail(self, client: str, username: str) -> None:
        now = time.time()
        with self._lock:
            for k in self._keys(client, username):
                self._recent(k, now).append(now)

    def success(self, client: str, username: str) -> None:
        with self._lock:
            self._fails.pop(self._keys(client, username)[0], None)
