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

    def set_disabled(self, user_id: int, disabled: bool) -> None:
        with self.db.connect() as c:
            if c.execute("UPDATE users SET disabled = ? WHERE id = ?", (int(disabled), user_id)).rowcount == 0:
                raise AuthError("no such user")
            if disabled:
                c.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

    def logout_everywhere(self, user_id: int) -> None:
        with self.db.connect() as c:
            if c.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone() is None:
                raise AuthError("no such user")
            c.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

    def list_users(self) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute(
                "SELECT u.id, u.username, u.role, u.disabled, u.created_at, "
                "(SELECT COUNT(*) FROM runs r WHERE r.owner_id = u.id) AS runs, "
                "(SELECT MAX(ts) FROM audit a WHERE a.user_id = u.id AND a.action = 'login.ok') AS last_login, "
                "(SELECT COUNT(*) FROM sessions s WHERE s.user_id = u.id AND s.expires_at > ?) AS sessions "
                "FROM users u ORDER BY u.created_at", (time.time(),)).fetchall()
        return [dict(r) | {"disabled": bool(r["disabled"])} for r in rows]

    # ------------------------------------------------------------------ invitations
    def create_invite(self, created_by: int, hours: float, note: str = "") -> tuple[int, str]:
        """A single-use code to create a guest account. Only its hash is stored: the code is shown once."""
        code = secrets.token_urlsafe(24)
        now = time.time()
        with self.db.connect() as c:
            cur = c.execute("INSERT INTO invites (token_hash, created_by, note, created_at, expires_at) "
                            "VALUES (?, ?, ?, ?, ?)", (_hash_token(code), created_by, note, now, now + hours * 3600))
        return cur.lastrowid, code

    def list_invites(self) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute("SELECT i.id, i.note, i.created_at, i.expires_at, i.used_at, i.revoked, "
                             "u.username AS used_by FROM invites i LEFT JOIN users u ON u.id = i.used_by "
                             "ORDER BY i.created_at DESC LIMIT 200").fetchall()
        now = time.time()
        out = []
        for r in rows:
            d = dict(r)
            d["state"] = ("used" if r["used_at"] else "revoked" if r["revoked"]
                          else "expired" if r["expires_at"] < now else "open")
            del d["revoked"]
            out.append(d)
        return out

    def revoke_invite(self, invite_id: int) -> None:
        with self.db.connect() as c:
            if c.execute("UPDATE invites SET revoked = 1 WHERE id = ? AND used_at IS NULL",
                         (invite_id,)).rowcount == 0:
                raise AuthError("invitation not found or already used")

    def redeem_invite(self, code: str, username: str, password: str) -> User:
        """Atomically consume an open invitation and create the guest account it allows."""
        if not USERNAME_RE.match(username):
            raise AuthError("username must be 3-32 chars: letters, digits, _ . -")
        if len(password) < MIN_PASSWORD:
            raise AuthError(f"password must have at least {MIN_PASSWORD} characters")
        pw_hash = _ph.hash(password)
        now = time.time()
        with self.db.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            inv = c.execute("SELECT id FROM invites WHERE token_hash = ? AND used_at IS NULL AND revoked = 0 "
                            "AND expires_at > ?", (_hash_token(code), now)).fetchone()
            if inv is None:
                raise AuthError("invalid or expired invitation")
            if c.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                raise AuthError("username already exists")
            uid = c.execute("INSERT INTO users (username, pw_hash, role, created_at) VALUES (?, ?, 'user', ?)",
                            (username, pw_hash, now)).lastrowid
            c.execute("UPDATE invites SET used_by = ?, used_at = ? WHERE id = ?", (uid, now, inv["id"]))
        return User(uid, username, "user")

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

    MAX_KEYS = 10_000

    def _keys(self, client: str, username: str) -> list[str]:
        u = username.lower()
        return [f"c:{client}|u:{u}", f"u:{u}", f"c:{client}"]

    def _recent(self, key: str, now: float) -> list[float]:
        ts = [t for t in self._fails.get(key, []) if now - t < self.window]
        if ts:
            self._fails[key] = ts
        else:
            self._fails.pop(key, None)
        return ts

    def blocked(self, client: str, username: str) -> bool:
        now = time.time()
        with self._lock:
            k_pair, k_user, k_client = self._keys(client, username)
            # The per-user and per-client limits are looser: one attacker cannot lock the owner out from
            # everywhere, and one client cannot try name after name (each try costs an argon2 hash).
            return (len(self._recent(k_pair, now)) >= self.max or len(self._recent(k_user, now)) >= self.max * 4
                    or len(self._recent(k_client, now)) >= self.max * 4)

    def fail(self, client: str, username: str) -> None:
        now = time.time()
        with self._lock:
            if len(self._fails) > self.MAX_KEYS:
                for k in list(self._fails):
                    self._recent(k, now)
            for k in self._keys(client, username):
                self._fails[k] = [*self._recent(k, now), now]

    def success(self, client: str, username: str) -> None:
        with self._lock:
            self._fails.pop(self._keys(client, username)[0], None)
