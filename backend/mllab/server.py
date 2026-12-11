"""HTTP + WebSocket API. Every route except /api/health requires a session."""


import asyncio
import contextlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from . import devices, jobs
from .auth import CSRF_HEADER, SESSION_COOKIE, Accounts, LoginThrottle, Session, User, csrf_ok
from .availability import Availability
from .config import Settings, get_settings
from .db import Database
from .hub import Conn, Hub
from .runner import JobManager

WATCH_SECONDS = 2.0
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; connect-src 'self' ws: wss:; worker-src 'self' blob:; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
}


# ---------------------------------------------------------------------- models
class LoginIn(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class JobIn(BaseModel):
    kind: str = Field(max_length=64)
    config: dict[str, Any] = {}
    device: str | None = Field(None, max_length=16)


class ControlIn(BaseModel):
    cmd: Literal["pause", "resume", "stop", "set"]
    params: dict[str, float] = {}


class State:
    """Process-wide singletons, built in the lifespan."""

    settings: Settings
    db: Database
    accounts: Accounts
    throttle: LoginThrottle
    availability: Availability
    hub: Hub
    manager: JobManager
    system_paused: dict[str, str]  # run_id -> reason, jobs paused by the watcher (not by a user)


# ---------------------------------------------------------------------- app
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    st = State()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        settings.ensure_dirs()
        st.settings = settings
        st.db = Database(settings.db_path)
        st.db.mark_orphan_runs()
        st.accounts = Accounts(st.db, settings.session_ttl_hours)
        st.throttle = LoginThrottle(settings.login_max_failures, settings.login_lockout_minutes)
        st.availability = Availability(settings.supervisor_status, settings.supervisor_dir)
        st.system_paused = {}
        st.hub = Hub(lambda run_id, chans: st.manager.command(run_id, {"cmd": "subscribe", "channels": chans}))
        st.hub.loop = asyncio.get_running_loop()
        st.manager = JobManager(st.db, settings.runs_dir, st.hub.publish_threadsafe)
        watcher = asyncio.create_task(_watch_availability(st))
        try:
            yield
        finally:
            watcher.cancel()
            st.manager.shutdown()

    app = FastAPI(title="ML Lab", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.st = st

    @app.middleware("http")
    async def security(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and not _origin_ok(request, settings):
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        resp = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            resp.headers.setdefault(k, v)
        if request.url.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    # ------------------------------------------------------------------ dependencies
    def session(request: Request) -> Session:
        s = st.accounts.get_session(request.cookies.get(SESSION_COOKIE))
        if s is None:
            raise HTTPException(401, "not authenticated")
        if request.method not in ("GET", "HEAD", "OPTIONS") and not csrf_ok(s, request.headers.get(CSRF_HEADER)):
            raise HTTPException(403, "missing or invalid CSRF token")
        return s

    def user(s: Annotated[Session, Depends(session)]) -> User:
        return s.user

    def admin(u: Annotated[User, Depends(user)]) -> User:
        if not u.is_admin:
            raise HTTPException(403, "admin only")
        return u

    UserDep = Annotated[User, Depends(user)]

    # ------------------------------------------------------------------ public
    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    # ------------------------------------------------------------------ auth
    @app.post("/api/auth/login")
    def login(body: LoginIn, request: Request, response: Response) -> dict:
        client = _client_ip(request, settings)
        if st.throttle.blocked(client, body.username):
            st.db.audit(None, "login.blocked", {"username": body.username, "client": client})
            raise HTTPException(429, "too many failed attempts; try again later")
        u = st.accounts.verify(body.username, body.password)
        if u is None:
            st.throttle.fail(client, body.username)
            st.db.audit(None, "login.failed", {"username": body.username, "client": client})
            raise HTTPException(401, "invalid username or password")
        st.throttle.success(client, body.username)
        token, csrf = st.accounts.create_session(u)
        response.set_cookie(SESSION_COOKIE, token, max_age=settings.session_ttl_hours * 3600, httponly=True,
                            secure=settings.cookie_secure, samesite="strict", path="/")
        st.db.audit(u.id, "login.ok", {"client": client})
        return {"user": _user_out(u), "csrf": csrf}

    @app.post("/api/auth/logout")
    def logout(response: Response, s: Annotated[Session, Depends(session)]) -> dict:
        st.accounts.delete_session(s.token_hash)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"ok": True}

    @app.get("/api/auth/me")
    def me(s: Annotated[Session, Depends(session)]) -> dict:
        return {"user": _user_out(s.user), "csrf": s.csrf}

    # ------------------------------------------------------------------ system
    @app.get("/api/devices")
    def get_devices(_u: UserDep) -> dict:
        return devices.describe()

    @app.get("/api/availability")
    def get_availability(u: UserDep) -> dict:
        v = st.availability.for_guest(st.manager.admin_busy())
        out = {"guest_allowed": v.allowed, "reason": v.reason, "message": v.message,
               "you_can_train": u.is_admin or v.allowed}
        if u.is_admin:
            h = st.availability.host()
            out["host"] = {"state": h.state, "owner_active": h.owner_active, "owner_reason": h.owner_reason,
                           "unavailable_flag": h.unavailable_flag}
        return out

    # ------------------------------------------------------------------ jobs
    @app.get("/api/jobs/catalog")
    def catalog(_u: UserDep) -> dict:
        return {kind: {"schema": schema.model_json_schema(), "gpu": gpu}
                for kind, (_mod, schema, gpu) in jobs.CATALOG.items()}

    @app.post("/api/jobs", status_code=201)
    def start_job(body: JobIn, u: UserDep) -> dict:
        if body.kind not in jobs.CATALOG:
            raise HTTPException(404, "unknown job kind")
        try:
            cfg = jobs.validate(body.kind, body.config)
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False)) from None
        device = body.device or devices.best_device()
        if device not in devices.available_devices():
            raise HTTPException(422, f"device '{device}' not available here")

        if not u.is_admin:
            v = st.availability.for_guest(st.manager.admin_busy())
            if not v.allowed:
                raise HTTPException(423, {"reason": v.reason, "message": v.message})
        if device == "cuda" and jobs.uses_gpu(body.kind):
            v = st.availability.for_gpu_job()
            if not v.allowed:
                raise HTTPException(423, {"reason": v.reason, "message": v.message})

        limit = settings.max_jobs_admin if u.is_admin else settings.max_jobs_per_user
        if len(st.manager.active(u.id)) >= limit:
            raise HTTPException(429, f"limit of {limit} simultaneous job(s) reached")

        run_id = st.manager.start(u.id, u.is_admin, body.kind, cfg.model_dump(), device)
        st.db.audit(u.id, "job.start", {"run": run_id, "kind": body.kind, "device": device})
        return {"run": run_id, "device": device}

    @app.get("/api/runs")
    def list_runs(u: UserDep) -> list[dict]:
        return st.db.list_runs(None if u.is_admin else u.id)

    def _owned_run(run_id: str, u: User) -> dict:
        run = st.db.get_run(run_id)
        # Same 404 for "missing" and "not yours": do not reveal other users' run ids.
        if run is None or not (u.is_admin or run["owner_id"] == u.id):
            raise HTTPException(404, "run not found")
        return run

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, u: UserDep) -> dict:
        return _owned_run(run_id, u)

    @app.post("/api/runs/{run_id}/control")
    def control(run_id: str, body: ControlIn, u: UserDep) -> dict:
        _owned_run(run_id, u)
        if body.cmd == "resume" and run_id in st.system_paused and not u.is_admin:
            raise HTTPException(423, {"reason": st.system_paused[run_id],
                                      "message": "El laboratorio no está disponible en este momento"})
        if body.cmd == "set" and set(body.params) - {"lr"}:
            raise HTTPException(422, "only 'lr' can be changed live")
        ok = st.manager.command(run_id, {"cmd": body.cmd, "params": body.params})
        if not ok:
            raise HTTPException(409, "run is not active")
        if body.cmd in ("pause", "resume", "stop"):
            st.system_paused.pop(run_id, None)
        st.db.audit(u.id, f"job.{body.cmd}", {"run": run_id})
        return {"ok": True}

    # ------------------------------------------------------------------ websocket
    @app.websocket("/api/ws")
    async def ws(websocket: WebSocket):
        if not _origin_ok(websocket, settings):
            await websocket.close(code=4403)
            return
        s = st.accounts.get_session(websocket.cookies.get(SESSION_COOKIE))
        if s is None:
            await websocket.close(code=4401)
            return
        await websocket.accept()
        conn = Conn(s.user)
        st.hub.add(conn)
        sender = asyncio.create_task(_ws_sender(websocket, conn))
        try:
            while True:
                msg = await websocket.receive_json()
                op, run_id = msg.get("op"), str(msg.get("run", ""))[:32]
                if op == "subscribe":
                    run = st.db.get_run(run_id)
                    if run and st.hub.can_see(s.user, run["owner_id"]):
                        chans = [str(c) for c in msg.get("channels", [])][:16]
                        st.hub.subscribe(conn, run_id, run["owner_id"], chans)
                elif op == "unsubscribe":
                    st.hub.unsubscribe(conn, run_id)
                # Revalidate the session periodically so logouts / password changes cut live sockets.
                if st.accounts.get_session(websocket.cookies.get(SESSION_COOKIE)) is None:
                    break
        except (WebSocketDisconnect, ValueError, RuntimeError):
            pass
        finally:
            sender.cancel()
            st.hub.remove(conn)
            with contextlib.suppress(RuntimeError):
                await websocket.close()

    # ------------------------------------------------------------------ static frontend
    static = settings.static_dir or (Path(__file__).resolve().parents[2] / "frontend" / "dist")
    if static.is_dir():
        root = static.resolve()

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            target = (root / path).resolve()
            if path and target.is_file() and target.is_relative_to(root):
                return FileResponse(target)
            return FileResponse(root / "index.html")

    return app


# ---------------------------------------------------------------------- helpers
def _user_out(u: User) -> dict:
    return {"id": u.id, "username": u.username, "role": u.role}


def _client_ip(request: Request, settings: Settings) -> str:
    host = request.client.host if request.client else "?"
    if settings.trust_proxy_headers and host in ("127.0.0.1", "::1"):
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return host


def _origin_ok(conn: Request | WebSocket, settings: Settings) -> bool:
    origin = conn.headers.get("origin")
    if origin is None:
        return True  # non-browser clients (curl, tests); browsers always send Origin on these requests
    if origin in settings.allowed_origins:
        return True
    hosts = {conn.headers.get("host", "")}
    if settings.trust_proxy_headers and conn.client and conn.client.host in ("127.0.0.1", "::1"):
        hosts.add(conn.headers.get("x-forwarded-host", ""))
    return urlsplit(origin).netloc in hosts - {""}


async def _ws_sender(websocket: WebSocket, conn: Conn) -> None:
    with contextlib.suppress(Exception):
        while True:
            await websocket.send_json(await conn.queue.get())


async def _watch_availability(st: State) -> None:
    """Pauses guest jobs while the owner uses the PC, and every GPU job while a game runs; resumes them after."""
    last: dict | None = None
    while True:
        await asyncio.sleep(WATCH_SECONDS)
        try:
            guest = st.availability.for_guest(st.manager.admin_busy())
            gpu = st.availability.for_gpu_job()
            for h in st.manager.active():
                must_pause = None
                if not gpu.allowed and h.device == "cuda" and jobs.uses_gpu(h.kind):
                    must_pause = gpu
                elif not h.owner_is_admin and not guest.allowed:
                    must_pause = guest
                if must_pause and h.run_id not in st.system_paused and h.status == "running":
                    if st.manager.command(h.run_id, {"cmd": "pause"}):
                        st.system_paused[h.run_id] = must_pause.reason or "unavailable"
                        st.hub.publish({"type": "notice", "run": h.run_id, "owner_id": h.owner_id,
                                        "level": "warning", "reason": must_pause.reason,
                                        "message": must_pause.message})
                elif not must_pause and h.run_id in st.system_paused:
                    if st.manager.command(h.run_id, {"cmd": "resume"}):
                        del st.system_paused[h.run_id]
            now = {"type": "availability", "guest_allowed": guest.allowed, "message": guest.message,
                   "gpu_allowed": gpu.allowed}
            if now != last:
                st.hub.broadcast(now)
                last = now
        except Exception:  # noqa: BLE001, S110 - the watcher must never die
            pass
