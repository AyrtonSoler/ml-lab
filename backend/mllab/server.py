"""HTTP + WebSocket API. Every route except /api/health requires a session."""


import asyncio
import base64
import contextlib
import json
import math
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

from . import devices, jobs
from .auth import CSRF_HEADER, SESSION_COOKIE, Accounts, AuthError, LoginThrottle, Session, User, csrf_ok
from .availability import Availability
from .config import Settings, get_settings
from .datasets import DatasetStore, IngestError, Limits
from .datasets.builtin import CATALOG as BUILTINS
from .datasets.prepare import Recipe, prepare_tabular
from .datasets.synthetic import DrawnSpec, SyntheticSpec, from_drawn, generate
from .db import Database
from .gpu_lease import GpuLease
from .hub import Conn, Hub
from .nn.estimate import vram_mib
from .nn.graph import Graph, GraphError, infer
from .runner import JobManager

WATCH_SECONDS = 2.0
WS_RECHECK_SECONDS = 30.0
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; connect-src 'self'; worker-src 'self' blob:; "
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


LIVE_PARAMS = {"lr", "inspect", "sigma"}


class ControlIn(BaseModel):
    cmd: Literal["pause", "resume", "stop", "set"]
    params: dict[str, float] = {}


class ExplainIn(BaseModel):
    model_config = {"extra": "forbid"}

    pixels: str = Field(max_length=4_000_000)  # base64 uint8 (H, W, C) in the model's input size
    target: int | None = Field(None, ge=0)


class DecodeIn(BaseModel):
    model_config = {"extra": "forbid"}

    points: list[list[float]] = Field(min_length=1, max_length=256)

    @field_validator("points")
    @classmethod
    def _finite(cls, v):
        if any(len(p) > 64 or not all(math.isfinite(x) and abs(x) < 1e3 for x in p) for p in v):
            raise ValueError("invalid points")
        return v


class GenerateIn(BaseModel):
    model_config = {"extra": "forbid"}

    prompt: str = Field("", max_length=2000)
    length: int = Field(200, ge=1, le=600)
    temperature: float = Field(0.8, ge=0.05, le=3.0)
    top_k: int = Field(0, ge=0, le=1000)


class InferIn(BaseModel):
    model_config = {"extra": "forbid"}

    graph: dict
    dataset: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=64)
    recipe: dict = {}
    batch_size: int = Field(64, ge=1, le=4096)
    optimizer: str = "adam"


class SyntheticIn(BaseModel):
    model_config = {"extra": "forbid"}
    name: str = Field(min_length=1, max_length=80)
    spec: SyntheticSpec


class DrawnIn(BaseModel):
    model_config = {"extra": "forbid"}
    name: str = Field(min_length=1, max_length=80)
    spec: DrawnSpec


class RedeemIn(BaseModel):
    model_config = {"extra": "forbid"}
    code: str = Field(min_length=16, max_length=64)
    username: str = Field(max_length=32)
    password: str = Field(max_length=256)


class InviteIn(BaseModel):
    model_config = {"extra": "forbid"}
    hours: float = Field(72, gt=0)
    note: str = Field("", max_length=80)


class UserPatch(BaseModel):
    model_config = {"extra": "forbid"}
    disabled: bool | None = None
    logout: bool = False


class AvailabilityIn(BaseModel):
    model_config = {"extra": "forbid"}
    unavailable: bool


class TargetIn(BaseModel):
    target: str | None = Field(None, max_length=64)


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
    datasets: DatasetStore
    lease: GpuLease
    shapes: dict  # (dataset, recipe) -> (input_shape, n_out, task, dataset_bytes): cache for the network editor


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
        st.availability = Availability(settings.supervisor_status, settings.supervisor_dir,
                                       settings.data_dir)
        st.system_paused = {}
        st.hub = Hub(lambda run_id, chans: st.manager.command(run_id, {"cmd": "subscribe", "channels": chans}))
        st.hub.loop = asyncio.get_running_loop()
        st.manager = JobManager(st.db, settings.runs_dir, st.hub.publish_threadsafe,
                                guest_job_seconds=settings.guest_job_minutes * 60)
        st.datasets = DatasetStore(
            st.db, settings.datasets_dir, settings.cache_dir,
            Limits(max_columns=settings.max_columns, image_max_side=settings.image_max_side,
                   zip_max_files=settings.zip_max_files, zip_max_uncompressed=settings.zip_max_uncompressed_mb * 2**20),
            settings.storage_mb_user * 2**20)
        st.lease = GpuLease(settings.supervisor_dir or (settings.supervisor_status.parent
                                                        if settings.supervisor_status else None))
        st.shapes = {}
        watcher = asyncio.create_task(_watch_availability(st))
        try:
            yield
        finally:
            watcher.cancel()
            st.manager.shutdown()
            st.lease.release_all()

    app = FastAPI(title="ML Lab", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.st = st
    app.add_middleware(BodyLimit, limit=settings.max_body_mb * 2**20, exempt=("/api/datasets/upload",))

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
        st.db.audit(u.id, "login.ok", {"client": client})
        return _start_session(u, response)

    def _start_session(u: User, response: Response) -> dict:
        token, csrf = st.accounts.create_session(u)
        response.set_cookie(SESSION_COOKIE, token, max_age=settings.session_ttl_hours * 3600, httponly=True,
                            secure=settings.cookie_secure, samesite="strict", path="/")
        return {"user": _user_out(u), "csrf": csrf}

    @app.post("/api/auth/redeem")
    def redeem(body: RedeemIn, request: Request, response: Response) -> dict:
        """Create a guest account with a single-use invitation, then log in."""
        client = _client_ip(request, settings)
        # Per client only: a shared key would let anyone lock every invitee out. Codes are 192-bit random anyway.
        key = f"@invite:{client}"
        if st.throttle.blocked(client, key):
            raise HTTPException(429, "too many failed attempts; try again later")
        try:
            u = st.accounts.redeem_invite(body.code, body.username, body.password)
        except AuthError as e:
            if "invitation" in str(e):
                st.throttle.fail(client, key)
                st.db.audit(None, "invite.failed", {"client": client})
            raise HTTPException(400, str(e)) from None
        st.db.audit(u.id, "invite.redeemed", {"client": client})
        st.db.audit(u.id, "login.ok", {"client": client})
        return _start_session(u, response)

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

    # ------------------------------------------------------------------ admin
    AdminDep = Annotated[User, Depends(admin)]

    @app.get("/api/admin/users")
    def admin_users(_a: AdminDep) -> list[dict]:
        active: dict[int, int] = {}
        for h in st.manager.active():
            active[h.owner_id] = active.get(h.owner_id, 0) + 1
        users = st.accounts.list_users()
        for x in users:
            x["active_jobs"] = active.get(x["id"], 0)
            x["storage_mb"] = round(st.datasets.usage(x["id"]) / 2**20, 1)
        return users

    @app.patch("/api/admin/users/{user_id}")
    def admin_user_patch(user_id: int, body: UserPatch, a: AdminDep) -> dict:
        if user_id == a.id and body.disabled:
            raise HTTPException(400, "you cannot disable your own account")
        try:
            if body.disabled is not None:
                st.accounts.set_disabled(user_id, body.disabled)
                if body.disabled:
                    for h in st.manager.active(user_id):
                        st.manager.command(h.run_id, {"cmd": "stop"})
            if body.logout:
                st.accounts.logout_everywhere(user_id)
        except AuthError as e:
            raise HTTPException(404, str(e)) from None
        st.db.audit(a.id, "admin.user", {"user": user_id, **body.model_dump(exclude_none=True)})
        return {"ok": True}

    @app.get("/api/admin/invites")
    def admin_invites(_a: AdminDep) -> list[dict]:
        return st.accounts.list_invites()

    @app.post("/api/admin/invites", status_code=201)
    def admin_invite_create(body: InviteIn, a: AdminDep) -> dict:
        hours = min(body.hours, settings.invite_max_hours)
        invite_id, code = st.accounts.create_invite(a.id, hours, body.note.strip())
        st.db.audit(a.id, "admin.invite", {"invite": invite_id, "hours": hours})
        return {"id": invite_id, "code": code, "hours": hours}

    @app.delete("/api/admin/invites/{invite_id}")
    def admin_invite_revoke(invite_id: int, a: AdminDep) -> dict:
        try:
            st.accounts.revoke_invite(invite_id)
        except AuthError as e:
            raise HTTPException(404, str(e)) from None
        st.db.audit(a.id, "admin.invite_revoke", {"invite": invite_id})
        return {"ok": True}

    @app.get("/api/admin/audit")
    def admin_audit(_a: AdminDep, limit: Annotated[int, Query(ge=1, le=1000)] = 200,
                    before: float | None = None) -> list[dict]:
        return st.db.list_audit(limit, before)

    @app.get("/api/admin/settings")
    def admin_settings(_a: AdminDep) -> dict:
        return {"guest_job_minutes": settings.guest_job_minutes, "guest_max_runs": settings.guest_max_runs,
                "max_jobs_per_user": settings.max_jobs_per_user, "max_upload_mb_user": settings.max_upload_mb_user,
                "storage_mb_user": settings.storage_mb_user, "session_ttl_hours": settings.session_ttl_hours,
                "invite_max_hours": settings.invite_max_hours, "supervisor": settings.supervisor_status is not None}

    @app.post("/api/admin/availability")
    def admin_availability(body: AvailabilityIn, a: AdminDep) -> dict:
        """The manual "not available" switch: guests cannot train while it is on."""
        st.availability.set_unavailable(body.unavailable)
        st.db.audit(a.id, "admin.unavailable", {"on": body.unavailable})
        return get_availability(a)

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
        gpu_job = jobs.uses_gpu(body.kind, cfg)
        device = body.device or (devices.best_device() if gpu_job else "cpu")
        if device not in devices.available_devices():
            raise HTTPException(422, f"device '{device}' not available here")

        if not u.is_admin:
            v = st.availability.for_guest(st.manager.admin_busy())
            if not v.allowed:
                raise HTTPException(423, {"reason": v.reason, "message": v.message})
        if device == "cuda" and gpu_job:
            v = st.availability.for_gpu_job()
            if not v.allowed:
                raise HTTPException(423, {"reason": v.reason, "message": v.message})

        limit = settings.max_jobs_admin if u.is_admin else settings.max_jobs_per_user
        if len(st.manager.active(u.id)) >= limit:
            raise HTTPException(429, f"limit of {limit} simultaneous job(s) reached")
        if not u.is_admin:
            if st.db.count_runs(u.id) >= settings.guest_max_runs:
                raise HTTPException(429, f"you have {settings.guest_max_runs} saved runs, the most a guest can keep. "
                                         "Delete some to train again")
            _guest_disk_check(u)

        build_inputs = None
        ds_id = getattr(cfg, "dataset", None)
        if ds_id:
            ds = st.datasets.get(u, ds_id)
            if ds is None:
                raise HTTPException(404, "dataset not found")
            if ds["kind"] == "text" and body.kind != "seq":
                raise HTTPException(422, "text datasets are trained on the Sequences page")
            if jobs.input_mode(body.kind) == "dataset":
                ds_inputs = {"dataset_dir": str(st.datasets.folder(ds)), "dataset_kind": ds["kind"],
                             "meta": ds["meta"]}

                def build_inputs(_run_dir: Path) -> dict:
                    return ds_inputs
            else:
                try:
                    x2, y2, n_cls = st.datasets.xy2d(ds)
                except ValueError as e:
                    raise HTTPException(422, str(e)) from None

                def build_inputs(run_dir: Path) -> dict:
                    path = run_dir / "input.npz"
                    np.savez(path, x=x2, y=y2)
                    return {"xy": str(path), "classes": n_cls}

        lease = False
        if body.kind in ("nn", "nn_search", "seq", "vae"):
            prep = {"seq": _seq_prepare, "vae": _vae_prepare}.get(body.kind, _nn_prepare)
            extra = prep(cfg, ds, u, device)
            lease = extra.pop("lease", False)
            base_inputs = build_inputs

            def build_inputs(run_dir: Path) -> dict:
                return {**(base_inputs(run_dir) if base_inputs else {}), **extra}

        run_id = st.manager.start(u.id, u.is_admin, body.kind, cfg.model_dump(), device, build_inputs)
        if lease:
            st.lease.acquire(run_id)
        st.db.audit(u.id, "job.start", {"run": run_id, "kind": body.kind, "device": device, "gpu_lease": lease})
        return {"run": run_id, "device": device, "gpu_lease": lease}

    def _guest_disk_check(u: User) -> None:
        """Guests never fill the owner's disk: a floor of free space, and a cap on their saved runs."""
        if _disk_free_gb(settings.data_dir) < settings.min_free_disk_gb:
            raise HTTPException(507, "the lab is low on disk space. Ask the owner")
        used = sum(_folder_bytes(settings.runs_dir / r["id"]) for r in st.db.list_runs(u.id, limit=100_000))
        if used > settings.guest_runs_mb * 2**20:
            raise HTTPException(429, f"your saved runs use {used / 2**30:.1f} GB, the most a guest can keep is "
                                     f"{settings.guest_runs_mb / 1024:.0f} GB. Delete some to train again")

    # ------------------------------------------------------------------ networks
    def _nn_shape(ds: dict, recipe: Recipe) -> tuple[tuple[int, ...], int, str, int]:
        key = (ds["id"], recipe.model_dump_json())
        if key in st.shapes:
            return st.shapes[key]
        if ds["kind"] == "image":
            h, w, c = ds["meta"]["shape"]
            n_out = len(ds["meta"].get("classes") or [])
            res = ((c, h, w), n_out, "classification", int(ds["rows"]) * h * w * c)
        else:
            r = recipe if recipe.target else recipe.model_copy(update={"target": ds["meta"].get("target")})
            if not r.target:
                raise HTTPException(422, "choose a target column")
            try:
                p = prepare_tabular(st.datasets.frame(ds), r)
            except ValueError as e:
                raise HTTPException(422, str(e)) from None
            n_feat = p.X["train"].shape[1]
            n_out = len(p.classes or []) if p.task == "classification" else 1
            res = ((n_feat,), n_out, p.task, int(sum(len(v) for v in p.X.values())) * n_feat * 4)
        if len(st.shapes) > 64:
            st.shapes.clear()
        st.shapes[key] = res
        return res

    def _free_vram() -> tuple[int, int] | None:
        gpus = devices._nvidia_smi()
        if not gpus:
            return None
        return gpus[0]["memory_total_mib"] - gpus[0]["memory_used_mib"], gpus[0]["memory_total_mib"]

    def _nn_prepare(cfg, ds: dict, u: User, device: str) -> dict:
        """Shape check, VRAM estimate and GPU lease decision, continuation weights."""
        shape, n_out, _task, ds_bytes = _nn_shape(ds, cfg.recipe)
        try:
            info = infer(cfg.graph, shape, n_out)
        except GraphError as e:
            raise HTTPException(422, {"message": str(e), "path": e.path}) from None
        out: dict = {}
        if getattr(cfg, "init_from", None):
            src = st.db.get_run(cfg.init_from)
            folder = settings.runs_dir / cfg.init_from
            if src is None or src["kind"] != "nn" or not (u.is_admin or src["owner_id"] == u.id):
                raise HTTPException(404, "source run not found")
            ckpt = next((folder / f for f in ("best.pt", "last.pt") if (folder / f).is_file()), None)
            model = folder / "model.json"
            if ckpt is None or not model.is_file():
                raise HTTPException(422, "that run has no saved weights")
            m = json.loads(model.read_text(encoding="utf-8"))
            if m["graph"] != cfg.graph.model_dump() or m["input_shape"] != list(shape) or m["n_out"] != n_out:
                raise HTTPException(422, "the architecture or the data does not match the source run")
            out["init_from"] = str(ckpt)
        if device == "cuda":
            out.update(_lease_decision(vram_mib(info, cfg.train.batch_size, cfg.train.optimizer, ds_bytes),
                                       cfg.gpu_priority, u))
        return out

    def _lease_decision(need: int, priority: bool, u: User) -> dict:
        """Does the job fit in free VRAM? If not (or if asked), the admin's job leases the GPU from Ollama."""
        fv = _free_vram()
        if not fv:
            return {}
        free, total = fv
        if need > total - 300:
            raise HTTPException(422, f"the model needs about {need} MiB of VRAM and the GPU has {total} MiB. "
                                     "Use a smaller batch or a smaller model")
        if priority or need > free - 256:
            if not u.is_admin:
                raise HTTPException(423, {"reason": "vram", "message": "Not enough free GPU memory right now "
                                          f"(needs about {need} MiB, {free} MiB free)"})
            if st.lease.enabled:
                return {"lease": True, "wait_vram_mib": need}
        return {}

    def _vae_prepare(cfg, ds: dict, u: User, device: str) -> dict:
        from .jobs import vae

        if ds["kind"] != "image":
            raise HTTPException(422, "the autoencoder needs an image dataset")
        h, w, c = ds["meta"]["shape"]
        if device != "cuda":
            return {}
        return _lease_decision(vae.vram_mib(cfg, h * w * c, int(ds["rows"]) * h * w * c), cfg.gpu_priority, u)

    # ------------------------------------------------------------------ sequences
    def _seq_shape(ds: dict, cfg) -> dict:
        """Mode, input/output sizes and data size for a sequence job, from the dataset's metadata (no loading)."""
        from .jobs.seq import MODES

        mode = MODES.get(ds["kind"])
        if mode is None:
            raise HTTPException(422, "this dataset cannot be used here")
        if mode == "text":
            v = int(ds["meta"].get("vocab") or ds["cols"])
            return {"mode": mode, "block": cfg.window, "n_in": v, "n_out": v,
                    "bytes": int(ds["meta"].get("chars", 0)) * 8}
        if mode == "forecast":
            col = cfg.column or (ds["meta"].get("series") or {}).get("value")
            cols = {c["name"]: c for c in st.datasets.profile(ds).get("columns", [])}
            if not col or col not in cols or cols[col].get("kind") != "numeric":
                raise HTTPException(422, "choose a numeric column to forecast")
            return {"mode": mode, "block": cfg.window, "n_in": 1, "n_out": 1, "bytes": int(ds["rows"]) * 4,
                    "column": col}
        h, w, c = ds["meta"]["shape"]
        return {"mode": mode, "block": h, "n_in": w * c, "n_out": len(ds["meta"].get("classes") or []),
                "bytes": int(ds["rows"]) * h * w * c}

    def _seq_prepare(cfg, ds: dict, u: User, device: str) -> dict:
        from .nn import seq as S

        sh = _seq_shape(ds, cfg)
        params = S.count_params(cfg.model, sh["mode"], sh["block"], sh["n_in"], sh["n_out"])
        if params > 200_000_000:
            raise HTTPException(422, f"model too large ({params:,} parameters)")
        out: dict = {}
        if cfg.init_from:
            src = st.db.get_run(cfg.init_from)
            folder = settings.runs_dir / cfg.init_from
            if src is None or src["kind"] != "seq" or not (u.is_admin or src["owner_id"] == u.id):
                raise HTTPException(404, "source run not found")
            ckpt = next((folder / f for f in ("best.pt", "last.pt") if (folder / f).is_file()), None)
            if ckpt is None or not (folder / "model.json").is_file():
                raise HTTPException(422, "that run has no saved weights")
            m = json.loads((folder / "model.json").read_text(encoding="utf-8"))
            if (m["model"] != cfg.model.model_dump() or m["mode"] != sh["mode"] or m["block"] != sh["block"]
                    or m["n_in"] != sh["n_in"]):
                raise HTTPException(422, "the model or the data does not match the source run")
            out["init_from"] = str(ckpt)
        if device == "cuda":
            out.update(_lease_decision(S.vram_mib(cfg.model, cfg.train, sh["block"], params, sh["bytes"]),
                                       cfg.gpu_priority, u))
        return out

    @app.get("/api/seq/schema")
    def seq_schema(_u: UserDep) -> dict:
        from .nn import seq as S

        return {"model": S.SeqModel.model_json_schema(), "train": S.SeqTrain.model_json_schema()}

    @app.post("/api/seq/infer")
    def seq_infer(body: dict, u: UserDep) -> dict:
        from .jobs.seq import Config as SeqConfig
        from .nn import seq as S

        try:
            cfg = SeqConfig.model_validate(body)
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False)) from None
        ds = st.datasets.get(u, cfg.dataset)
        if ds is None:
            raise HTTPException(404, "dataset not found")
        sh = _seq_shape(ds, cfg)
        params = S.count_params(cfg.model, sh["mode"], sh["block"], sh["n_in"], sh["n_out"])
        fv = _free_vram()
        return {**sh, "params": params, "vram_mib": S.vram_mib(cfg.model, cfg.train, sh["block"], params, sh["bytes"]),
                "free_vram_mib": fv[0] if fv else None, "total_vram_mib": fv[1] if fv else None,
                "lease_available": st.lease.enabled and u.is_admin}

    _models: dict[tuple[str, str], tuple] = {}
    _infer_lock = threading.Lock()

    def _cached_model(run_id: str, u: User, kinds: tuple[str, ...], loader, what: str):
        """(model, meta) of a finished run, loaded once on the CPU and kept in a small LRU (reloaded when the
        weights change). Inference endpoints serialize on one lock: they are short and backward() on a shared
        model is not thread-safe."""
        import torch

        run = _owned_run(run_id, u)
        if run["kind"] not in kinds:
            raise HTTPException(422, f"this run cannot be used to {what}")
        folder = settings.runs_dir / run_id
        weights = folder / "best.pt" if (folder / "best.pt").exists() else folder / "last.pt"
        mtime = weights.stat().st_mtime if weights.exists() else 0
        key = (what, run_id)
        if key not in _models or _models[key][2] != mtime:
            torch.set_num_threads(min(torch.get_num_threads(), 2))
            try:
                model, meta = loader(folder)
            except (FileNotFoundError, KeyError):
                raise HTTPException(409, "the model has no saved weights yet") from None
            except ValueError as e:
                raise HTTPException(422, str(e)) from None
            if len(_models) >= 4:
                _models.pop(next(iter(_models)))
            _models[key] = (model, meta, mtime)
        return _models[key][:2]

    @app.post("/api/runs/{run_id}/generate")
    def run_generate(run_id: str, body: GenerateIn, u: UserDep) -> dict:
        """Interactive text generation from a finished language model (CPU, in this process)."""
        from .nn import seq as S

        def loader(folder: Path):
            model, meta = S.load_for_inference(folder)
            if meta["mode"] != "text":
                raise ValueError("only text models can generate text")
            return model, meta

        model, meta = _cached_model(run_id, u, ("seq",), loader, "generate text")
        with _infer_lock:
            return S.generate(model, meta["vocab"], meta["block"], body.prompt, body.length, body.temperature,
                              body.top_k, details=True)

    @app.post("/api/runs/{run_id}/explain")
    def run_explain(run_id: str, body: ExplainIn, u: UserDep) -> dict:
        """Probabilities, saliency, Grad-CAM and layer activations of an image classifier for one image."""
        from .nn import explain as X

        model, meta = _cached_model(run_id, u, ("nn",), X.load, "explain images")
        c, h, w = meta["input_shape"]
        try:
            raw = np.frombuffer(base64.b64decode(body.pixels, validate=True), dtype=np.uint8)
        except ValueError:
            raise HTTPException(422, "pixels: invalid base64") from None
        if raw.size != h * w * c:
            raise HTTPException(422, f"the image must be {h}×{w}×{c}")
        if body.target is not None and not 0 <= body.target < meta["n_out"]:
            raise HTTPException(422, "class out of range")
        with _infer_lock:
            return X.explain(model, meta, raw.reshape(h, w, c), body.target)

    @app.post("/api/runs/{run_id}/decode")
    def run_decode(run_id: str, body: DecodeIn, u: UserDep) -> dict:
        """Image decoded from a point of an autoencoder's latent space (missing dimensions are 0)."""
        import torch

        from .jobs import vae

        model, meta = _cached_model(run_id, u, ("vae",), vae.load_decoder, "decode")
        z = torch.zeros(len(body.points), meta["latent"])
        for i, p in enumerate(body.points):
            z[i, : min(len(p), meta["latent"])] = torch.tensor(p[: meta["latent"]])
        with _infer_lock, torch.no_grad():
            out = model["dec"](z)
        c, h, w = meta["shape"]
        return {"shape": [h, w, c],
                "images": [base64.b64encode(vae.to_image(o, meta["shape"]).tobytes()).decode() for o in out]}

    @app.get("/api/nn/schema")
    def nn_schema(_u: UserDep) -> dict:
        from .nn.train import TrainCfg

        return {"train": TrainCfg.model_json_schema()}

    @app.post("/api/nn/infer")
    def nn_infer(body: InferIn, u: UserDep) -> dict:
        ds = st.datasets.get(u, body.dataset)
        if ds is None:
            raise HTTPException(404, "dataset not found")
        try:
            graph = Graph.model_validate(body.graph)
            recipe = Recipe.model_validate(body.recipe)
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False)) from None
        shape, n_out, task, ds_bytes = _nn_shape(ds, recipe)
        try:
            info = infer(graph, shape, n_out)
        except GraphError as e:
            return {"ok": False, "error": e.message, "path": e.path, "input": list(shape), "task": task}
        fv = _free_vram()
        return {"ok": True, **info, "task": task,
                "vram_mib": vram_mib(info, body.batch_size, body.optimizer, ds_bytes),
                "free_vram_mib": fv[0] if fv else None, "total_vram_mib": fv[1] if fv else None,
                "lease_available": st.lease.enabled and u.is_admin}

    @app.get("/api/runs/{run_id}/metrics")
    def run_metrics(run_id: str, u: UserDep) -> dict:
        """Metric history as columns (downsampled to at most ~3000 points per series)."""
        _owned_run(run_id, u)
        f = settings.runs_dir / run_id / "metrics.jsonl"
        if not f.is_file():
            return {"columns": {}}
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        keys = sorted({k for r in rows for k in r})
        cols = {k: [r.get(k) for r in rows] for k in keys}
        # keep every epoch-level point (sparse keys), thin the dense ones
        if len(rows) > 3000:
            stride = len(rows) // 3000 + 1
            keep = [i for i, r in enumerate(rows) if i % stride == 0 or any(k.startswith("val_") for k in r)]
            cols = {k: [v[i] for i in keep] for k, v in cols.items()}
        return {"columns": cols}

    @app.get("/api/runs/{run_id}/checkpoint")
    def run_checkpoint(run_id: str, u: UserDep, which: Literal["best", "last", "model"] = "best"):
        _owned_run(run_id, u)
        folder = settings.runs_dir / run_id
        name = "model.json" if which == "model" else f"{which}.pt"
        f = folder / name
        if not f.is_file() and which == "best":
            f = folder / "last.pt"
        if not f.is_file():
            raise HTTPException(404, "no checkpoint")
        return FileResponse(f, filename=f"mllab-{run_id[:6]}-{f.name}", media_type="application/octet-stream")

    @app.get("/api/runs/{run_id}/export")
    def run_export(run_id: str, u: UserDep, format: Literal["onnx", "pt2"] = "onnx"):  # noqa: A002
        """The model in a portable format, plus a description of its input and output (header x-model-info)."""
        from . import export as E

        run = _owned_run(run_id, u)
        if run["status"] not in ("done", "stopped"):
            raise HTTPException(409, "the run has not finished yet")
        try:
            with _infer_lock:
                path, desc = E.export(run, settings.runs_dir / run_id, format)
        except FileNotFoundError:
            raise HTTPException(409, "this run has no saved weights") from None
        except E.ExportError as e:
            raise HTTPException(422, str(e)) from None
        st.db.audit(u.id, "run.export", {"run": run_id, "format": format})
        return FileResponse(path, filename=f"mllab-{run['kind']}-{run_id[:6]}{E.FORMATS[format]}",
                            media_type="application/octet-stream",
                            headers={"x-model-info": base64.b64encode(json.dumps(desc).encode()).decode()})

    _bundle_lock = threading.Lock()

    def _bundle_run(run_id: str, u: User) -> dict:
        run = _owned_run(run_id, u)
        if run["status"] not in ("done", "stopped"):
            raise HTTPException(409, "the run has not finished yet")
        # The ZIP is written next to the run (and counts toward its owner's disk), so the free-disk floor that
        # applies to guests' uploads and jobs applies here too.
        if not u.is_admin and _disk_free_gb(settings.data_dir) < settings.min_free_disk_gb:
            raise HTTPException(507, "the lab is low on disk space. Ask the owner")
        return run

    @app.get("/api/runs/{run_id}/code")
    def run_code(run_id: str, u: UserDep) -> dict:
        """The run as a folder of Python code (model, weights, predict.py, train.py, README): every file, with the
        content of the text ones, for the code viewer."""
        from . import bundle

        run = _bundle_run(run_id, u)
        try:
            with _bundle_lock:
                files = bundle.listing(run, settings.runs_dir / run_id)
        except bundle.BundleError as e:
            raise HTTPException(422, str(e)) from None
        return {"folder": f"mllab-{run['kind']}-{run_id[:8]}", "files": files}

    @app.get("/api/runs/{run_id}/code.zip")
    def run_code_zip(run_id: str, u: UserDep):
        from . import bundle

        run = _bundle_run(run_id, u)
        try:
            with _bundle_lock:
                path = bundle.build(run, settings.runs_dir / run_id)
        except bundle.BundleError as e:
            raise HTTPException(422, str(e)) from None
        st.db.audit(u.id, "run.export", {"run": run_id, "format": "code"})
        return FileResponse(path, filename=f"mllab-{run['kind']}-{run_id[:8]}.zip", media_type="application/zip")

    @app.get("/api/export/formats")
    def export_formats(_u: UserDep) -> dict:
        from . import export as E

        return {"onnx": E.onnx_available(), "pt2": True}

    @app.get("/api/runs/{run_id}/report.html")
    def run_report_html(run_id: str, u: UserDep, download: bool = False) -> Response:
        from . import report

        run = _owned_run(run_id, u)
        headers = {"content-security-policy": report.CSP, "x-content-type-options": "nosniff"}
        if download:
            headers["content-disposition"] = f'attachment; filename="mllab-{run["kind"]}-{run_id[:6]}.html"'
        return Response(report.render(run, settings.runs_dir / run_id), media_type="text/html; charset=utf-8",
                        headers=headers)

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str, u: UserDep) -> dict:
        import shutil

        run = _owned_run(run_id, u)
        if any(h.run_id == run_id for h in st.manager.active()):
            raise HTTPException(409, "stop the run before deleting it")
        folder = (settings.runs_dir / run_id).resolve()
        if folder.parent != settings.runs_dir.resolve():
            raise HTTPException(400, "invalid path")
        shutil.rmtree(folder, ignore_errors=True)
        st.db.delete_run(run_id)
        for key in [k for k in _models if k[1] == run_id]:
            _models.pop(key, None)
        st.db.audit(u.id, "run.delete", {"run": run_id, "kind": run["kind"]})
        return {"ok": True}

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

    @app.get("/api/runs/{run_id}/report")
    def run_report(run_id: str, u: UserDep) -> dict:
        """Final evaluation and last visual frames of a finished classic run."""
        _owned_run(run_id, u)
        folder = settings.runs_dir / run_id
        out: dict = {}
        for name in ("eval", "visuals", "model"):
            f = folder / f"{name}.json"
            out[name] = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
        return out

    @app.get("/api/classic/algorithms")
    def classic_algorithms(_u: UserDep) -> list[dict]:
        from .classic.algorithms import catalog

        return catalog()

    @app.post("/api/runs/{run_id}/control")
    def control(run_id: str, body: ControlIn, u: UserDep) -> dict:
        _owned_run(run_id, u)
        if body.cmd == "resume" and run_id in st.system_paused and not u.is_admin:
            raise HTTPException(423, {"reason": st.system_paused[run_id],
                                      "message": "The lab is not available right now"})
        if body.cmd == "set" and set(body.params) - LIVE_PARAMS:
            raise HTTPException(422, f"only {sorted(LIVE_PARAMS)} can be changed live")
        ok = st.manager.command(run_id, {"cmd": body.cmd, "params": body.params})
        if not ok:
            raise HTTPException(409, "run is not active")
        if body.cmd in ("pause", "resume", "stop"):
            st.system_paused.pop(run_id, None)
        st.db.audit(u.id, f"job.{body.cmd}", {"run": run_id})
        return {"ok": True}

    # ------------------------------------------------------------------ datasets
    def _ds(ds_id: str, u: User, write: bool = False) -> dict:
        ds = st.datasets.get(u, ds_id[:40])
        if ds is None:
            raise HTTPException(404, "dataset not found")
        if write and not (u.is_admin or ds["owner_id"] == u.id):
            raise HTTPException(403, "only the owner can change this dataset")
        return ds

    @app.get("/api/datasets")
    def list_datasets(u: UserDep) -> dict:
        return st.datasets.list(u)

    @app.post("/api/datasets/upload", status_code=201)
    async def upload_dataset(request: Request, u: UserDep,
                             filename: Annotated[str, Query(min_length=1, max_length=200)],
                             name: Annotated[str | None, Query(max_length=80)] = None,
                             as_text: bool = False) -> dict:
        limit = (settings.max_upload_mb_admin if u.is_admin else settings.max_upload_mb_user) * 2**20
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise HTTPException(413, f"file too large (the limit is {limit // 2**20} MB)")
        if not u.is_admin and _disk_free_gb(settings.data_dir) < settings.min_free_disk_gb:
            raise HTTPException(507, "the lab is low on disk space. Ask the owner")
        tmp_dir = settings.cache_dir / "uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / uuid.uuid4().hex
        size = 0
        try:
            with open(tmp, "wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"file too large (the limit is {limit // 2**20} MB)")
                    f.write(chunk)
            if size == 0:
                raise HTTPException(422, "empty file")
            try:
                ds = await asyncio.to_thread(st.datasets.create_from_upload, u, tmp, filename, name, as_text)
            except IngestError as e:
                raise HTTPException(422, str(e)) from None
        finally:
            tmp.unlink(missing_ok=True)
        st.db.audit(u.id, "dataset.upload", {"id": ds["id"], "bytes": size})
        return ds

    @app.post("/api/datasets/builtin/{key}", status_code=202)
    def load_builtin(key: str, u: UserDep) -> dict:
        b = BUILTINS.get(key)
        if b is None:
            raise HTTPException(404, "unknown built-in dataset")
        if b.download_mb and not u.is_admin:
            raise HTTPException(403, "only the admin can download datasets from the internet")
        status = st.datasets.start_builtin(key)
        st.db.audit(u.id, "dataset.builtin", {"key": key})
        return {"status": status}

    @app.post("/api/datasets/synthetic", status_code=201)
    def synthetic_dataset(body: SyntheticIn, u: UserDep) -> dict:
        df = generate(body.spec)
        target = "target" if "target" in df.columns else "label"
        return st.datasets.create_from_frame(u, df, body.name, f"synthetic:{body.spec.generator}", target)

    @app.post("/api/datasets/drawn", status_code=201)
    def drawn_dataset(body: DrawnIn, u: UserDep) -> dict:
        try:
            df = from_drawn(body.spec)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return st.datasets.create_from_frame(u, df, body.name, "drawn", "label")

    @app.get("/api/datasets/{ds_id}")
    def get_dataset(ds_id: str, u: UserDep) -> dict:
        ds = _ds(ds_id, u)
        return {**ds, "profile": st.datasets.profile(ds)}

    @app.get("/api/datasets/{ds_id}/rows")
    def dataset_rows(ds_id: str, u: UserDep, offset: Annotated[int, Query(ge=0)] = 0,
                     limit: Annotated[int, Query(ge=1, le=500)] = 100,
                     sort: Annotated[str | None, Query(max_length=64)] = None, desc: bool = False) -> dict:
        ds = _ds(ds_id, u)
        if ds["kind"] != "tabular":
            raise HTTPException(422, "not a table dataset")
        return st.datasets.rows(ds, offset, limit, sort, desc)

    @app.get("/api/datasets/{ds_id}/scatter")
    def dataset_scatter(ds_id: str, u: UserDep, x: Annotated[str, Query(max_length=64)],
                        y: Annotated[str, Query(max_length=64)],
                        color: Annotated[str | None, Query(max_length=64)] = None,
                        max_points: Annotated[int, Query(ge=10, le=20_000)] = 5000) -> dict:
        ds = _ds(ds_id, u)
        try:
            return st.datasets.scatter(ds, x, y, color, max_points)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @app.get("/api/datasets/{ds_id}/images")
    def dataset_images(ds_id: str, u: UserDep, offset: Annotated[int, Query(ge=0)] = 0,
                       limit: Annotated[int, Query(ge=1, le=400)] = 120,
                       label: Annotated[int | None, Query(ge=0)] = None) -> dict:
        ds = _ds(ds_id, u)
        if ds["kind"] != "image":
            raise HTTPException(422, "not an image dataset")
        return st.datasets.images(ds, offset, limit, label)

    @app.get("/api/datasets/{ds_id}/text")
    def dataset_text(ds_id: str, u: UserDep, offset: Annotated[int, Query(ge=0)] = 0,
                     limit: Annotated[int, Query(ge=1, le=20000)] = 4000) -> dict:
        ds = _ds(ds_id, u)
        if ds["kind"] != "text":
            raise HTTPException(422, "not a text dataset")
        return st.datasets.text(ds, offset, limit)

    @app.post("/api/datasets/{ds_id}/target")
    def dataset_target(ds_id: str, body: TargetIn, u: UserDep) -> dict:
        ds = _ds(ds_id, u, write=True)
        if ds["owner_id"] is None and not u.is_admin:
            raise HTTPException(403, "only the admin can change built-in datasets")
        try:
            ds = st.datasets.set_target(ds, body.target)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {**ds, "profile": st.datasets.profile(ds)}

    @app.post("/api/datasets/{ds_id}/prepare")
    def dataset_prepare(ds_id: str, recipe: Recipe, u: UserDep) -> dict:
        ds = _ds(ds_id, u)
        try:
            return st.datasets.prepare(ds, recipe)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @app.delete("/api/datasets/{ds_id}")
    def delete_dataset(ds_id: str, u: UserDep) -> dict:
        ds = _ds(ds_id, u, write=True)
        if ds["owner_id"] is None and not u.is_admin:
            raise HTTPException(403, "only the admin can delete built-in datasets")
        st.datasets.delete(ds["id"])
        st.db.audit(u.id, "dataset.delete", {"id": ds["id"]})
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
                try:
                    msg = await asyncio.wait_for(websocket.receive_json(), WS_RECHECK_SECONDS)
                except TimeoutError:
                    # A quiet socket is re-checked too, so disabling an account cuts its live view.
                    if st.accounts.get_session(websocket.cookies.get(SESSION_COOKIE)) is None:
                        break
                    continue
                if not isinstance(msg, dict):
                    continue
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
            # The browser may have closed it already (tab closed): nothing to report then.
            with contextlib.suppress(RuntimeError, WebSocketDisconnect):
                await websocket.close()

    # ------------------------------------------------------------------ static frontend
    IMMUTABLE, REVALIDATE = "public, max-age=31536000, immutable", "no-cache"
    static = settings.static_dir or (Path(__file__).resolve().parents[2] / "frontend" / "dist")
    if static.is_dir():
        root = static.resolve()

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            target = (root / path).resolve()
            if path and target.is_file() and target.is_relative_to(root):
                # Vite puts a content hash in every file under assets/, so those never change under the same name.
                immutable = path.startswith("assets/")
                return FileResponse(target, headers={"Cache-Control": IMMUTABLE if immutable else REVALIDATE})
            # The page itself must be checked on every load, or a browser keeps running last week's bundle.
            return FileResponse(root / "index.html", headers={"Cache-Control": REVALIDATE})

    return app


# ---------------------------------------------------------------------- helpers
class BodyLimit:
    """Refuses request bodies over `limit` bytes, declared or streamed, so no request can fill the server's memory
    (uvicorn has no limit of its own). Exempt paths enforce their own limit while streaming."""

    def __init__(self, app, limit: int, exempt: tuple[str, ...] = ()):
        self.app, self.limit, self.exempt = app, limit, exempt

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in self.exempt:
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.limit:
            resp = JSONResponse({"detail": "request body too large"}, status_code=413)
            return await resp(scope, receive, send)
        seen = 0

        async def limited():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.limit:
                    raise HTTPException(413, "request body too large")
            return msg

        return await self.app(scope, limited, send)


def _disk_free_gb(path: Path) -> float:
    import shutil

    return shutil.disk_usage(path).free / 2**30


def _folder_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else 0


def _user_out(u: User) -> dict:
    return {"id": u.id, "username": u.username, "role": u.role}


def _client_ip(request: Request, settings: Settings) -> str:
    host = request.client.host if request.client else "?"
    if settings.trust_proxy_headers and host in ("127.0.0.1", "::1"):
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            # The last entry is the one our proxy wrote; earlier ones come from the client and can be forged.
            return fwd.split(",")[-1].strip()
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
            st.lease.heartbeat({h.run_id for h in st.manager.active()})
            now = {"type": "availability", "guest_allowed": guest.allowed, "message": guest.message,
                   "gpu_allowed": gpu.allowed}
            if now != last:
                st.hub.broadcast(now)
                last = now
        except Exception:  # noqa: BLE001, S110 - the watcher must never die
            pass
