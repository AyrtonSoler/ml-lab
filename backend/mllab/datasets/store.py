"""Dataset registry (SQLite) + storage (one folder per dataset) + read helpers for the UI."""

from __future__ import annotations

import base64
import json
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from ..auth import User
from ..db import Database
from . import builtin
from .ingest import Ingested, IngestError, Limits, _save_tabular, ingest_file, safe_name
from .prepare import Recipe, prepare_images, prepare_tabular
from .profile import profile_images, profile_tabular, profile_text

BUILTIN_PREFIX = "builtin-"


def _folder_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _jsonable(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    return v


class DatasetStore:
    def __init__(self, db: Database, root: Path, cache: Path, limits: Limits, quota_bytes: int):
        self.db = db
        self.quota_bytes = quota_bytes
        self.root = root
        self.cache = cache
        self.limits = limits
        self.downloads: dict[str, str] = {}  # builtin key -> "downloading" | "error: ..."
        self._lock = threading.Lock()
        self._df_cache: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ registry
    def _row(self, ds_id: str) -> dict | None:
        with self.db.connect() as c:
            r = c.execute("SELECT * FROM datasets WHERE id = ?", (ds_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["meta"] = json.loads(d["meta"])
        return d

    def get(self, user: User, ds_id: str) -> dict | None:
        """Returns the dataset only if this user may see it (built-ins: everyone; own; admin: all)."""
        d = self._row(ds_id)
        if d is None:
            return None
        if d["owner_id"] is None or user.is_admin or d["owner_id"] == user.id:
            return d
        return None

    def list(self, user: User) -> dict:
        q = ("SELECT d.*, u.username AS owner FROM datasets d LEFT JOIN users u ON u.id = d.owner_id "
             "WHERE d.owner_id IS NULL OR d.owner_id = ? OR ? "
             "ORDER BY d.owner_id IS NOT NULL, d.created_at DESC")
        with self.db.connect() as c:
            rows = [dict(r) for r in c.execute(q, (user.id, int(user.is_admin))).fetchall()]
        for r in rows:
            r["meta"] = json.loads(r["meta"])
        ready = {r["id"] for r in rows if r["owner_id"] is None}
        for r in rows:  # names and descriptions of built-ins follow the catalog, not what was stored back then
            b = builtin.CATALOG.get(r["id"].removeprefix(BUILTIN_PREFIX)) if r["owner_id"] is None else None
            if b:
                r["name"], r["meta"]["description"] = b.name, b.description
                if not b.download_mb and r["meta"].get("builtin_version", 1) != b.version:
                    self._rebuild(b.key)
        catalog = []
        for b in builtin.CATALOG.values():
            ds_id = BUILTIN_PREFIX + b.key
            status = "ready" if ds_id in ready else self.downloads.get(b.key, "available")
            catalog.append({"key": b.key, "id": ds_id, "name": b.name, "kind": b.kind, "task": b.task,
                            "description": b.description, "download_mb": b.download_mb, "status": status})
        return {"datasets": rows, "builtin": catalog, "usage_bytes": self.usage(user.id),
                "quota_bytes": None if user.is_admin else self.quota_bytes}

    def usage(self, user_id: int) -> int:
        with self.db.connect() as c:
            return int(c.execute("SELECT COALESCE(SUM(size_bytes), 0) FROM datasets WHERE owner_id = ?",
                                 (user_id,)).fetchone()[0])

    def _register(self, ds_id: str, owner_id: int | None, name: str, source: str, res: Ingested, folder: Path,
                  extra_meta: dict | None = None) -> dict:
        meta = {**res.meta, **(extra_meta or {})}
        # Profile once at creation; it is what the UI shows first.
        if res.kind == "tabular":
            prof = profile_tabular(pd.read_parquet(folder / "data.parquet"), meta.get("target"))
        elif res.kind == "text":
            prof = profile_text(folder)
        else:
            prof = profile_images(folder, meta)
        (folder / "profile.json").write_text(json.dumps(prof), encoding="utf-8")
        size = _folder_size(folder)
        with self.db.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO datasets (id, owner_id, name, kind, source, rows, cols, size_bytes, meta, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ds_id, owner_id, name, res.kind, source, res.rows, res.cols, size, json.dumps(meta), time.time()))
        return self._row(ds_id)

    def _new_folder(self) -> tuple[str, Path]:
        ds_id = uuid.uuid4().hex[:12]
        return ds_id, self.root / ds_id

    # ------------------------------------------------------------------ creation
    def create_from_upload(self, user: User, tmp: Path, filename: str, name: str | None,
                           as_text: bool = False) -> dict:
        ds_id, folder = self._new_folder()
        try:
            res = ingest_file(tmp, filename, folder, self.limits, as_text)
            size = _folder_size(folder)
            if not user.is_admin and self.usage(user.id) + size > self.quota_bytes:
                raise IngestError("this would go over your dataset storage. Delete one first")
            return self._register(ds_id, user.id, safe_name(name or Path(filename).stem), "upload", res, folder,
                                  {"original_file": safe_name(filename)})
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def create_from_frame(self, user: User, df: pd.DataFrame, name: str, source: str, target: str | None) -> dict:
        ds_id, folder = self._new_folder()
        try:
            res = _save_tabular(df, folder, self.limits)
            if target:
                res.meta["target"] = target
            return self._register(ds_id, user.id, safe_name(name), source, res, folder)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def materialize_builtin(self, key: str) -> None:
        """Runs in a background thread; progress is visible through list()."""
        b = builtin.CATALOG[key]
        ds_id = BUILTIN_PREFIX + key
        folder = self.root / ds_id
        try:
            shutil.rmtree(folder, ignore_errors=True)
            res = builtin.materialize(key, folder, self.cache, self.limits)
            self._register(ds_id, None, b.name, "builtin", res, folder,
                           {"description": b.description, "builtin_version": b.version})
            self.downloads.pop(key, None)
        except Exception as e:  # noqa: BLE001
            shutil.rmtree(folder, ignore_errors=True)
            self.downloads[key] = f"error: {type(e).__name__}: {str(e)[:160]}"

    def _rebuild(self, key: str) -> None:
        """Regenerate a local built-in whose generator changed (cheap: no download)."""
        with self._lock:
            if self.downloads.get(key) == "downloading":
                return
            self.downloads[key] = "downloading"
        threading.Thread(target=self.materialize_builtin, args=(key,), name=f"ds-{key}", daemon=True).start()

    def start_builtin(self, key: str) -> str:
        with self._lock:
            if self._row(BUILTIN_PREFIX + key):
                return "ready"
            if self.downloads.get(key) == "downloading":
                return "downloading"
            self.downloads[key] = "downloading"
        threading.Thread(target=self.materialize_builtin, args=(key,), name=f"ds-{key}", daemon=True).start()
        return "downloading"

    def delete(self, ds_id: str) -> None:
        with self.db.connect() as c:
            c.execute("DELETE FROM datasets WHERE id = ?", (ds_id,))
        self._df_cache.pop(ds_id, None)
        shutil.rmtree(self.root / ds_id, ignore_errors=True)

    def set_target(self, ds: dict, target: str | None) -> dict:
        df = self.frame(ds)
        if target is not None and target not in df.columns:
            raise ValueError("no such column")
        meta = {**ds["meta"], "target": target}
        prof = profile_tabular(df, target)
        (self.root / ds["id"] / "profile.json").write_text(json.dumps(prof), encoding="utf-8")
        with self.db.connect() as c:
            c.execute("UPDATE datasets SET meta = ? WHERE id = ?", (json.dumps(meta), ds["id"]))
        return self._row(ds["id"])

    # ------------------------------------------------------------------ reading
    def folder(self, ds: dict) -> Path:
        return self.root / ds["id"]

    def frame(self, ds: dict) -> pd.DataFrame:
        df = self._df_cache.get(ds["id"])
        if df is None:
            df = pd.read_parquet(self.folder(ds) / "data.parquet")
            if len(self._df_cache) > 8:
                self._df_cache.pop(next(iter(self._df_cache)))
            self._df_cache[ds["id"]] = df
        return df

    def profile(self, ds: dict) -> dict:
        return json.loads((self.folder(ds) / "profile.json").read_text(encoding="utf-8"))

    def rows(self, ds: dict, offset: int, limit: int, sort: str | None = None, desc: bool = False) -> dict:
        df = self.frame(ds)
        if sort and sort in df.columns:
            df = df.sort_values(sort, ascending=not desc, kind="stable")
        page = df.iloc[offset: offset + limit]
        return {"total": int(len(df)), "offset": offset, "columns": list(df.columns),
                "rows": [[_jsonable(v) for v in row] for row in page.itertuples(index=False, name=None)]}

    def scatter(self, ds: dict, x: str, y: str, color: str | None, max_points: int) -> dict:
        df = self.frame(ds)
        for c in (x, y, color):
            if c and c not in df.columns:
                raise ValueError(f"no such column: {c}")
        cols = [x, y] + ([color] if color else [])
        sub = df[cols].dropna(subset=[x, y])
        if len(sub) > max_points:
            sub = sub.sample(max_points, random_state=0)
        out = {"x": [_jsonable(v) for v in pd.to_numeric(sub[x], errors="coerce")],
               "y": [_jsonable(v) for v in pd.to_numeric(sub[y], errors="coerce")], "total": int(len(df))}
        if color:
            cs = sub[color]
            if pd.api.types.is_numeric_dtype(cs) and cs.nunique() > 12:
                out["color"] = {"kind": "continuous", "values": [_jsonable(v) for v in cs]}
            else:
                cats = pd.Categorical(cs.astype("string"))
                out["color"] = {"kind": "categorical", "categories": [str(c) for c in cats.categories],
                                "values": cats.codes.tolist()}
        return out

    def images(self, ds: dict, offset: int, limit: int, label: int | None) -> dict:
        folder = self.folder(ds)
        x = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
        y = np.load(folder / "labels.npy", allow_pickle=False)
        idx = np.arange(len(y)) if label is None else np.where(y == label)[0]
        sel = idx[offset: offset + limit]
        return {"total": int(len(idx)), "offset": offset, "shape": list(x.shape[1:]),
                "items": [{"index": int(i), "label": int(y[i]),
                           "pixels": base64.b64encode(np.ascontiguousarray(x[i]).tobytes()).decode()} for i in sel]}

    def text(self, ds: dict, offset: int, limit: int) -> dict:
        text = (self.folder(ds) / "text.txt").read_text(encoding="utf-8")
        return {"total": len(text), "offset": offset, "text": text[offset: offset + limit]}

    def prepare(self, ds: dict, recipe: Recipe) -> dict:
        if ds["kind"] == "text":
            raise ValueError("text datasets are not prepared. The sequence model reads them as they are")
        if ds["kind"] == "tabular":
            return prepare_tabular(self.frame(ds), recipe).summary
        return prepare_images(self.folder(ds), ds["meta"], recipe)

    def xy2d(self, ds: dict) -> tuple[np.ndarray, np.ndarray, int]:
        """Two numeric features + class labels, for 2D playground jobs."""
        df = self.frame(ds)
        target = ds["meta"].get("target")
        feats = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
        if not target or len(feats) < 2:
            raise ValueError("this needs a dataset with 2 numeric columns and a target column")
        sub = df[[feats[0], feats[1], target]].dropna()
        cats = pd.Categorical(sub[target].astype("string"))
        if len(cats.categories) > 5:
            raise ValueError("the 2D playground handles up to 5 classes")
        x = sub[[feats[0], feats[1]]].to_numpy(np.float32)
        x = x - x.mean(axis=0)
        x = x / (np.abs(x).max() or 1)
        return x, cats.codes.astype(np.int64), len(cats.categories)
