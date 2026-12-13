"""Turns untrusted uploads into the lab's canonical on-disk formats.

Canonical formats (never pickle):
  tabular -> data.parquet
  image   -> images.npy (uint8, N×H×W×C) + labels.npy (int64) [+ split.npy (uint8: 0 train, 1 test)]

Accepted uploads: .csv/.tsv/.txt (delimited text), .parquet, .npz (allow_pickle=False), .zip of images in one
folder per class. Everything is parsed fully before being accepted; anything else is rejected.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

ALLOWED_EXT = {".csv", ".tsv", ".txt", ".parquet", ".npz", ".zip"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
NAME_RE = re.compile(r"[^\w .()-]+", re.UNICODE)


class IngestError(ValueError):
    """The upload is not acceptable; the message is safe to show to the user."""


@dataclass
class Limits:
    max_columns: int = 2000
    image_max_side: int = 64
    zip_max_files: int = 60_000
    zip_max_uncompressed: int = 2048 * 2**20


@dataclass
class Ingested:
    kind: str  # tabular | image | text
    rows: int
    cols: int
    meta: dict = field(default_factory=dict)


def safe_name(name: str, fallback: str = "dataset") -> str:
    stem = PurePosixPath(name.replace("\\", "/")).name
    stem = NAME_RE.sub("_", stem).strip(" ._")[:80]
    return stem or fallback


TEXT_MAX_CHARS = 20_000_000
TEXT_MAX_VOCAB = 1000


def save_text(text: str, out_dir: Path) -> Ingested:
    """Plain text for character-level language models: one file, newlines normalized."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if len(text) < 1000:
        raise IngestError("the text is too short (at least 1,000 characters)")
    if len(text) > TEXT_MAX_CHARS:
        raise IngestError(f"the text is too long (at most {TEXT_MAX_CHARS:,} characters)")
    vocab = sorted(set(text))
    if len(vocab) > TEXT_MAX_VOCAB:
        raise IngestError(f"demasiados caracteres distintos ({len(vocab)} > {TEXT_MAX_VOCAB})")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "text.txt").write_text(text, encoding="utf-8", newline="\n")
    return Ingested("text", text.count("\n") + 1, len(vocab), {"chars": len(text), "vocab": len(vocab)})


def ingest_text(src: Path, out_dir: Path) -> Ingested:
    if src.stat().st_size > TEXT_MAX_CHARS * 4:
        raise IngestError("the text file is too large")
    try:
        text = src.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise IngestError("the text must be UTF-8") from None
    return save_text(text, out_dir)


def ingest_file(src: Path, original_name: str, out_dir: Path, limits: Limits, as_text: bool = False) -> Ingested:
    ext = Path(original_name).suffix.lower()
    if as_text:
        if ext not in (".txt", ".md", ".csv", ".tsv", ".py", ".json"):
            raise IngestError("text uploads can be .txt, .md, .py, .json, .csv or .tsv")
        return ingest_text(src, out_dir)
    if ext not in ALLOWED_EXT:
        raise IngestError(
            f"file type not allowed ({ext or 'no extension'}). Use CSV, TSV, Parquet, NPZ or a ZIP of images")
    out_dir.mkdir(parents=True, exist_ok=True)
    if ext in (".csv", ".tsv", ".txt"):
        return _save_tabular(_read_delimited(src, ext), out_dir, limits)
    if ext == ".parquet":
        _check_magic(src, b"PAR1", "Parquet")
        _check_parquet_size(src, limits)
        try:
            df = pd.read_parquet(src)
        except Exception as e:  # noqa: BLE001
            raise IngestError(f"invalid Parquet file: {type(e).__name__}") from None
        return _save_tabular(df, out_dir, limits)
    if ext == ".npz":
        _check_magic(src, b"PK", "NPZ")
        return _ingest_npz(src, out_dir, limits)
    _check_magic(src, b"PK", "ZIP")
    return _ingest_image_zip(src, out_dir, limits)


# ---------------------------------------------------------------------- tabular
def _check_magic(src: Path, magic: bytes, what: str) -> None:
    with open(src, "rb") as f:
        if f.read(len(magic)) != magic:
            raise IngestError(f"the file is not a valid {what}")


def _read_delimited(src: Path, ext: str) -> pd.DataFrame:
    raw = src.read_bytes()[: 1 << 16]
    if b"\x00" in raw:
        raise IngestError("the file looks binary, not like delimited text")
    encoding = "utf-8"
    try:
        sample = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        encoding = "latin-1"
        sample = raw.decode("latin-1")
    if ext == ".tsv":
        sep = "\t"
    else:
        try:
            sep = csv.Sniffer().sniff("\n".join(sample.splitlines()[:50]), delimiters=",;\t|").delimiter
        except csv.Error:
            sep = ","
    try:
        return pd.read_csv(src, sep=sep, encoding="utf-8-sig" if encoding == "utf-8" else encoding,
                           engine="c", low_memory=False, on_bad_lines="error")
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"could not read the delimited text: {str(e)[:200]}") from None


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    seen: dict[str, int] = {}
    cols = []
    for i, c in enumerate(df.columns):
        name = str(c).strip()[:64] or f"col_{i}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    df.columns = cols
    return df


def _save_tabular(df: pd.DataFrame, out_dir: Path, limits: Limits) -> Ingested:
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise IngestError("the dataset is empty")
    if df.shape[1] > limits.max_columns:
        raise IngestError(f"demasiadas columnas ({df.shape[1]} > {limits.max_columns})")
    df = _clean_columns(df)
    # Object columns that are fully numeric-looking become numbers; the rest stay text (categorical).
    for c in df.columns:
        if df[c].dtype == object:
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().sum() == df[c].notna().sum():
                df[c] = conv
            else:
                df[c] = df[c].astype("string")
    df = df.reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "data.parquet", index=False)
    return Ingested("tabular", int(df.shape[0]), int(df.shape[1]), {"target": guess_target(df)})


def guess_target(df: pd.DataFrame) -> str | None:
    for name in ("target", "label", "labels", "class", "y", "species", "clase", "etiqueta", "objetivo"):
        for c in df.columns:
            if c.lower() == name:
                return c
    return df.columns[-1] if df.shape[1] > 1 else None


# ---------------------------------------------------------------------- size checks before decoding
# Parquet and NPZ are compressed: a small upload can declare gigabytes of data. These read only the headers and
# refuse anything that would expand past the uncompressed limit, before a single array is allocated.
def _check_parquet_size(src: Path, limits: Limits) -> None:
    import pyarrow.parquet as pq

    try:
        md = pq.ParquetFile(src).metadata
    except Exception:  # noqa: BLE001
        raise IngestError("invalid Parquet file") from None
    if md.num_columns > limits.max_columns:
        raise IngestError(f"demasiadas columnas ({md.num_columns} > {limits.max_columns})")
    declared = sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
    # 16 bytes per cell bounds the in-memory size even if the declared byte size is a lie.
    if declared > limits.zip_max_uncompressed or md.num_rows * md.num_columns * 16 > limits.zip_max_uncompressed:
        raise IngestError("the Parquet file is too large once decompressed")


def _check_npz_size(src: Path, limits: Limits) -> None:
    try:
        with zipfile.ZipFile(src) as zf:
            members = zf.infolist()
            if len(members) > 64:
                raise IngestError("the NPZ has too many arrays")
            total = 0
            for m in members:
                if not m.filename.endswith(".npy"):
                    continue
                with zf.open(m) as f:
                    read = {(1, 0): np.lib.format.read_array_header_1_0,
                            (2, 0): np.lib.format.read_array_header_2_0}.get(np.lib.format.read_magic(f))
                    if read is None:
                        raise IngestError("unsupported NPZ array format")
                    shape, _fortran, dtype = read(f)
                total += int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            if total > limits.zip_max_uncompressed or sum(m.file_size for m in members) > limits.zip_max_uncompressed:
                raise IngestError("the NPZ is too large once decompressed")
    except IngestError:
        raise
    except Exception:  # noqa: BLE001
        raise IngestError("invalid NPZ file") from None


# ---------------------------------------------------------------------- npz
def _ingest_npz(src: Path, out_dir: Path, limits: Limits) -> Ingested:
    _check_npz_size(src, limits)
    try:
        with np.load(src, allow_pickle=False) as z:
            keys = set(z.files)
            xk = next((k for k in ("X", "x", "images", "data", "features") if k in keys), None)
            yk = next((k for k in ("y", "labels", "label", "target", "targets") if k in keys), None)
            if xk is None:
                raise IngestError("the NPZ needs an array named X (or images, data or features)")
            x = z[xk]
            y = z[yk] if yk else None
    except IngestError:
        raise
    except ValueError as e:
        raise IngestError("the NPZ contains Python objects (pickle). Only numeric arrays are accepted") from e
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"invalid NPZ file: {type(e).__name__}") from None
    if x.dtype == object or (y is not None and y.dtype == object):
        raise IngestError("only numeric arrays are accepted")
    if y is not None and len(y) != len(x):
        raise IngestError(f"X has {len(x)} rows but y has {len(y)}")

    if x.ndim == 2:
        df = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
        if y is not None:
            df["target"] = y
        return _save_tabular(df, out_dir, limits)
    if x.ndim in (3, 4):
        if x.ndim == 3:
            x = x[..., None]
        if x.shape[-1] not in (1, 3) and x.shape[1] in (1, 3):  # N,C,H,W -> N,H,W,C
            x = np.moveaxis(x, 1, -1)
        if x.shape[-1] not in (1, 3):
            raise IngestError("images must have 1 or 3 channels")
        if x.dtype != np.uint8:
            lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
            x = ((x - lo) / ((hi - lo) or 1) * 255).round().astype(np.uint8)
        labels = (y if y is not None else np.zeros(len(x))).astype(np.int64)
        return _save_images(x, labels, None, None, out_dir)
    raise IngestError(f"unsupported shape for X: {x.shape}")


# ---------------------------------------------------------------------- images
def _save_images(x: np.ndarray, y: np.ndarray, classes: list[str] | None, split: np.ndarray | None,
                 out_dir: Path) -> Ingested:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "images.npy", np.ascontiguousarray(x), allow_pickle=False)
    np.save(out_dir / "labels.npy", y.astype(np.int64), allow_pickle=False)
    if split is not None:
        np.save(out_dir / "split.npy", split.astype(np.uint8), allow_pickle=False)
    n_cls = int(y.max()) + 1 if len(y) else 0
    meta = {"shape": list(x.shape[1:]), "classes": classes or [str(i) for i in range(n_cls)],
            "predefined_split": split is not None}
    return Ingested("image", int(x.shape[0]), int(np.prod(x.shape[1:])), meta)


def _ingest_image_zip(src: Path, out_dir: Path, limits: Limits) -> Ingested:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 50_000_000  # refuse decompression bombs
    try:
        zf = zipfile.ZipFile(src)
    except zipfile.BadZipFile:
        raise IngestError("invalid ZIP file") from None
    with zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if len(members) > limits.zip_max_files:
            raise IngestError(f"the ZIP has too many files ({len(members)} > {limits.zip_max_files})")
        if sum(m.file_size for m in members) > limits.zip_max_uncompressed:
            raise IngestError("the ZIP is too large once extracted")
        items: list[tuple[str, zipfile.ZipInfo]] = []
        for m in members:
            # Paths are only used as labels; nothing is ever extracted to disk.
            parts = [p for p in PurePosixPath(m.filename.replace("\\", "/")).parts if p not in ("", ".", "..")]
            if any(p.startswith(("__MACOSX", ".")) for p in parts):
                continue
            if PurePosixPath(parts[-1]).suffix.lower() not in IMAGE_EXT or len(parts) < 2:
                continue
            items.append((safe_name(parts[-2], "sin_clase"), m))
        if not items:
            raise IngestError("no images found. The ZIP needs one folder per class with the images inside")
        classes = sorted({c for c, _ in items})
        index = {c: i for i, c in enumerate(classes)}

        # Mode/size decided by the first image: grayscale stays 1 channel, anything else becomes RGB.
        side = limits.image_max_side
        first = Image.open(io.BytesIO(zf.read(items[0][1])))
        mode = "L" if first.mode in ("L", "1", "I;16", "I") else "RGB"
        w, h = first.size
        scale = min(1.0, side / max(w, h))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))

        xs = np.empty((len(items), size[1], size[0], 1 if mode == "L" else 3), dtype=np.uint8)
        ys = np.empty(len(items), dtype=np.int64)
        for i, (cls, m) in enumerate(items):
            try:
                with Image.open(io.BytesIO(zf.read(m))) as im:
                    im = im.convert(mode).resize(size, Image.Resampling.BILINEAR)
                    arr = np.asarray(im, dtype=np.uint8)
            except Exception as e:  # noqa: BLE001
                raise IngestError(f"imagen ilegible: {safe_name(m.filename)} ({type(e).__name__})") from None
            xs[i] = arr[..., None] if mode == "L" else arr
            ys[i] = index[cls]
    return _save_images(xs, ys, classes, None, out_dir)
