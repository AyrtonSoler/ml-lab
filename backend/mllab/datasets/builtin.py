"""Built-in datasets. Bundled ones come with scikit-learn; the rest are downloaded once from their official
sources (torchvision / scikit-learn verify checksums) into the cache and converted to the canonical format."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .ingest import Ingested, Limits, _save_images, _save_tabular, save_text


@dataclass(frozen=True)
class Builtin:
    key: str
    name: str
    kind: str
    task: str
    description: str
    download_mb: float = 0.0  # 0 = bundled, no network needed
    version: int = 1  # bump when a locally generated dataset changes; stale copies are rebuilt


CATALOG: dict[str, Builtin] = {b.key: b for b in [
    Builtin("iris", "Iris", "tabular", "classification",
            "150 flowers, 4 measurements, 3 species. The usual first dataset."),
    Builtin("wine", "Wine", "tabular", "classification", "178 wines, 13 chemical measurements, 3 grape cultivars."),
    Builtin("breast_cancer", "Breast cancer", "tabular", "classification",
            "569 tumors, 30 features measured from images, benign or malignant."),
    Builtin("diabetes", "Diabetes", "tabular", "regression",
            "442 patients, 10 measurements, disease progression after one year."),
    Builtin("digits", "Digits 8×8", "image", "classification",
            "1,797 handwritten digits, 8×8 pixels."),
    Builtin("california", "California housing", "tabular", "regression",
            "20,640 districts, 8 features, median house value.", 0.4),
    Builtin("mnist", "MNIST", "image", "classification", "70,000 handwritten digits, 28×28 (60k train, 10k test).",
            12),
    Builtin("fashion_mnist", "Fashion-MNIST", "image", "classification",
            "70,000 pieces of clothing, 28×28, in 10 classes.", 30),
    Builtin("cifar10", "CIFAR-10", "image", "classification",
            "60,000 color images, 32×32, in 10 classes such as planes, cats and ships.", 170),
    Builtin("clima", "Synthetic weather", "tabular", "series",
            "12 years of simulated daily temperature and rain, with a trend, seasons, a weekly cycle and noise.",
            version=2),
    Builtin("ondas", "Waves", "tabular", "series",
            "Three sine waves with different periods, plus noise. The easiest series to forecast.", version=2),
    Builtin("sumas", "Sums", "text", "text",
            "Lines like 123+45=168. Can a language model learn to add just from examples?"),
    Builtin("python_code", "Python code", "text", "text",
            "About 1.5 MB of Python's standard library, read from the local install."),
]}


def materialize(key: str, out_dir: Path, cache_dir: Path, limits: Limits) -> Ingested:
    from sklearn import datasets as skd

    out_dir.mkdir(parents=True, exist_ok=True)
    if key in ("iris", "wine", "breast_cancer", "diabetes", "california"):
        loader = {"iris": skd.load_iris, "wine": skd.load_wine, "breast_cancer": skd.load_breast_cancer,
                  "diabetes": skd.load_diabetes}.get(key)
        if loader:
            b = loader(as_frame=True)
        else:
            b = skd.fetch_california_housing(as_frame=True, data_home=str(cache_dir / "sklearn"))
        df: pd.DataFrame = b.frame.copy()
        tcol = b.target.name if hasattr(b.target, "name") and b.target.name in df.columns else "target"
        if hasattr(b, "target_names") and CATALOG[key].task == "classification":
            names = list(b.target_names)
            df[tcol] = pd.Categorical.from_codes(df[tcol].astype(int), names).astype("string")
        res = _save_tabular(df, out_dir, limits)
        res.meta["target"] = tcol
        return res

    if key in ("clima", "ondas", "sumas", "python_code"):
        return _generated(key, out_dir, limits)

    if key == "digits":
        b = skd.load_digits()
        x = (b.images * (255 / 16)).round().clip(0, 255).astype(np.uint8)[..., None]
        return _save_images(x, b.target.astype(np.int64), [str(i) for i in range(10)], None, out_dir)

    from torchvision import datasets as tvd

    root = str(cache_dir / "torchvision")
    cls = {"mnist": tvd.MNIST, "fashion_mnist": tvd.FashionMNIST, "cifar10": tvd.CIFAR10}[key]
    parts = [cls(root, train=t, download=True) for t in (True, False)]
    xs, ys = [], []
    for p in parts:
        data = p.data.numpy() if hasattr(p.data, "numpy") else np.asarray(p.data)
        xs.append(data if data.ndim == 4 else data[..., None])
        tg = p.targets
        ys.append(tg.numpy() if hasattr(tg, "numpy") else np.asarray(tg))
    x = np.concatenate(xs).astype(np.uint8)
    y = np.concatenate(ys).astype(np.int64)
    split = np.concatenate([np.zeros(len(xs[0]), np.uint8), np.ones(len(xs[1]), np.uint8)])
    return _save_images(x, y, list(parts[0].classes), split, out_dir)


def _generated(key: str, out_dir: Path, limits: Limits) -> Ingested:
    """Deterministic built-ins made locally (no download)."""
    rng = np.random.default_rng(7)
    if key == "clima":
        n = 365 * 12
        t = np.arange(n)
        year = 2 * np.pi * t / 365.25
        noise = np.zeros(n)
        for i in range(1, n):  # AR(1): a warm day tends to be followed by another
            noise[i] = 0.75 * noise[i - 1] + rng.normal(0, 1.6)
        temp = 16 + 0.0006 * t - 7.5 * np.cos(year) + 0.8 * np.sin(2 * np.pi * t / 7) + noise
        rain_p = 1 / (1 + np.exp(-(-1.2 + 1.4 * np.sin(year - 0.6))))
        rain = np.where(rng.random(n) < rain_p, rng.gamma(1.4, 6.0, n), 0.0)
        dates = pd.date_range("2014-01-01", periods=n, freq="D")
        df = pd.DataFrame({"day": t, "date": dates.strftime("%Y-%m-%d"), "temperature": temp.round(2),
                           "rain_mm": rain.round(1)})
        res = _save_tabular(df, out_dir, limits)
        res.meta["series"] = {"value": "temperature", "time": "date"}
        return res
    if key == "ondas":
        t = np.arange(6000)
        y = (np.sin(2 * np.pi * t / 50) + 0.5 * np.sin(2 * np.pi * t / 13 + 1) + 0.3 * np.sin(2 * np.pi * t / 400)
             + rng.normal(0, 0.12, len(t)))
        res = _save_tabular(pd.DataFrame({"t": t, "value": y.round(4)}), out_dir, limits)
        res.meta["series"] = {"value": "value", "time": "t"}
        return res
    if key == "sumas":
        a = rng.integers(0, 1000, 160_000)
        b = rng.integers(0, 1000, 160_000)
        return save_text("".join(f"{x}+{y}={x + y}\n" for x, y in zip(a, b, strict=True)), out_dir)
    # python_code: the local standard library, in a fixed order, ~1.5 MB
    import sysconfig

    lib = Path(sysconfig.get_paths()["stdlib"])
    parts, size = [], 0
    for f in sorted(lib.glob("*.py")):
        if f.name.startswith("_") or "test" in f.name:
            continue
        try:
            code = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if not 2_000 < len(code) < 120_000:
            continue
        parts.append(f"# ==== {f.name}\n{code}\n")
        size += len(parts[-1])
        if size > 1_500_000:
            break
    text = "".join(parts)
    vocab = {c for c, k in __import__("collections").Counter(text).items() if k >= 20}
    return save_text("".join(c if c in vocab else "?" for c in text), out_dir)
