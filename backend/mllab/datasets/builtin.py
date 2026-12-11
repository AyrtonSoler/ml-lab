"""Built-in datasets. Bundled ones come with scikit-learn; the rest are downloaded once from their official
sources (torchvision / scikit-learn verify checksums) into the cache and converted to the canonical format."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .ingest import Ingested, Limits, _save_images, _save_tabular


@dataclass(frozen=True)
class Builtin:
    key: str
    name: str
    kind: str
    task: str
    description: str
    download_mb: float = 0.0  # 0 = bundled, no network needed


CATALOG: dict[str, Builtin] = {b.key: b for b in [
    Builtin("iris", "Iris", "tabular", "classification",
            "150 flores, 4 medidas, 3 especies. El clásico para empezar."),
    Builtin("wine", "Wine", "tabular", "classification", "178 vinos, 13 análisis químicos, 3 cultivos."),
    Builtin("breast_cancer", "Breast cancer", "tabular", "classification",
            "569 tumores, 30 rasgos de imagen, benigno o maligno."),
    Builtin("diabetes", "Diabetes", "tabular", "regression", "442 pacientes, 10 variables, progresión a un año."),
    Builtin("digits", "Digits 8×8", "image", "classification", "1 797 dígitos escritos a mano de 8×8 píxeles."),
    Builtin("california", "California housing", "tabular", "regression",
            "20 640 distritos, 8 variables, valor mediano de la vivienda.", 0.4),
    Builtin("mnist", "MNIST", "image", "classification", "70 000 dígitos de 28×28 (60k entrenamiento + 10k prueba).",
            12),
    Builtin("fashion_mnist", "Fashion-MNIST", "image", "classification",
            "70 000 prendas de ropa de 28×28 en 10 clases.", 30),
    Builtin("cifar10", "CIFAR-10", "image", "classification",
            "60 000 imágenes a color de 32×32 en 10 clases (aviones, gatos, barcos…).", 170),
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
