"""Trains a classic run in a spawned process. Kept free of torch imports: on macOS, XGBoost/LightGBM and PyTorch
ship OpenMP runtimes that crash when loaded into one process."""

from pathlib import Path

from mllab.jobs import classic

from .test_classic import Tel


def train_run(folder: str, meta: dict, ds: str, algo: str, params: dict, run_dir: str) -> dict:
    kind = "image" if (Path(folder) / "images.npy").exists() else "tabular"
    cfg = classic.Config(algo=algo, params=params, dataset=ds, delay_ms=0)
    summary = classic.run(cfg, "cpu", Tel(), Path(run_dir), {"dataset_dir": folder, "dataset_kind": kind,
                                                            "meta": meta})
    return {"id": f"{algo}0123456789", "kind": "classic", "status": "done", "config": cfg.model_dump(),
            "summary": summary}


def lab_predictions(run_dir: str, folder: str, image: bool) -> dict:
    """The saved model's answers on the dataset's raw rows (first 200 images), read in this process."""
    import json

    import numpy as np
    import pandas as pd

    from mllab.bundle_runtime import preprocess
    from mllab.bundle_runtime.classic_model import ClassicModel

    m = ClassicModel.load(Path(run_dir) / "model")
    if image:
        X = np.load(Path(folder) / "images.npy")[:200].reshape(200, -1).astype(np.float32) / 255
    else:
        spec = json.loads((Path(run_dir) / "preprocess.json").read_text())
        X = preprocess.transform(spec, pd.read_parquet(Path(folder) / "data.parquet"))
    return {"pred": m.predict(X).tolist(), "kind": m.kind, "task": m.task, "classes": m.classes}
