"""Classic ML job: one algorithm from the registry, trained on a dataset with a preparation recipe, with visible
steps streamed to the UI and a full evaluation saved to the run folder (eval.json, visuals.json)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..classic import evaluate
from ..classic.algorithms import ALGORITHMS
from ..classic.ctx import Ctx
from ..classic.data import View, load, points_payload
from ..datasets.prepare import Recipe
from ..telemetry import Telemetry

INPUT = "dataset"  # the server passes the dataset folder (read-only) instead of a 2D export
SAVED_CHANNELS = ("points", "boundary", "clusters", "tree", "overlay", "embedding")


class Config(BaseModel):
    model_config = {"extra": "forbid"}

    algo: str
    params: dict[str, Any] = Field(default_factory=dict)
    dataset: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=64)
    recipe: Recipe = Field(default_factory=Recipe)
    delay_ms: int | None = Field(
        None, ge=0, le=3000, description="Pausa entre pasos visibles (None = la del algoritmo)"
    )
    max_rows: int = Field(20000, ge=100, le=200000, description="Máximo de filas a usar (muestra aleatoria)")

    @model_validator(mode="after")
    def _check(self):
        algo = ALGORITHMS.get(self.algo)
        if algo is None:
            raise ValueError(f"algoritmo desconocido: {self.algo}")
        self.params = algo.params.model_validate(self.params).model_dump()
        return self


def uses_gpu(cfg: Config) -> bool:
    algo = ALGORITHMS[cfg.algo]
    if cfg.algo == "xgboost":
        return bool(cfg.params.get("use_gpu"))
    return algo.gpu


class _Recorder:
    """Keeps the last frame of each visual channel so finished runs can be reopened later."""

    def __init__(self, tel: Telemetry):
        self.last: dict[str, dict] = {}
        self._send = tel.send
        tel.send = self.send  # type: ignore[method-assign]

    def send(self, channel: str, payload: dict) -> None:
        if channel in SAVED_CHANNELS:
            self.last[channel] = payload
        self._send(channel, payload)


def run(cfg: Config, device: str, tel: Telemetry, run_dir: Path, inputs: dict | None = None) -> dict:
    if not inputs or "dataset_dir" not in inputs:
        raise ValueError("este trabajo necesita un dataset")
    algo = ALGORITHMS[cfg.algo]
    rec = _Recorder(tel)
    recipe = cfg.recipe
    if recipe.target is None and inputs.get("meta", {}).get("target") and inputs["dataset_kind"] == "tabular":
        recipe = recipe.model_copy(update={"target": inputs["meta"]["target"]})
    seed = recipe.seed

    t0 = time.monotonic()
    tel.log(f"Cargando datos ({inputs['dataset_kind']})…")
    data = load(inputs, recipe, cfg.max_rows, seed)
    if data.task not in algo.tasks:
        need = {"classification": "clasificación", "regression": "regresión"}
        if data.task == "none":
            raise ValueError(f"{algo.name} necesita una columna objetivo: elígela en la receta")
        raise ValueError(
            f"{algo.name} no sirve para {need.get(data.task, data.task)}; admite: "
            f"{', '.join(need.get(t, t) for t in sorted(algo.tasks))}"
        )
    if data.task == "classification" and len(data.classes or []) < 2:
        raise ValueError("se necesitan al menos 2 clases")

    view = View(data.X["train"], seed)
    tel.send("points", points_payload(data, view, seed))
    params = algo.params.model_validate(cfg.params)
    delay = algo.default_delay_ms if cfg.delay_ms is None else cfg.delay_ms
    ctx = Ctx(data, view, tel, params, seed, delay, device)
    tel.log(f"{algo.name}: {len(data.X['train'])} filas de entrenamiento, {data.X['train'].shape[1]} características")

    res = algo.run(ctx)
    tel.flush()

    # ---------------------------------------------------------------- evaluation
    report: dict[str, Any]
    if algo.family == "clustering":
        report = evaluate.clustering(data, res.labels, res.extra)
    elif algo.family == "dimred":
        report = {"type": "embedding", **res.extra}
    elif data.task == "classification":
        report = evaluate.classification(data, res.predict, res.proba)
    else:
        report = evaluate.regression(data, res.predict)
    if res.model is not None and algo.family not in ("clustering", "dimred"):
        imp = evaluate.importance(res.model, data, res.importance_names or data.feature_names)
        if imp:
            report["importance"] = imp
    report.update(
        algo=cfg.algo,
        algo_name=algo.name,
        task=data.task,
        view=view.mode,
        extra=res.extra,
        rows={k: int(len(v)) for k, v in data.X.items()},
        features=data.X["train"].shape[1],
        seconds=round(time.monotonic() - t0, 3),
    )

    (run_dir / "eval.json").write_text(json.dumps(report, default=_np), encoding="utf-8")
    (run_dir / "visuals.json").write_text(json.dumps(rec.last, default=_np), encoding="utf-8")

    headline: dict[str, Any] = {"algo": cfg.algo, "seconds": report["seconds"], "dropped_messages": tel.dropped}
    split = report.get("eval_split")
    if split:
        headline["eval_split"] = split
        headline.update({k: v for k, v in report["splits"][split].items() if k in ("accuracy", "f1", "r2", "rmse")})
    for k in ("silhouette", "n_clusters", "ari"):
        if k in report:
            headline[k] = report[k]
    return headline


def _np(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)
