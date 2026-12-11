"""Hyperparameter search for a network (Optuna, TPE sampler + median pruning).

Every trial trains the same architecture with sampled settings for a few epochs on the train split and is scored by
its best validation loss; bad trials are cut early by comparing their per-epoch curve with the median of earlier
trials. The dataset is loaded once. Trials stream nothing but their results, so a search costs about the same as
training its trials back to back.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..datasets.prepare import Recipe
from ..nn import data as nndata
from ..nn.graph import Activation, Graph, GraphError, infer
from ..nn.train import TrainCfg, Trainer
from ..telemetry import Telemetry

INPUT = "dataset"
Optimizer = Literal["sgd", "momentum", "adam", "adamw", "rmsprop"]


class Space(BaseModel):
    model_config = {"extra": "forbid"}

    lr: bool = Field(True, description="Learning rate (escala log)")
    lr_min: float = Field(1e-4, gt=0, le=1)
    lr_max: float = Field(3e-2, gt=0, le=1)
    weight_decay: bool = Field(False, description="Weight decay (1e-6 a 1e-2)")
    dropout: bool = Field(False, description="Probabilidad de todas las capas Dropout (0 a 0.6)")
    width: bool = Field(False, description="Ancho: multiplica neuronas y filtros (×0.5 a ×2)")
    optimizers: list[Optimizer] = Field(default_factory=list, max_length=5, description="Optimizadores a probar")
    batch_sizes: list[int] = Field(default_factory=list, max_length=6, description="Tamaños de lote a probar")
    activations: list[Activation] = Field(default_factory=list, max_length=8, description="Activaciones a probar")

    @model_validator(mode="after")
    def _check(self):
        if self.lr and self.lr_min >= self.lr_max:
            raise ValueError("lr_min debe ser menor que lr_max")
        if any(not 1 <= b <= 4096 for b in self.batch_sizes):
            raise ValueError("los tamaños de lote van de 1 a 4096")
        if not (self.lr or self.weight_decay or self.dropout or self.width or len(self.optimizers) > 1
                or len(self.batch_sizes) > 1 or len(self.activations) > 1):
            raise ValueError("elige al menos un hiperparámetro para buscar")
        return self


class Config(BaseModel):
    model_config = {"extra": "forbid"}

    graph: Graph
    dataset: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=64)
    recipe: Recipe = Field(default_factory=Recipe)
    train: TrainCfg = Field(default_factory=TrainCfg)
    space: Space = Field(default_factory=Space)
    n_trials: int = Field(20, ge=2, le=200, description="Número de pruebas")
    trial_epochs: int = Field(8, ge=1, le=100, description="Épocas por prueba")
    pruning: bool = Field(True, description="Cortar pruebas malas antes de terminar")
    max_rows: int | None = Field(None, ge=100, le=200_000)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    gpu_priority: bool = False


def uses_gpu(_cfg: Config) -> bool:
    return True


class _QuietTel:
    """What a trial's Trainer sees: commands (pause/stop) still work, but nothing is streamed or recorded."""

    def __init__(self, parent: Telemetry):
        self._p = parent
        self.params: dict = {}
        self.on_pause = None

    def poll(self) -> None:
        self._p.poll()

    def due(self, _channel: str, hz: float) -> bool:  # noqa: ARG002
        return False

    def status(self, *_a, **_k) -> None: ...
    def log(self, *_a, **_k) -> None: ...
    def metric(self, *_a, **_k) -> None: ...
    def send(self, *_a, **_k) -> None: ...
    def flush(self) -> None: ...


def apply(graph: dict, train: dict, params: dict) -> tuple[dict, dict]:
    """Sampled values -> (graph, train settings). Pure function, also used by the UI's "apply best"."""
    g = json.loads(json.dumps(graph))
    t = dict(train)
    for k in ("lr", "weight_decay", "optimizer", "batch_size"):
        if k in params:
            t[k] = params[k]

    def walk(layers: list[dict]) -> None:
        for layer in layers:
            if "width" in params and layer["type"] == "dense":
                layer["units"] = max(1, round(layer["units"] * params["width"]))
            if "width" in params and layer["type"] == "conv":
                layer["filters"] = max(1, round(layer["filters"] * params["width"]))
            if "dropout" in params and layer["type"] == "dropout":
                layer["p"] = round(params["dropout"], 3)
            if "activation" in params and layer.get("activation") not in (None, "none"):
                layer["activation"] = params["activation"]
            if layer["type"] == "residual":
                walk(layer["layers"])

    walk(g["layers"])
    return g, t


def _suggest(trial, space: Space) -> dict:
    p: dict = {}
    if space.lr:
        p["lr"] = trial.suggest_float("lr", space.lr_min, space.lr_max, log=True)
    if space.weight_decay:
        p["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    if space.dropout:
        p["dropout"] = trial.suggest_float("dropout", 0.0, 0.6)
    if space.width:
        p["width"] = trial.suggest_categorical("width", [0.5, 1.0, 1.5, 2.0])
    if len(space.optimizers) > 1:
        p["optimizer"] = trial.suggest_categorical("optimizer", list(dict.fromkeys(space.optimizers)))
    if len(space.batch_sizes) > 1:
        p["batch_size"] = trial.suggest_categorical("batch_size", sorted(set(space.batch_sizes)))
    if len(space.activations) > 1:
        p["activation"] = trial.suggest_categorical("activation", list(dict.fromkeys(space.activations)))
    return p


def run(cfg: Config, device: str, tel: Telemetry, run_dir: Path, inputs: dict | None = None) -> dict:
    import optuna

    from .nn import wait_for_vram

    if not inputs or "dataset_dir" not in inputs:
        raise ValueError("este trabajo necesita un dataset")
    if inputs.get("wait_vram_mib") and device == "cuda":
        wait_for_vram(int(inputs["wait_vram_mib"]), tel)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    tel.log("Cargando datos…")
    data = nndata.load(inputs, cfg.recipe, cfg.max_rows, cfg.seed)
    if "val" not in data.X:
        raise ValueError("la búsqueda necesita un split de validación (sube la fracción de validación)")
    tel.status("running", device=device)
    base_graph, base_train = cfg.graph.model_dump(), {**cfg.train.model_dump(), "epochs": cfg.trial_epochs,
                                                      "early_stopping": 0}
    quiet = _QuietTel(tel)
    records: list[dict] = []
    metric_name = "val_acc" if data.task == "classification" else "val_r2"
    t0 = time.monotonic()

    def objective(trial) -> float:
        tel.poll()
        params = _suggest(trial, cfg.space)
        g, t = apply(base_graph, base_train, params)
        rec = {"n": trial.number + 1, "params": params, "state": "running", "curve": [], "value": None,
               metric_name: None}
        records.append(rec)
        try:
            graph = Graph.model_validate(g)
            infer(graph, data.input_shape, data.n_out)
        except (GraphError, ValueError) as e:
            rec["state"] = "invalid"
            rec["error"] = str(e)
            raise optuna.TrialPruned from None
        trainer = Trainer(graph, data, TrainCfg.model_validate(t), device, quiet, None, cfg.seed + trial.number)
        best_metric = {"v": -math.inf}

        def on_epoch(epoch: int, ev: dict) -> bool:
            loss = ev["val_loss"]
            rec["curve"].append(round(loss, 5) if math.isfinite(loss) else None)
            best_metric["v"] = max(best_metric["v"], ev.get(metric_name, -math.inf))
            _publish(running=True)
            if not math.isfinite(loss):
                rec["state"] = "diverged"
                return True
            trial.report(loss, epoch)
            if cfg.pruning and trial.should_prune():
                rec["state"] = "pruned"
                return True
            return False

        trainer.fit(None, on_epoch)
        value = trainer.best["val_loss"]
        rec["value"] = round(value, 5) if math.isfinite(value) else None
        rec[metric_name] = round(best_metric["v"], 5) if math.isfinite(best_metric["v"]) else None
        rec["params_count"] = trainer.info["params"]
        del trainer
        _free(device)
        if rec["state"] == "pruned":
            raise optuna.TrialPruned
        if rec["state"] == "diverged" or rec["value"] is None:
            rec["state"] = "diverged"
            raise optuna.TrialPruned
        rec["state"] = "complete"
        return value

    def _publish(running: bool = False) -> None:
        done = [r for r in records if r["state"] == "complete"]
        best = min(done, key=lambda r: r["value"]) if done else None
        if not running:
            last = records[-1]
            vals = {"trial_val_loss": last["value"], "best_val_loss": best["value"] if best else None,
                    f"trial_{metric_name}": last.get(metric_name)}
            tel.metric(last["n"], **{k: v for k, v in vals.items() if v is not None})
        if running and not tel.due("trials", hz=2):
            return
        tel.send("trials", {"trials": records[-200:], "best": best["n"] if best else None, "metric": metric_name,
                            "n_trials": cfg.n_trials, "epochs": cfg.trial_epochs})

    def after_trial(_study, _trial) -> None:
        _publish()
        tel.flush()

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.seed, n_startup_trials=min(5, cfg.n_trials)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=max(1, cfg.trial_epochs // 4)))
    study.optimize(objective, n_trials=cfg.n_trials, callbacks=[after_trial], catch=())

    done = [r for r in records if r["state"] == "complete"]
    if not done:
        raise ValueError("ninguna prueba terminó: revisa los rangos (¿learning rate demasiado alto?)")
    best = min(done, key=lambda r: r["value"])
    importances: dict = {}
    if len(done) >= 4 and len(best["params"]) > 1:
        try:
            importances = {k: round(v, 4) for k, v in optuna.importance.get_param_importances(study).items()}
        except Exception:  # noqa: BLE001 - optional extra; a degenerate study must not fail the job
            importances = {}
    best_graph, best_train = apply(base_graph, cfg.train.model_dump(), best["params"])
    report = {"type": "search", "trials": records, "best": best, "importances": importances, "metric": metric_name,
              "best_graph": best_graph, "best_train": best_train, "seconds": round(time.monotonic() - t0, 1),
              "task": data.task}
    (run_dir / "eval.json").write_text(json.dumps(report), encoding="utf-8")
    tel.send("trials", {"trials": records[-200:], "best": best["n"], "metric": metric_name, "n_trials": cfg.n_trials,
                        "epochs": cfg.trial_epochs, "importances": importances})
    states = [r["state"] for r in records]
    out = {"best_val_loss": best["value"], "best_trial": best["n"], "complete": states.count("complete"),
           "pruned": states.count("pruned"), "best_params": best["params"]}
    if best.get(metric_name) is not None:
        out["accuracy" if metric_name == "val_acc" else "r2"] = best[metric_name]
    return out


def _free(device: str) -> None:
    import gc

    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()
