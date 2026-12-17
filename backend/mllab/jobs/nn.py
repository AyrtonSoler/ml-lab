"""Neural network job: a graph-defined MLP/CNN trained on a dataset with live introspection, checkpoints
(best/last state_dict, loadable with weights_only=True) and the same evaluation report as the classic models."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from ..classic import evaluate
from ..classic.ctx import Ctx
from ..classic.data import Data as ClassicData
from ..classic.data import View, points_payload
from ..datasets.prepare import Recipe
from ..nn import data as nndata
from ..nn.graph import Graph
from ..nn.train import TrainCfg, Trainer, _b64
from ..telemetry import Telemetry

INPUT = "dataset"
SAVED_CHANNELS = ("points", "boundary", "filters", "probe", "samples", "layers", "graph")
RUN_ID = r"^[a-f0-9]{8,32}$"


class Config(BaseModel):
    model_config = {"extra": "forbid"}

    graph: Graph
    dataset: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=64)
    recipe: Recipe = Field(default_factory=Recipe)
    train: TrainCfg = Field(default_factory=TrainCfg)
    max_rows: int | None = Field(None, ge=100, le=200_000, description="Max rows (empty = all)")
    seed: int = Field(0, ge=0, le=2**31 - 1)
    init_from: str | None = Field(None, pattern=RUN_ID, description="Start from another run's weights")
    gpu_priority: bool = Field(False, description="Ask Ollama to free the GPU even if there is VRAM to spare")


def uses_gpu(_cfg: Config) -> bool:
    return True


class _Recorder:
    def __init__(self, tel: Telemetry):
        self.last: dict[str, dict] = {}
        self._send = tel.send
        tel.send = self.send  # type: ignore[method-assign]

    def send(self, channel: str, payload: dict) -> None:
        if channel in SAVED_CHANNELS:
            self.last[channel] = payload
        self._send(channel, payload)


def wait_for_vram(need_mib: int, tel: Telemetry, timeout: float = 120) -> None:
    """With a GPU lease the supervisor stops Ollama within ~10 s; wait until enough memory is free."""
    from ..devices import _nvidia_smi

    end = time.monotonic() + timeout
    told = False
    while time.monotonic() < end:
        gpus = _nvidia_smi()
        if not gpus:
            return
        free = gpus[0]["memory_total_mib"] - gpus[0]["memory_used_mib"]
        if free >= need_mib:
            if told:
                tel.log(f"GPU libre: {free} MiB disponibles")
                tel.status("running")
            return
        if not told:
            tel.log(f"Waiting for Ollama to free the GPU (needs about {need_mib} MiB, {free} MiB free)…")
            tel.status("waiting-gpu")
            told = True
        tel.poll()
        time.sleep(1)
    tel.log("The GPU was not freed in time. Trying anyway")
    tel.status("running")


def run(cfg: Config, device: str, tel: Telemetry, run_dir: Path, inputs: dict | None = None) -> dict:
    if not inputs or "dataset_dir" not in inputs:
        raise ValueError("this job needs a dataset")
    rec = _Recorder(tel)
    if inputs.get("wait_vram_mib") and device == "cuda":
        wait_for_vram(int(inputs["wait_vram_mib"]), tel)

    tel.log("Loading data…")
    data = nndata.load(inputs, cfg.recipe, cfg.max_rows, cfg.seed)
    if data.task == "classification" and data.n_out < 2:
        raise ValueError("at least 2 classes are needed")
    trainer = Trainer(cfg.graph, data, cfg.train, device, tel, run_dir, cfg.seed, inputs.get("init_from"))
    tel.log(f"Network: {trainer.info['params']:,} parameters · input {data.input_shape} · "
            f"{len(data.X['train'])} training examples")
    (run_dir / "model.json").write_text(json.dumps({
        "graph": cfg.graph.model_dump(), "input_shape": list(data.input_shape), "n_out": data.n_out,
        "task": data.task, "classes": data.classes, "kind": data.kind, "mean": data.mean, "std": data.std,
        "y_mean": data.y_mean, "y_std": data.y_std, "feature_names": data.feature_names[:500],
        "target": data.target}), encoding="utf-8")
    if data.transform:  # what an exported model needs to read raw rows (bundle_runtime/preprocess.py)
        (run_dir / "preprocess.json").write_text(json.dumps(data.transform), encoding="utf-8")

    # Tabular data: decision regions / prediction map in the same 2D view as the classic models.
    cdata = ClassicData(data.task, data.classes, data.feature_names, data.X, data.y)
    frame = None
    if data.kind == "tabular":
        view = View(data.X["train"], cfg.seed)
        tel.send("points", points_payload(cdata, view, cfg.seed))
        ctx = Ctx(cdata, view, tel, None, cfg.seed, 0, device)

        def frame(step: int, final: bool) -> None:
            if not (final or tel.due("boundary", hz=6)):
                return
            trainer.model.eval()
            proba = (lambda X: trainer.predict_np(X, proba=True)) if data.task == "classification" else None
            ctx.frame(step, trainer.predict_np, proba, force=True, label=f"epoch {trainer.epoch}")
            trainer.model.train()

    summary = trainer.fit(frame)
    trainer.send_final_views()

    # ---------------------------------------------------------------- evaluation (best weights)
    trainer.model.eval()
    if data.task == "classification":
        report = evaluate.classification(cdata, trainer.predict_np, lambda X: trainer.predict_np(X, proba=True))
        if data.kind == "image":
            report["mistakes"] = _mistakes(trainer, data, report["eval_split"])
    else:
        report = evaluate.regression(cdata, trainer.predict_np)
    report.update(algo="nn", algo_name="Neural network",
                  task=data.task, rows={k: int(len(v)) for k, v in data.X.items()},
                  features=int(np.prod(data.input_shape)), params=trainer.info["params"], seconds=summary["seconds"],
                  extra=summary, architecture=trainer.info, loss=trainer.loss_name)
    (run_dir / "eval.json").write_text(json.dumps(report, default=evaluate_default), encoding="utf-8")
    (run_dir / "visuals.json").write_text(json.dumps(rec.last, default=evaluate_default), encoding="utf-8")

    headline = {"params": trainer.info["params"], **summary, "dropped_messages": tel.dropped}
    split = report.get("eval_split")
    if split:
        headline["eval_split"] = split
        headline.update({k: v for k, v in report["splits"][split].items() if k in ("accuracy", "f1", "r2", "rmse")})
    return headline


def _mistakes(trainer: Trainer, data, split: str, k: int = 24) -> dict:
    X, y = data.X[split], data.y[split]
    p = trainer.predict_np(X, proba=True)
    pred, conf = p.argmax(1), p.max(1)
    wrong = np.where(pred != y)[0]
    top = wrong[np.argsort(-conf[wrong])][:k]
    imgs = X[top].transpose(0, 2, 3, 1)
    return {"shape": list(imgs.shape[1:]), "pixels": [_b64(i) for i in imgs], "label": y[top].tolist(),
            "pred": pred[top].tolist(), "conf": np.round(conf[top], 3).tolist(), "total_wrong": int(len(wrong)),
            "total": int(len(y))}


def evaluate_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)
