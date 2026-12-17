"""Sequence job: character language models, time-series forecasting and row-by-row image classification with
RNN / LSTM / GRU / Transformer. See mllab.nn.seq."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from ..nn import seq as S
from ..telemetry import Telemetry

INPUT = "dataset"
SAVED_CHANNELS = ("hidden", "attention", "forecast", "generate", "embedding")
MODES = {"text": "text", "tabular": "forecast", "image": "rows"}


class Config(BaseModel):
    model_config = {"extra": "forbid"}

    dataset: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=64)
    column: str | None = Field(None, max_length=200, description="Column to forecast (time series)")
    window: int = Field(64, ge=4, le=512, description="Window: characters or time steps of context")
    model: S.SeqModel = Field(default_factory=S.SeqModel)
    train: S.SeqTrain = Field(default_factory=S.SeqTrain)
    max_rows: int | None = Field(None, ge=100, le=200_000, description="Max rows or images")
    seed: int = Field(0, ge=0, le=2**31 - 1)
    init_from: str | None = Field(None, pattern=r"^[a-f0-9]{8,32}$")
    gpu_priority: bool = False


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


def run(cfg: Config, device: str, tel: Telemetry, run_dir: Path, inputs: dict | None = None) -> dict:
    from .nn import wait_for_vram

    if not inputs or "dataset_dir" not in inputs:
        raise ValueError("this job needs a dataset")
    mode = MODES[inputs["dataset_kind"]]
    rec = _Recorder(tel)
    if inputs.get("wait_vram_mib") and device == "cuda":
        wait_for_vram(int(inputs["wait_vram_mib"]), tel)
    tel.log("Loading data…")
    d = S.load(inputs, mode, cfg.column, cfg.max_rows, cfg.seed, device)
    if mode == "forecast" and d.split_idx["val"][1] - d.split_idx["val"][0] < 10:
        raise ValueError("the series is too short to validate on")
    if mode == "forecast" and d.split_idx["train"][1] <= cfg.window + 1:
        raise ValueError(f"the window ({cfg.window}) is longer than the training part of the series")
    tr = S.SeqTrainer(cfg.model, cfg.train, d, cfg.window, device, tel, run_dir, cfg.seed, inputs.get("init_from"))
    what = {"text": f"{len(d.vocab)} distinct characters", "forecast": f"column {getattr(d, 'column', '')}",
            "rows": f"images read row by row ({tr.block} steps of {d.n_in} values)"}[mode]
    tel.log(f"{cfg.model.arch.upper()}: {tr.params:,} parameters · {what}")
    (run_dir / "model.json").write_text(json.dumps({
        "mode": mode, "model": cfg.model.model_dump(), "block": tr.block, "n_in": d.n_in, "n_out": d.n_out,
        "vocab": d.vocab, "classes": d.classes, "mean": d.mean, "std": d.std, "column": getattr(d, "column", None),
        "img_shape": list(getattr(d, "img_shape", ())) or None}), encoding="utf-8")

    summary = tr.fit()

    report: dict = {"type": mode, "arch": cfg.model.arch, "params": tr.params, "seconds": summary["seconds"],
                    "extra": summary}
    if mode == "text":
        splits = {}
        for split in ("train", "val"):
            ev = tr.evaluate(split)
            loss = ev[f"{split}_loss"]
            splits[split] = {"loss": round(loss, 4), "bpc": round(loss / math.log(2), 4),
                             "perplexity": round(math.exp(min(loss, 50)), 3)}
        report.update(splits=splits, unigram_bits=round(d.unigram_bits, 4), vocab=len(d.vocab),
                      chars={k: int(len(v)) for k, v in d.tensors.items()})
        prompt = "".join(tr.probe_input()[1][:32])
        report["sample"] = tr.generate(prompt, 500, temperature=0.8)
        headline = {"val_bpc": splits["val"]["bpc"]}
    elif mode == "forecast":
        splits = {}
        tr.model.eval()
        for split in ("val", "test"):
            j, p = tr.forecast_points(split)
            if not len(j):
                continue
            y = (d.y[j] * d.std + d.mean).cpu().numpy()
            pr = (p * d.std + d.mean).cpu().numpy()
            naive = (d.y[j - 1] * d.std + d.mean).cpu().numpy()  # "tomorrow = today"
            ss = float(((y - y.mean()) ** 2).sum()) or 1.0
            splits[split] = {"rmse": round(float(np.sqrt(((pr - y) ** 2).mean())), 4),
                             "mae": round(float(np.abs(pr - y).mean()), 4),
                             "r2": round(1 - float(((pr - y) ** 2).sum()) / ss, 4),
                             "naive_rmse": round(float(np.sqrt(((naive - y) ** 2).mean())), 4), "n": int(len(j))}
        report.update(splits=splits, column=d.column, window=tr.block)
        headline = {k: splits["test" if "test" in splits else "val"][k] for k in ("rmse", "r2")}
    else:
        from ..classic import evaluate
        from ..classic.data import Data as ClassicData

        cdata = ClassicData("classification", d.classes, [], d.X_np, d.y_np)

        def proba(X: np.ndarray) -> np.ndarray:
            t = tr.torch
            outs = []
            with t.no_grad():
                for s in range(0, len(X), 2048):
                    xb = t.from_numpy(X[s: s + 2048]).to(tr.device)
                    outs.append(t.softmax(tr.model(tr._rows_input(xb)), 1).cpu().numpy())
            return np.concatenate(outs)

        tr.model.eval()
        report.update(evaluate.classification(cdata, lambda X: proba(X).argmax(1), proba))
        report["type"] = "rows"
        split = report.get("eval_split")
        headline = {"accuracy": report["splits"][split]["accuracy"]} if split else {}
    report["mode"] = mode
    (run_dir / "eval.json").write_text(json.dumps(report, default=_default), encoding="utf-8")
    (run_dir / "visuals.json").write_text(json.dumps(rec.last, default=_default), encoding="utf-8")
    return {**headline, **summary, "mode": mode, "dropped_messages": tel.dropped}


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)
