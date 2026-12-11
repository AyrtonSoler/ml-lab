"""Toy job for F0: an MLP learning a 2D spiral dataset, streaming its decision boundary, weights and
neuron activity while it trains. Doubles as the end-to-end check of the runner/telemetry pipeline."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..telemetry import Telemetry

GRID = 64
EXTENT = 1.25


class Config(BaseModel):
    model_config = {"extra": "forbid"}

    points: int = Field(600, ge=50, le=5000)
    classes: int = Field(3, ge=2, le=5)
    noise: float = Field(0.15, ge=0.0, le=1.0)
    hidden: list[Annotated[int, Field(ge=1, le=256)]] = Field(
        default_factory=lambda: [16, 16], min_length=1, max_length=8)
    activation: Literal["relu", "tanh", "sigmoid", "gelu", "leaky_relu"] = "tanh"
    optimizer: Literal["sgd", "adam"] = "adam"
    lr: float = Field(0.01, gt=0, le=1.0)
    weight_decay: float = Field(0.0, ge=0, le=1.0)
    batch_size: int = Field(64, ge=1, le=5000)
    steps: int = Field(3000, ge=1, le=50_000)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    # Optional 2D dataset id (resolved and access-checked by the server); default: generated spirals.
    dataset: str | None = Field(None, max_length=40, pattern=r"^[a-zA-Z0-9_-]+$")


def spirals(n: int, k: int, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    per = n // k
    xs, ys = [], []
    for c in range(k):
        r = np.linspace(0.05, 1.0, per)
        t = np.linspace(c * 2 * math.pi / k, c * 2 * math.pi / k + 1.75 * math.pi, per)
        t = t + rng.normal(0, noise, per)
        xs.append(np.stack([r * np.sin(t), r * np.cos(t)], axis=1))
        ys.append(np.full(per, c))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.int64)


def run(cfg: Config, device: str, tel: Telemetry, run_dir: Path, inputs: dict | None = None) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(cfg.seed)
    if inputs and inputs.get("xy"):
        with np.load(inputs["xy"], allow_pickle=False) as z:
            x_np, y_np = z["x"].astype(np.float32), z["y"].astype(np.int64)
        n_classes = int(inputs.get("classes") or int(y_np.max()) + 1)
    else:
        x_np, y_np = spirals(cfg.points, cfg.classes, cfg.noise, cfg.seed)
        n_classes = cfg.classes
    saved: dict[str, dict] = {}  # last frame of each view, written to visuals.json so a finished run can be reopened

    def send(channel: str, payload: dict) -> None:
        saved[channel] = payload
        tel.send(channel, payload)

    send("dataset", {"x": x_np.round(4).tolist(), "y": y_np.tolist(), "classes": n_classes, "extent": EXTENT})

    acts = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU}
    layers: list[nn.Module] = []
    width = 2
    for h in cfg.hidden:
        layers += [nn.Linear(width, h), acts[cfg.activation]()]
        width = h
    layers.append(nn.Linear(width, n_classes))
    model = nn.Sequential(*layers).to(device)
    linears = [m for m in model if isinstance(m, nn.Linear)]

    opt_cls = torch.optim.Adam if cfg.optimizer == "adam" else torch.optim.SGD
    opt = opt_cls(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    g = torch.linspace(-EXTENT, EXTENT, GRID, device=device)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([gx.flatten(), -gy.flatten()], dim=1)  # row 0 = top of the image

    # Hidden activations, captured only when the "activations" channel is due.
    captured: list[torch.Tensor] = []
    capture = {"on": False}

    def hook(_m, _inp, out):
        if capture["on"]:
            captured.append(out.detach())

    for m in model:
        if not isinstance(m, nn.Linear):
            m.register_forward_hook(hook)

    def boundary_frame(step: int) -> dict:
        with torch.no_grad():
            p = torch.softmax(model(grid), dim=1)
            conf, cls = p.max(1)
        return {"step": step, "size": GRID, "cls": cls.to(torch.uint8).cpu().tolist(),
                "conf": (conf * 255).to(torch.uint8).cpu().tolist()}

    def activations_frame(step: int) -> dict:
        with torch.no_grad():
            captured.clear()
            capture["on"] = True
            model(x)
            capture["on"] = False
            layers_out = [
                {"mean_abs": a.abs().mean(0).cpu().tolist(),
                 "dead_frac": float((a.abs().max(0).values < 1e-6).float().mean())}
                for a in captured
            ]
        return {"step": step, "layers": layers_out}

    n = x.shape[0]
    bs = min(cfg.batch_size, n)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    t0 = time.monotonic()
    loss_acc = torch.zeros((), device=device)
    correct_acc = torch.zeros((), device=device)
    seen = 0
    last_loss = last_acc = float("nan")
    step = 0
    tel.status("running", device=device, params=sum(p.numel() for p in model.parameters()))

    try:
        for step in range(1, cfg.steps + 1):
            tel.poll()
            if "lr" in tel.params:
                for pg in opt.param_groups:
                    pg["lr"] = float(tel.params["lr"])

            idx = torch.randint(0, n, (bs,), generator=gen).to(device)
            logits = model(x[idx])
            loss = loss_fn(logits, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()

            if tel.due("weights", hz=2) or step == cfg.steps:
                send("weights", {"step": step, "layers": [_layer_stats(torch, lin) for lin in linears]})

            opt.step()

            # Accumulate on-device; synchronize with the host only every 10 steps.
            loss_acc += loss.detach() * bs
            correct_acc += (logits.argmax(1) == y[idx]).sum()
            seen += bs
            if step % 10 == 0 or step == cfg.steps:
                last_loss = (loss_acc / seen).item()
                last_acc = (correct_acc / seen).item()
                tel.metric(step, loss=last_loss, acc=last_acc,
                           lr=opt.param_groups[0]["lr"], elapsed=time.monotonic() - t0)
                loss_acc.zero_()
                correct_acc.zero_()
                seen = 0

            if tel.due("boundary", hz=5):
                send("boundary", boundary_frame(step))
            if tel.due("activations", hz=4):
                send("activations", activations_frame(step))

        send("boundary", boundary_frame(step))
        send("activations", activations_frame(step))
    finally:  # a stopped run keeps the last frames it sent
        (run_dir / "visuals.json").write_text(json.dumps(saved), encoding="utf-8")

    with torch.no_grad():
        full_acc = (model(x).argmax(1) == y).float().mean().item()
    tel.flush()
    return {"steps": step, "loss": last_loss, "acc": full_acc, "seconds": round(time.monotonic() - t0, 2),
            "dropped_messages": tel.dropped}


def _layer_stats(torch, lin) -> dict:
    w = lin.weight.detach()
    lo, hi = w.min(), w.max()
    hist = torch.histc(w, bins=24, min=float(lo), max=float(hi))
    gnorm = lin.weight.grad.norm().item() if lin.weight.grad is not None else 0.0
    return {"shape": list(w.shape), "min": float(lo), "max": float(hi), "hist": hist.cpu().tolist(),
            "w_norm": float(w.norm()), "grad_norm": gnorm,
            "weights": w.cpu().tolist() if w.numel() <= 4096 else None}
