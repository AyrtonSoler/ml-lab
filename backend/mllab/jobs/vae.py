"""Autoencoder / variational autoencoder on an image dataset, with a small latent space you can walk through.

Live: "latent" (where validation images land in the first two latent dimensions, colored by class),
"recon" (originals next to their reconstructions) and "manifold" (a grid of images decoded from a grid of latent
points). After training, POST /api/runs/{id}/decode turns any latent point into an image."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..datasets.prepare import Recipe
from ..telemetry import StopJob, Telemetry

INPUT = "dataset"
SAVED = ("latent", "recon", "manifold")
GRID = 11


class Config(BaseModel):
    model_config = {"extra": "forbid"}

    dataset: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=64)
    variant: Literal["vae", "ae"] = Field("vae", description="Variante")
    latent: int = Field(2, ge=2, le=64, description="Dimensiones del espacio latente")
    hidden: list[Annotated[int, Field(ge=8, le=4096)]] = Field(default_factory=lambda: [512, 256], min_length=1,
                                                               max_length=4, description="Capas ocultas")
    beta: float = Field(1.0, ge=0, le=20, description="Peso β de la divergencia KL (VAE)")
    epochs: int = Field(20, ge=1, le=500, description="Épocas")
    lr: float = Field(1e-3, gt=0, le=1, description="Learning rate")
    batch_size: int = Field(256, ge=8, le=8192, description="Tamaño de lote")
    max_rows: int | None = Field(None, ge=100, le=200_000, description="Máximo de imágenes")
    seed: int = Field(0, ge=0, le=2**31 - 1)
    gpu_priority: bool = False


def uses_gpu(_cfg: Config) -> bool:
    return True


def build(cfg: dict, n_pix: int):
    """Encoder (to 2×latent for a VAE: mean and log-variance) and decoder, as MLPs over flattened pixels."""
    from torch import nn

    def mlp(sizes, last_act):
        layers = []
        for a, b in zip(sizes, sizes[1:], strict=False):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers[-1] = last_act
        return nn.Sequential(*layers)

    z_out = cfg["latent"] * (2 if cfg["variant"] == "vae" else 1)
    enc = mlp([n_pix, *cfg["hidden"], z_out], nn.Identity())
    dec = mlp([cfg["latent"], *reversed(cfg["hidden"]), n_pix], nn.Identity())
    return nn.ModuleDict({"enc": enc, "dec": dec})


def vram_mib(cfg: Config, n_pix: int, data_bytes: int) -> int:
    sizes = [n_pix, *cfg.hidden, cfg.latent * 2]
    params = 2 * sum(a * b + b for a, b in zip(sizes, sizes[1:], strict=False))
    act = cfg.batch_size * (2 * n_pix + 2 * sum(cfg.hidden)) * 4 * 3
    return int((450 + (params * 4 * 4 + act + data_bytes) / 2**20) * 1.1)


def _b64(a: np.ndarray) -> str:
    import base64

    return base64.b64encode(np.ascontiguousarray(a).astype(np.uint8).tobytes()).decode()


def to_image(flat, shape) -> np.ndarray:
    """Decoder logits (n_pix) -> uint8 (H, W, C)."""
    c, h, w = shape
    a = flat.sigmoid().reshape(c, h, w).permute(1, 2, 0).detach().cpu().numpy()
    return (a * 255).round().astype(np.uint8)


def run(cfg: Config, device: str, tel: Telemetry, run_dir: Path, inputs: dict | None = None) -> dict:
    import torch

    from ..nn import data as nndata
    from .nn import wait_for_vram

    if not inputs or inputs.get("dataset_kind") != "image":
        raise ValueError("el autoencoder necesita un dataset de imágenes")
    if inputs.get("wait_vram_mib") and device == "cuda":
        wait_for_vram(int(inputs["wait_vram_mib"]), tel)
    torch.manual_seed(cfg.seed)
    tel.log("Cargando imágenes…")
    d = nndata.load(inputs, Recipe(), cfg.max_rows, cfg.seed)
    shape = d.input_shape
    n_pix = math.prod(shape)
    X = {k: torch.from_numpy(v).to(device) for k, v in d.X.items()}
    split_v = "val" if "val" in X else "test"
    yv = d.y[split_v]
    model = build(cfg.model_dump(), n_pix).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    vae = cfg.variant == "vae"
    tel.log(f"{'VAE' if vae else 'Autoencoder'}: {n_pix} píxeles → {' → '.join(map(str, cfg.hidden))} → "
            f"{cfg.latent} dimensiones latentes · {params:,} parámetros")
    (run_dir / "model.json").write_text(json.dumps({"variant": cfg.variant, "latent": cfg.latent, "hidden": cfg.hidden,
                                                    "shape": list(shape), "classes": d.classes}), encoding="utf-8")
    probe_n = min(1500, len(yv))
    xp = X[split_v][:probe_n]
    last: dict = {}

    def flat(xb):
        return xb.float().div(255).flatten(1)

    def encode(xb):
        h = model["enc"](flat(xb))
        return (h[:, : cfg.latent], h[:, cfg.latent:]) if vae else (h, None)

    def step_loss(xb):
        x = flat(xb)
        mu, logvar = encode(xb)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if vae else mu
        rec = torch.nn.functional.binary_cross_entropy_with_logits(model["dec"](z), x, reduction="sum") / len(x)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1).mean()) if vae else torch.zeros((), device=device)
        return rec, kl

    def bounds() -> list[list[float]]:
        with torch.no_grad():
            mu, _ = encode(xp)
        lo = torch.quantile(mu[:, :2].float(), 0.02, dim=0).tolist()
        hi = torch.quantile(mu[:, :2].float(), 0.98, dim=0).tolist()
        return [lo, hi]

    def send(channel: str, payload: dict) -> None:
        last[channel] = payload
        tel.send(channel, payload)

    def views(step: int, force: bool = False) -> None:
        model.eval()
        with torch.no_grad():
            if force or tel.due("latent", hz=1):
                mu, _ = encode(xp)
                send("latent", {"step": step, "x": [round(float(v), 3) for v in mu[:, 0]],
                                "y": [round(float(v), 3) for v in mu[:, 1]], "label": yv[:probe_n].tolist(),
                                "classes": d.classes, "bounds": bounds()})
            if force or tel.due("recon", hz=0.5):
                xs = xp[:10]
                mu, _ = encode(xs)
                rec = model["dec"](mu)
                send("recon", {"step": step, "shape": [shape[1], shape[2], shape[0]],
                               "orig": [_b64(x.permute(1, 2, 0).cpu().numpy()) for x in xs],
                               "rec": [_b64(to_image(r, shape)) for r in rec]})
            if force or tel.due("manifold", hz=0.5):
                (x0, y0), (x1, y1) = bounds() if not vae else ([-2.5, -2.5], [2.5, 2.5])
                gx, gy = torch.linspace(x0, x1, GRID), torch.linspace(y1, y0, GRID)
                z = torch.zeros(GRID * GRID, cfg.latent, device=device)
                z[:, 0] = gx.repeat(GRID).to(device)
                z[:, 1] = gy.repeat_interleave(GRID).to(device)
                tiles = [_b64(to_image(r, shape)) for r in model["dec"](z)]
                send("manifold", {"step": step, "grid": GRID, "shape": [shape[1], shape[2], shape[0]], "tiles": tiles,
                                  "x": [x0, x1], "y": [y0, y1]})
        model.train()

    tel.status("running", device=device, params=params)
    n = len(X["train"])
    steps_per_epoch = max(1, math.ceil(n / cfg.batch_size))
    step, best, t0 = 0, math.inf, time.monotonic()
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    tel.on_pause = lambda: torch.save(model.state_dict(), run_dir / "last.pt")
    try:
        for epoch in range(1, cfg.epochs + 1):
            perm = torch.randperm(n, generator=gen).to(device)
            sums = [0.0, 0.0]
            for s in range(steps_per_epoch):
                tel.poll()
                if "lr" in tel.params:
                    for g in opt.param_groups:
                        g["lr"] = float(tel.params["lr"])
                step += 1
                rec, kl = step_loss(X["train"][perm[s * cfg.batch_size: (s + 1) * cfg.batch_size]])
                loss = rec + cfg.beta * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sums[0] += float(rec.detach())
                sums[1] += float(kl.detach())
                if step % 20 == 0:
                    tel.metric(step, recon=sums[0] / (s + 1), kl=sums[1] / (s + 1), epoch=step / steps_per_epoch)
                views(step)
            model.eval()
            with torch.no_grad():
                vr, vk = 0.0, 0.0
                Xv = X[split_v]
                for s in range(0, len(Xv), 2048):
                    r, k = step_loss(Xv[s: s + 2048])
                    vr += float(r) * len(Xv[s: s + 2048])
                    vk += float(k) * len(Xv[s: s + 2048])
                vr, vk = vr / len(Xv), vk / len(Xv)
            model.train()
            tel.metric(step, val_recon=vr, val_kl=vk, val_loss=vr + cfg.beta * vk, epoch=float(epoch))
            if vr + cfg.beta * vk < best:
                best = vr + cfg.beta * vk
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, run_dir / "best.pt")
    except StopJob:
        torch.save(model.state_dict(), run_dir / "last.pt")
        raise
    finally:
        tel.on_pause = None
    torch.save(model.state_dict(), run_dir / "last.pt")
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    views(step, force=True)
    meta = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    meta["bounds"] = last["latent"]["bounds"] if not vae else [[-2.5, -2.5], [2.5, 2.5]]
    (run_dir / "model.json").write_text(json.dumps(meta), encoding="utf-8")
    report = {"type": "vae", "variant": cfg.variant, "val_loss": round(best, 3), "params": params,
              "seconds": round(time.monotonic() - t0, 1), "pixels": n_pix}
    (run_dir / "eval.json").write_text(json.dumps(report), encoding="utf-8")
    (run_dir / "visuals.json").write_text(json.dumps({k: last[k] for k in SAVED if k in last}), encoding="utf-8")
    return {"val_loss": report["val_loss"], "seconds": report["seconds"], "params": params}


def load_decoder(run_dir: Path):
    import torch

    meta = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    model = build(meta, math.prod(meta["shape"]))
    ckpt = next((run_dir / f for f in ("best.pt", "last.pt") if (run_dir / f).is_file()), None)
    if ckpt is None:
        raise FileNotFoundError("sin pesos")
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    return model, meta
