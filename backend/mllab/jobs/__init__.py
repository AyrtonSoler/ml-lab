"""Job catalog. Only jobs listed here can run, and only with a config that validates against their schema:
users never send code, just parameters."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from pydantic import BaseModel

from . import classic, nn, nn_search, rl, seq, toy_mlp, vae

# kind -> (module path, config schema, may use the GPU)
CATALOG: dict[str, tuple[str, type[BaseModel], bool]] = {
    "toy_mlp": ("mllab.jobs.toy_mlp", toy_mlp.Config, True),
    "classic": ("mllab.jobs.classic", classic.Config, True),
    "nn": ("mllab.jobs.nn", nn.Config, True),
    "nn_search": ("mllab.jobs.nn_search", nn_search.Config, True),
    "seq": ("mllab.jobs.seq", seq.Config, True),
    "rl": ("mllab.jobs.rl", rl.Config, False),
    "vae": ("mllab.jobs.vae", vae.Config, True),
}


def validate(kind: str, config: dict[str, Any]) -> BaseModel:
    if kind not in CATALOG:
        raise KeyError(kind)
    return CATALOG[kind][1].model_validate(config)


def uses_gpu(kind: str, cfg: BaseModel | None = None) -> bool:
    """Whether this job would use the GPU. Without a config, whether the kind can use it at all."""
    mod = load(kind)
    if cfg is not None and hasattr(mod, "uses_gpu"):
        return mod.uses_gpu(cfg)
    return CATALOG[kind][2]


def input_mode(kind: str) -> str:
    """'xy2d': the server exports 2 features + labels; 'dataset': the job reads the dataset folder."""
    return getattr(load(kind), "INPUT", "xy2d")


def load(kind: str):
    return import_module(CATALOG[kind][0])
