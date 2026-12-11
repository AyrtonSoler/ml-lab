"""Job catalog. Only jobs listed here can run, and only with a config that validates against their schema:
users never send code, just parameters."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from pydantic import BaseModel

from . import toy_mlp

# kind -> (module path, config schema, uses GPU)
CATALOG: dict[str, tuple[str, type[BaseModel], bool]] = {
    "toy_mlp": ("mllab.jobs.toy_mlp", toy_mlp.Config, True),
}


def validate(kind: str, config: dict[str, Any]) -> BaseModel:
    if kind not in CATALOG:
        raise KeyError(kind)
    return CATALOG[kind][1].model_validate(config)


def uses_gpu(kind: str) -> bool:
    return CATALOG[kind][2]


def load(kind: str):
    return import_module(CATALOG[kind][0])
