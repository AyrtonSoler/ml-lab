"""Rough GPU memory estimate of a training job, to decide before starting whether Ollama must free the GPU.

Deliberately conservative: weights + gradients + optimizer state, activations kept for backward (with a
safety factor for cuDNN workspaces and allocator fragmentation), the dataset if it is kept on the GPU, and the
CUDA context itself.
"""

from __future__ import annotations

import math

CUDA_CONTEXT_MIB = 700
OPT_STATES = {"sgd": 0, "momentum": 1, "rmsprop": 1, "adam": 2, "adamw": 2}


def vram_mib(info: dict, batch_size: int, optimizer: str, dataset_bytes: int) -> int:
    params = info["params"]
    param_bytes = params * 4 * (2 + OPT_STATES.get(optimizer, 2))
    act_elems = math.prod(info["input"])
    for row in info["layers"]:
        act_elems += math.prod(row["shape"])
        for child in row.get("children", []):
            act_elems += math.prod(child["shape"])
    # forward activations kept for backward (+ their gradients), x3 for workspaces/fragmentation/eval batches
    act_bytes = act_elems * batch_size * 4 * 2 * 3
    total = param_bytes + act_bytes + dataset_bytes
    return int(CUDA_CONTEXT_MIB + total / 2**20 * 1.2)
