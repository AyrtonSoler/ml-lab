"""Rough GPU memory estimate of a training job, to decide before starting whether Ollama must free the GPU.

Conservative on purpose (running out of memory is worse than pausing Ollama needlessly): weights, gradients and
optimizer state, activations kept for backward, the dataset kept on the GPU, and the CUDA context + cuBLAS/cuDNN
workspaces. Calibrated on an RTX 5070 Ti (MNIST; ResNet, wide CNN and MLP, batches 256-1024): peak use measured
2.3-5.7x the forward activations plus ~450 MiB fixed; the estimate uses 6x and a 10 % margin.
"""

from __future__ import annotations

import math

CUDA_CONTEXT_MIB = 450
ACTIVATION_FACTOR = 6
OPT_STATES = {"sgd": 0, "momentum": 1, "rmsprop": 1, "adam": 2, "adamw": 2}


def vram_mib(info: dict, batch_size: int, optimizer: str, dataset_bytes: int) -> int:
    params = info["params"]
    param_bytes = params * 4 * (2 + OPT_STATES.get(optimizer, 2))
    act_elems = math.prod(info["input"])
    for row in info["layers"]:
        act_elems += math.prod(row["shape"])
        for child in row.get("children", []):
            act_elems += math.prod(child["shape"])
    act_bytes = act_elems * batch_size * 4 * ACTIVATION_FACTOR
    total = param_bytes + act_bytes + dataset_bytes
    return int((CUDA_CONTEXT_MIB + total / 2**20) * 1.1)
