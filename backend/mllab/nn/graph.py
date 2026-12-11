"""Model graph: a validated JSON description of a network (the only way users define models: no code).

A graph is a list of layers applied in order; a `residual` layer wraps an inner list and adds its input to its
output (with an automatic 1x1 projection when shapes differ). The output head (a dense layer with one unit per
class, or one for regression) is appended automatically, flattening first if needed.

`infer()` computes every layer's output shape and parameter count without torch, so the UI can show them while
the user edits, and rejects impossible graphs (e.g. a convolution on a flat vector) with a readable message.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

Activation = Literal["none", "relu", "leaky_relu", "gelu", "silu", "tanh", "sigmoid", "elu", "softplus"]
MAX_PARAMS = 60_000_000
MAX_LAYERS = 64


class _L(BaseModel):
    model_config = {"extra": "forbid"}


class Dense(_L):
    type: Literal["dense"] = "dense"
    units: int = Field(64, ge=1, le=8192)
    activation: Activation = "relu"
    bias: bool = True


class Conv(_L):
    type: Literal["conv"] = "conv"
    filters: int = Field(32, ge=1, le=1024)
    kernel: int = Field(3, ge=1, le=11)
    stride: int = Field(1, ge=1, le=4)
    padding: Literal["same", "valid"] = "same"
    activation: Activation = "relu"


class Pool(_L):
    type: Literal["pool"] = "pool"
    mode: Literal["max", "avg"] = "max"
    size: int = Field(2, ge=2, le=4)


class GlobalPool(_L):
    type: Literal["globalpool"] = "globalpool"
    mode: Literal["avg", "max"] = "avg"


class BatchNorm(_L):
    type: Literal["batchnorm"] = "batchnorm"


class Dropout(_L):
    type: Literal["dropout"] = "dropout"
    p: float = Field(0.25, ge=0.0, le=0.9)


class Flatten(_L):
    type: Literal["flatten"] = "flatten"


class Act(_L):
    type: Literal["activation"] = "activation"
    activation: Activation = "relu"


class Residual(_L):
    type: Literal["residual"] = "residual"
    layers: list[Annotated[Union[Dense, Conv, BatchNorm, Dropout, Act], Field(discriminator="type")]] = Field(  # noqa: UP007
        min_length=1, max_length=8)
    activation: Activation = "relu"  # applied after the addition


Layer = Annotated[Union[Dense, Conv, Pool, GlobalPool, BatchNorm, Dropout, Flatten, Act, Residual],  # noqa: UP007
                  Field(discriminator="type")]


class Graph(BaseModel):
    model_config = {"extra": "forbid"}

    layers: list[Layer] = Field(default_factory=list, max_length=MAX_LAYERS)


class GraphError(ValueError):
    def __init__(self, path: str, message: str):
        super().__init__(f"layer {path}: {message}" if path != "total" else message)
        self.path = path
        self.message = message


Shape = tuple[int, ...]  # without batch: (F,) or (C, H, W)


def _conv_out(n: int, k: int, s: int, padding: str) -> int:
    if padding == "same":
        return math.ceil(n / s)
    return (n - k) // s + 1


def _layer_shape(layer, shape: Shape, path: str) -> tuple[Shape, int]:
    t = layer.type
    if t == "dense":
        if len(shape) != 1:
            raise GraphError(path, f"a dense layer needs a vector, but its input is {fmt(shape)}. Add Flatten "
                                   "or GlobalPool before it")
        return (layer.units,), shape[0] * layer.units + (layer.units if layer.bias else 0)
    if t == "conv":
        if len(shape) != 3:
            raise GraphError(path, f"a convolution needs an image (channels × height × width), but its input is "
                                   f"{fmt(shape)}")
        c, h, w = shape
        if layer.padding == "valid" and (h < layer.kernel or w < layer.kernel):
            raise GraphError(path, f"a {layer.kernel}×{layer.kernel} kernel does not fit in {h}×{w}")
        oh = _conv_out(h, layer.kernel, layer.stride, layer.padding)
        ow = _conv_out(w, layer.kernel, layer.stride, layer.padding)
        return (layer.filters, oh, ow), c * layer.filters * layer.kernel**2 + layer.filters
    if t == "pool":
        if len(shape) != 3:
            raise GraphError(path, "pooling needs an image")
        c, h, w = shape
        if h < layer.size or w < layer.size:
            raise GraphError(path, f"the image ({h}×{w}) is already smaller than the {layer.size}×{layer.size} window")
        return (c, h // layer.size, w // layer.size), 0
    if t == "globalpool":
        if len(shape) != 3:
            raise GraphError(path, "global pooling needs an image")
        return (shape[0],), 0
    if t == "batchnorm":
        return shape, 2 * shape[0]
    if t in ("dropout", "activation"):
        return shape, 0
    if t == "flatten":
        return (math.prod(shape),), 0
    raise GraphError(path, f"tipo desconocido {t}")


def fmt(shape: Shape) -> str:
    return "×".join(str(s) for s in shape)


def infer(graph: Graph, input_shape: Shape, n_out: int) -> dict:
    """Shapes and parameter counts per layer (head included). Raises GraphError on impossible graphs."""
    rows: list[dict] = []
    shape = tuple(input_shape)
    total = 0
    for i, layer in enumerate(graph.layers):
        path = str(i + 1)
        if layer.type == "residual":
            inner_shape, inner_params = shape, 0
            inner_rows = []
            for j, sub in enumerate(layer.layers):
                sp = f"{path}.{j + 1}"
                inner_shape, p = _layer_shape(sub, inner_shape, sp)
                inner_params += p
                inner_rows.append({"path": sp, "type": sub.type, "shape": list(inner_shape), "params": p})
            proj = 0
            if inner_shape != shape:
                if len(inner_shape) != len(shape):
                    raise GraphError(path, "a residual block cannot turn an image into a vector or back")
                # 1x1 conv (images) or linear (vectors) on the skip path; spatial size may shrink via stride
                proj = shape[0] * inner_shape[0] + inner_shape[0]
                if len(shape) == 3 and (shape[1] % inner_shape[1] or shape[2] % inner_shape[2]):
                    raise GraphError(path, "the shortcut cannot match that change in spatial size")
            shape = inner_shape
            params = inner_params + proj
            rows.append({"path": path, "type": "residual", "shape": list(shape), "params": params,
                         "projection": proj > 0, "children": inner_rows})
        else:
            shape, params = _layer_shape(layer, shape, path)
            rows.append({"path": path, "type": layer.type, "shape": list(shape), "params": params})
        total += params
    head_in = math.prod(shape)
    head_params = head_in * n_out + n_out
    rows.append({"path": "output", "type": "head", "shape": [n_out], "params": head_params,
                 "flatten": len(shape) > 1})
    total += head_params
    if total > MAX_PARAMS:
        raise GraphError("total", f"{total:,} parameters, and the limit is {MAX_PARAMS:,}")
    return {"layers": rows, "params": total, "input": list(input_shape), "output": [n_out]}


def build(graph: Graph, input_shape: Shape, n_out: int):
    """torch.nn.Module for a validated graph. Each top-level layer is one child, so hooks map 1:1 to the UI."""
    import torch
    from torch import nn

    acts = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid, "elu": nn.ELU, "softplus": nn.Softplus}

    def act(name: str) -> list[nn.Module]:
        return [] if name == "none" else [acts[name]()]

    def make(layer, shape: Shape) -> tuple[nn.Module, Shape]:
        out, _ = _layer_shape(layer, shape, "")
        t = layer.type
        if t == "dense":
            return nn.Sequential(nn.Linear(shape[0], layer.units, bias=layer.bias), *act(layer.activation)), out
        if t == "conv":
            pad = layer.kernel // 2 if layer.padding == "same" else 0
            conv = nn.Conv2d(shape[0], layer.filters, layer.kernel, stride=layer.stride, padding=pad)
            return nn.Sequential(conv, *act(layer.activation)), out
        if t == "pool":
            return (nn.MaxPool2d if layer.mode == "max" else nn.AvgPool2d)(layer.size), out
        if t == "globalpool":
            pool = nn.AdaptiveAvgPool2d(1) if layer.mode == "avg" else nn.AdaptiveMaxPool2d(1)
            return nn.Sequential(pool, nn.Flatten()), out
        if t == "batchnorm":
            return (nn.BatchNorm2d(shape[0]) if len(shape) == 3 else nn.BatchNorm1d(shape[0])), out
        if t == "dropout":
            return (nn.Dropout2d(layer.p) if len(shape) == 3 else nn.Dropout(layer.p)), out
        if t == "flatten":
            return nn.Flatten(), out
        if t == "activation":
            return (acts[layer.activation]() if layer.activation != "none" else nn.Identity()), out
        raise ValueError(t)

    class ResidualBlock(nn.Module):
        def __init__(self, layer: Residual, shape: Shape):
            super().__init__()
            mods, s = [], shape
            for sub in layer.layers:
                m, s = make(sub, s)
                mods.append(m)
            self.body = nn.Sequential(*mods)
            self.skip: nn.Module = nn.Identity()
            if s != shape:
                if len(shape) == 3:
                    stride = shape[1] // s[1]
                    self.skip = nn.Conv2d(shape[0], s[0], 1, stride=stride)
                else:
                    self.skip = nn.Linear(shape[0], s[0])
            self.post = nn.Sequential(*act(layer.activation))
            self.out_shape = s

        def forward(self, x):
            return self.post(self.body(x) + self.skip(x))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            blocks, shape = [], tuple(input_shape)
            for layer in graph.layers:
                if layer.type == "residual":
                    b = ResidualBlock(layer, shape)
                    shape = b.out_shape
                else:
                    b, shape = make(layer, shape)
                blocks.append(b)
            self.blocks = nn.ModuleList(blocks)
            self.flatten = nn.Flatten() if len(shape) > 1 else nn.Identity()
            self.head = nn.Linear(math.prod(shape), n_out)

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return self.head(self.flatten(x))

    net = Net()
    assert sum(p.numel() for p in net.parameters()) == infer(graph, input_shape, n_out)["params"]  # noqa: S101
    _ = torch  # imported for side effects only when building
    return net
