"""Readable PyTorch source for a network built in the lab.

The generated class has the same module tree as nn/graph.build (blocks.N..., head), so the lab's state_dict loads
into it unchanged: torch.load the weights, load_state_dict, done. Each layer carries a comment with its output shape
and parameter count, so the file doubles as a description of the network."""

from __future__ import annotations

import math
import re

from .nn.graph import Graph, Shape, _layer_shape, infer

ACT = {"relu": "nn.ReLU()", "leaky_relu": "nn.LeakyReLU()", "gelu": "nn.GELU()", "silu": "nn.SiLU()",
       "tanh": "nn.Tanh()", "sigmoid": "nn.Sigmoid()", "elu": "nn.ELU()", "softplus": "nn.Softplus()"}


def _shape(s: Shape) -> str:
    return "(" + ", ".join(str(v) for v in s) + ")"


def _acts(name: str) -> list[str]:
    return [] if name == "none" else [ACT[name]]


def _seq(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"nn.Sequential({', '.join(parts)})"


def _layer(layer, shape: Shape) -> tuple[str, Shape, int]:
    """(expression, output shape, parameters) for one non-residual layer, mirroring graph.build's `make`."""
    out, params = _layer_shape(layer, shape, "")
    t = layer.type
    if t == "dense":
        bias = "" if layer.bias else ", bias=False"
        parts = [f"nn.Linear({shape[0]}, {layer.units}{bias})", *_acts(layer.activation)]
        return f"nn.Sequential({', '.join(parts)})", out, params
    if t == "conv":
        pad = layer.kernel // 2 if layer.padding == "same" else 0
        conv = (f"nn.Conv2d({shape[0]}, {layer.filters}, kernel_size={layer.kernel}, stride={layer.stride}, "
                f"padding={pad})")
        return f"nn.Sequential({', '.join([conv, *_acts(layer.activation)])})", out, params
    if t == "pool":
        return f"nn.{'MaxPool2d' if layer.mode == 'max' else 'AvgPool2d'}({layer.size})", out, params
    if t == "globalpool":
        pool = "nn.AdaptiveAvgPool2d(1)" if layer.mode == "avg" else "nn.AdaptiveMaxPool2d(1)"
        return f"nn.Sequential({pool}, nn.Flatten())", out, params
    if t == "batchnorm":
        return (f"nn.BatchNorm2d({shape[0]})" if len(shape) == 3 else f"nn.BatchNorm1d({shape[0]})"), out, params
    if t == "dropout":
        return (f"nn.Dropout2d({layer.p})" if len(shape) == 3 else f"nn.Dropout({layer.p})"), out, params
    if t == "flatten":
        return "nn.Flatten()", out, params
    if t == "activation":
        return (ACT[layer.activation] if layer.activation != "none" else "nn.Identity()"), out, params
    raise ValueError(t)


def _residual(layer, shape: Shape, indent: str) -> tuple[str, Shape, int]:
    lines, s, params = [], shape, 0
    for sub in layer.layers:
        expr, s2, p = _layer(sub, s)
        lines.append(f"{indent}        {expr},  # -> {_shape(s2)}" + (f", {p:,} parameters" if p else ""))
        s, params = s2, params + p
    if s == shape:
        skip = "nn.Identity()"
    elif len(shape) == 3:
        skip = f"nn.Conv2d({shape[0]}, {s[0]}, kernel_size=1, stride={shape[1] // s[1]})"
        params += shape[0] * s[0] + s[0]
    else:
        skip = f"nn.Linear({shape[0]}, {s[0]})"
        params += shape[0] * s[0] + s[0]
    post = f"nn.Sequential({', '.join(_acts(layer.activation))})"
    body = "\n".join(lines)
    expr = (f"Residual(\n{indent}    body=nn.Sequential(\n{body}\n{indent}    ),\n"
            f"{indent}    skip={skip},\n{indent}    post={post},\n{indent})")
    return expr, s, params


def safe_text(text: str, limit: int = 200) -> str:
    """Text that may come from a user (a column name in a title) made safe to place inside generated source code:
    one line of letters, digits, spaces and plain punctuation, so it can never close the docstring or comment it
    sits in. Anything else becomes "_"."""
    return re.sub(r"[^\w .,:;()+/<>=%-]", "_", text)[:limit]


def model_source(graph: Graph, input_shape: Shape, n_out: int, title: str) -> str:
    info = infer(graph, input_shape, n_out)
    has_res = any(layer.type == "residual" for layer in graph.layers)
    shape: Shape = tuple(input_shape)
    rows = []
    ind = " " * 12
    for i, layer in enumerate(graph.layers):
        if layer.type == "residual":
            expr, shape, p = _residual(layer, shape, ind)
        else:
            expr, shape, p = _layer(layer, shape)
        note = f"# {i + 1}. -> {_shape(shape)}" + (f", {p:,} parameters" if p else "")
        rows.append(f"{ind}{note}\n{ind}{expr},")
    flat = math.prod(shape)
    head_note = f"# output: {n_out} value{'s' if n_out != 1 else ''}, {flat * n_out + n_out:,} parameters"
    residual_cls = '''

class Residual(nn.Module):
    """A block whose input is added to its output: y = post(body(x) + skip(x)).
    skip is the identity, or a 1x1 convolution / linear layer when the body changes the shape."""

    def __init__(self, body: nn.Module, skip: nn.Module, post: nn.Module):
        super().__init__()
        self.body, self.skip, self.post = body, skip, post

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.post(self.body(x) + self.skip(x))
''' if has_res else ""
    blocks = "\n".join(rows) if rows else f"{ind}# no hidden layers: the output layer reads the input directly"
    title = safe_text(title)
    return f'''"""{title}

Generated by ML Lab. {info["params"]:,} parameters, input {_shape(tuple(input_shape))} (without the batch dimension).
The module names match the weights file, so `load_model()` only has to load them.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

INPUT_SHAPE = {tuple(input_shape)!r}
N_OUT = {n_out}
{residual_cls}

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([
{blocks}
        ])
        self.flatten = {"nn.Flatten()" if len(shape) > 1 else "nn.Identity()"}
        self.head = nn.Linear({flat}, N_OUT)  {head_note}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(self.flatten(x))


def load_model(weights: str | Path = Path(__file__).with_name("weights.pt"), device: str = "cpu") -> Net:
    """The trained network, in evaluation mode (dropout off, batch norm uses its running statistics)."""
    net = Net()
    net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return net.to(device).eval()
'''
