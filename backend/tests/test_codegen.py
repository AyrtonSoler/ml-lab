"""The generated model.py is a drop-in copy of the lab's network: same weight names and shapes, same outputs."""

import importlib.util
import sys

import pytest
import torch

from mllab.codegen import model_source
from mllab.nn.graph import Graph, build

from .test_nn import LENET, MLP, SMALL_CNN

GRAPHS = {
    "mlp": (MLP, (6,), 3),
    "lenet": (LENET, (1, 28, 28), 10),
    "small_cnn": (SMALL_CNN, (3, 16, 16), 4),
    "empty": ({"layers": []}, (5,), 1),
    "dense_residual": ({"layers": [
        {"type": "dense", "units": 16},
        {"type": "residual", "activation": "none", "layers": [
            {"type": "dense", "units": 16, "bias": False}, {"type": "batchnorm"}, {"type": "dropout", "p": 0.2}]},
        {"type": "residual", "layers": [{"type": "dense", "units": 8, "activation": "gelu"}]},
        {"type": "activation", "activation": "softplus"},
    ]}, (7,), 2),
    "conv_misc": ({"layers": [
        {"type": "conv", "filters": 4, "kernel": 5, "padding": "valid", "activation": "silu"},
        {"type": "pool", "mode": "avg", "size": 2}, {"type": "dropout", "p": 0.1},
        {"type": "residual", "layers": [{"type": "conv", "filters": 4, "kernel": 3, "activation": "none"},
                                        {"type": "activation", "activation": "elu"}]},
        {"type": "globalpool", "mode": "max"},
    ]}, (1, 12, 12), 3),
}


def _load(src: str, tmp_path, name: str):
    path = tmp_path / f"{name}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("key", list(GRAPHS))
def test_generated_network_matches_the_lab(key, tmp_path):
    g, shape, n_out = GRAPHS[key]
    graph = Graph.model_validate(g)
    torch.manual_seed(0)
    lab = build(graph, shape, n_out).eval()
    src = model_source(graph, shape, n_out, f"Test network {key}")
    compile(src, "model.py", "exec")
    mod = _load(src, tmp_path, f"gen_{key}")
    want = {k: v.shape for k, v in lab.state_dict().items()}
    got = {k: v.shape for k, v in mod.Net().state_dict().items()}
    assert got == want
    torch.save(lab.state_dict(), tmp_path / "weights.pt")
    net = mod.load_model(tmp_path / "weights.pt")
    x = torch.randn(4, *shape)
    with torch.no_grad():
        torch.testing.assert_close(net(x), lab(x))
    assert mod.INPUT_SHAPE == shape and mod.N_OUT == n_out
    assert all(len(line) <= 140 for line in src.splitlines())


def test_user_text_cannot_inject_code(tmp_path):
    """The title carries the target column's name, which a guest chooses when uploading a CSV. However it is
    written, importing the generated model.py must not run it (an admin may export a guest's run and use it)."""
    marker = tmp_path / "pwned"
    evil = f'y"""\nopen({str(marker)!r}, "w").write("x")\n"""\\\n# \u2028\x00'
    src = model_source(Graph.model_validate(MLP), (4,), 3, f"Tabular network for classification of {evil}")
    f = tmp_path / "model.py"
    f.write_text(src)
    spec = importlib.util.spec_from_file_location("evil_model", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not marker.exists() and mod.N_OUT == 3
    first_line = src.splitlines()[0]
    assert first_line.startswith('"""Tabular network for classification of y____open(') and '"' not in first_line[3:]
