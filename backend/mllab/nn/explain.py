"""Why did the network say that? For one image: class probabilities, a saliency map (SmoothGrad: which pixels
move the answer the most), Grad-CAM (which regions of the last convolutional map support the answer) and what
each layer sees. Runs on the CPU of the server process, for finished image runs only."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .graph import Graph, build


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).astype(np.uint8).tobytes()).decode()


def _u8(t) -> np.ndarray:
    a = t.detach().float().cpu().numpy()
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / (hi - lo) * 255).round() if hi > lo else np.zeros_like(a)


def load(run_dir: Path):
    """(model on CPU in eval mode, model.json) of an image classifier run; weights with weights_only=True."""
    import torch

    meta = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    if meta.get("kind") != "image" or meta.get("task") != "classification":
        raise ValueError("only networks that classify images")
    model = build(Graph.model_validate(meta["graph"]), tuple(meta["input_shape"]), meta["n_out"])
    ckpt = next((run_dir / f for f in ("best.pt", "last.pt") if (run_dir / f).is_file()), None)
    if ckpt is None:
        raise FileNotFoundError("no weights")
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    return model, meta


def explain(model, meta: dict, pixels: np.ndarray, target: int | None = None, smooth: int = 12) -> dict:
    """pixels: uint8 (H, W, C) in the model's input size."""
    import torch

    c, h, w = meta["input_shape"]
    mean = torch.tensor(meta["mean"]).view(1, -1, 1, 1)
    std = torch.tensor(meta["std"]).view(1, -1, 1, 1)
    x = torch.from_numpy(pixels.astype(np.float32) / 255).permute(2, 0, 1)[None]
    x = (x - mean) / std

    # forward with every block's output kept (for Grad-CAM and the layer views)
    outs: list = []
    hooks = [b.register_forward_hook(lambda _m, _i, o: outs.append(o)) for b in model.blocks]
    xg = x.clone().requires_grad_(True)
    try:
        logits = model(xg)
    finally:
        for hk in hooks:
            hk.remove()
    probs = torch.softmax(logits[0].detach(), -1)
    k = int(probs.argmax()) if target is None else int(target)

    # Grad-CAM on the last block that still has a spatial map
    conv_i = max((i for i, o in enumerate(outs) if o.dim() == 4 and o.shape[-1] > 1), default=None)
    for o in outs:
        o.retain_grad()
    model.zero_grad()
    logits[0, k].backward()
    cam = None
    if conv_i is not None:
        a, g = outs[conv_i][0], outs[conv_i].grad[0]
        weights = g.mean((1, 2), keepdim=True)
        m = torch.relu((weights * a).sum(0))[None, None]
        m = torch.nn.functional.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        cam = {"map": _b64(_u8(m)), "layer": conv_i + 1, "hw": list(outs[conv_i].shape[-2:])}  # layer counts from 1

    # SmoothGrad saliency: average |gradient| over noisy copies of the input
    noise = 0.15 * float(x.std()) or 0.15
    xs = (x + noise * torch.randn((smooth, c, h, w), generator=torch.Generator().manual_seed(0))).requires_grad_(True)
    model(xs)[:, k].sum().backward()
    sal = xs.grad.abs().mean(0).amax(0)

    types = [layer.get("type", "") for layer in meta["graph"].get("layers", [])]
    layers = []
    for i, o in enumerate(outs):
        o = o[0].detach()
        if o.dim() == 3:
            act = o.flatten(1).abs().mean(1)
            top = act.argsort(descending=True)[:8]
            layers.append({"block": i + 1, "type": types[i] if i < len(types) else "", "shape": list(o.shape),
                           "kind": "maps", "hw": list(o.shape[1:]),
                           "channels": top.tolist(), "maps": [_b64(_u8(o[j])) for j in top]})
        else:
            v = o.flatten()
            layers.append({"block": i + 1, "type": types[i] if i < len(types) else "", "shape": list(o.shape),
                           "kind": "vector",
                           "values": [round(float(t), 3) for t in v[:128]], "active": float((v > 0).float().mean())})
    return {"probs": [round(float(p), 5) for p in probs], "classes": meta.get("classes"), "target": k,
            "saliency": _b64(_u8(sal)), "gradcam": cam, "layers": layers, "hw": [h, w], "channels": c}
