"""Training loop for graph-defined networks, with cheap live introspection.

Everything heavy is computed on the device and only when a viewer is subscribed (Telemetry.due): weight and
gradient histograms, norms and update ratios, dead/saturated units, feature maps of the inspected layer, first
layer filters and predictions on a fixed probe batch. Host synchronization happens a few times per second at
most, so the loop runs at nearly full speed (see benchmark in tests).
"""

from __future__ import annotations

import base64
import copy
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..telemetry import StopJob, Telemetry
from .data import NNData

SATURATING = {"tanh", "sigmoid"}
GRAPH_UNITS = 16  # neurons per layer sent for the node diagram; the rest of each layer is only counted
GRAPH_MAX_INPUT = 64  # wider inputs (images, big tables) do not fit a node diagram


class TrainCfg(BaseModel):
    model_config = {"extra": "forbid"}

    loss: Literal["auto", "cross_entropy", "mse", "mae", "huber"] = Field("auto", description="Loss function")
    label_smoothing: float = Field(0.0, ge=0, le=0.3, description="Label smoothing (classification)")
    optimizer: Literal["sgd", "momentum", "adam", "adamw", "rmsprop"] = Field("adam", description="Optimizer")
    lr: float = Field(1e-3, gt=0, le=1, description="Learning rate")
    momentum: float = Field(0.9, ge=0, le=0.99, description="Momentum (SGD with momentum, RMSprop)")
    weight_decay: float = Field(0.0, ge=0, le=1, description="Weight decay (decoupled L2 in AdamW)")
    l1: float = Field(0.0, ge=0, le=0.1, description="L1 regularization on the weights")
    scheduler: Literal["none", "step", "cosine", "onecycle", "plateau"] = Field("none", description="Scheduler")
    step_size: int = Field(10, ge=1, le=200, description="Epochs per step (step scheduler)")
    gamma: float = Field(0.5, gt=0, le=1, description="Factor for the step / plateau scheduler")
    epochs: int = Field(10, ge=1, le=500, description="Epochs")
    batch_size: int = Field(64, ge=1, le=4096, description="Batch size")
    early_stopping: int = Field(0, ge=0, le=100, description="Stop after N epochs with no improvement (0 = off)")
    grad_clip: float = Field(0.0, ge=0, le=100, description="Clip the gradient norm (0 = off)")
    augment: Literal["none", "flip", "shift", "flip_shift"] = Field("none", description="Data augmentation (images)")


# ------------------------------------------------------------------------------------------------ helpers
def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def _to_u8(t, symmetric: bool = False) -> np.ndarray:
    """Normalize a tensor to 0..255 for display (per tensor)."""
    a = t.detach().float().cpu().numpy()
    if symmetric:
        m = float(np.abs(a).max()) or 1.0
        return ((a / m) * 127.5 + 127.5).clip(0, 255).astype(np.uint8)
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / ((hi - lo) or 1.0) * 255).clip(0, 255).astype(np.uint8)


def _hist(torch, t, bins: int = 24) -> dict:
    t = t.detach().float().flatten()
    lo, hi = t.min(), t.max()
    lo_f, hi_f = float(lo), float(hi)
    if hi_f <= lo_f:
        hi_f = lo_f + 1e-6
    h = torch.histc(t.cpu() if t.device.type == "mps" else t, bins=bins, min=lo_f, max=hi_f)
    return {"min": lo_f, "max": hi_f, "counts": h.cpu().to(torch.int64).tolist()}


def _activation_of(layer) -> str:
    return getattr(layer, "activation", "none")


class Trainer:
    def __init__(self, graph, data: NNData, cfg: TrainCfg, device: str, tel: Telemetry, run_dir: Path, seed: int,
                 init_from: str | None = None):
        import torch

        from .graph import build, infer

        self.torch = torch
        self.graph, self.data, self.cfg, self.device, self.tel, self.run_dir = graph, data, cfg, device, tel, run_dir
        torch.manual_seed(seed)
        np.random.seed(seed)  # noqa: NPY002 - augmentation offsets
        self.info = infer(graph, data.input_shape, data.n_out)
        self.model = build(graph, data.input_shape, data.n_out).to(device)
        if init_from:
            state = torch.load(init_from, map_location=device, weights_only=True)
            self.model.load_state_dict(state)
            tel.log(f"Starting from the weights of run {Path(init_from).parent.name[:6]}")
        self.classification = data.task == "classification"
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

        # ---- tensors on the device
        def tens(a, dtype):
            return torch.from_numpy(a).to(device=device, dtype=dtype)

        self.X = {k: tens(v, torch.uint8 if data.kind == "image" else torch.float32) for k, v in data.X.items()}
        ydt = torch.int64 if self.classification else torch.float32
        self.Y = {k: tens(v.astype(np.int64 if self.classification else np.float32), ydt) for k, v in data.y.items()}
        if data.kind == "image":
            self.mean = torch.tensor(data.mean, device=device).view(1, -1, 1, 1)
            self.std = torch.tensor(data.std, device=device).view(1, -1, 1, 1)

        # ---- parametric layers (for weight/grad stats), named like the UI paths
        self.param_layers: list[tuple[str, object]] = []
        for i, block in enumerate(self.model.blocks):
            for name, m in block.named_modules():
                if isinstance(m, torch.nn.Linear | torch.nn.Conv2d):
                    path = str(i + 1)
                    if name.startswith("body."):
                        path += "." + str(int(name.split(".")[1]) + 1)
                    elif name.startswith("skip"):
                        path += " skip"
                    self.param_layers.append((path, m))
        self.param_layers.append(("output", self.model.head))
        self.first_conv = next((m for _, m in self.param_layers if isinstance(m, torch.nn.Conv2d)), None)
        self._graph = self._graph_layers()
        self._units: dict[int, object] = {}

        # ---- forward hooks on top-level blocks: cheap stats captured only when requested
        self._capture = False
        self._inspect_idx: int | None = None
        self._stats: dict[int, dict] = {}
        self._inspected = None
        acts = [_activation_of(layer) for layer in graph.layers]
        for i, block in enumerate(self.model.blocks):
            block.register_forward_hook(self._hook(i, acts[i]))

        self._build_optim()
        self.step = 0
        self.epoch = 0
        self.best = {"val_loss": math.inf, "epoch": 0, "state": None}

    # -------------------------------------------------------------------------------------------- setup
    def _build_optim(self):
        torch, c = self.torch, self.cfg
        params = self.model.parameters()
        if c.optimizer == "sgd":
            self.opt = torch.optim.SGD(params, lr=c.lr, weight_decay=c.weight_decay)
        elif c.optimizer == "momentum":
            self.opt = torch.optim.SGD(params, lr=c.lr, momentum=c.momentum, nesterov=True, weight_decay=c.weight_decay)
        elif c.optimizer == "adam":
            self.opt = torch.optim.Adam(params, lr=c.lr, weight_decay=c.weight_decay)
        elif c.optimizer == "adamw":
            self.opt = torch.optim.AdamW(params, lr=c.lr, weight_decay=c.weight_decay)
        else:
            self.opt = torch.optim.RMSprop(params, lr=c.lr, momentum=c.momentum, weight_decay=c.weight_decay)
        n = len(self.X["train"])
        self.steps_per_epoch = max(1, math.ceil(n / min(c.batch_size, n)))
        s = torch.optim.lr_scheduler
        self.sched = None
        self.sched_per_step = False
        if c.scheduler == "step":
            self.sched = s.StepLR(self.opt, step_size=c.step_size, gamma=c.gamma)
        elif c.scheduler == "cosine":
            self.sched = s.CosineAnnealingLR(self.opt, T_max=c.epochs)
        elif c.scheduler == "onecycle":
            self.sched = s.OneCycleLR(self.opt, max_lr=c.lr, total_steps=c.epochs * self.steps_per_epoch)
            self.sched_per_step = True
        elif c.scheduler == "plateau":
            self.sched = s.ReduceLROnPlateau(self.opt, factor=c.gamma, patience=2)

        loss = c.loss
        if loss == "auto":
            loss = "cross_entropy" if self.classification else "mse"
        if self.classification and loss != "cross_entropy":
            raise ValueError("classification needs the cross-entropy loss")
        if not self.classification and loss == "cross_entropy":
            raise ValueError("cross-entropy is for classification. Use MSE, MAE or Huber")
        nn = torch.nn
        self.loss_name = loss
        self.loss_fn = {"cross_entropy": nn.CrossEntropyLoss(label_smoothing=c.label_smoothing), "mse": nn.MSELoss(),
                        "mae": nn.L1Loss(), "huber": nn.HuberLoss()}[loss]

    def _hook(self, i: int, act: str) -> Callable:
        torch = self.torch

        def hook(_m, _inp, out):
            if self._capture:
                a = out.detach()
                per_unit = a.transpose(0, 1).reshape(a.shape[1], -1) if a.dim() == 4 else a.t()
                st = {"dead": (per_unit.max(1).values <= 0).float().mean(), "mean": a.mean(), "std": a.std()}
                if act in SATURATING:
                    hi, lo = (0.99, -0.99) if act == "tanh" else (0.99, 0.01)
                    st["saturated"] = ((a >= hi) | (a <= lo)).float().mean()
                self._stats[i] = st
                if a.dim() == 2 and self._graph is not None:
                    self._units[i] = a.abs().mean(0)[:GRAPH_UNITS]
            if self._inspect_idx == i:
                self._inspected = out.detach()
            _ = torch

        return hook

    # -------------------------------------------------------------------------------------------- batches
    def _prep(self, xb, train: bool):
        if self.data.kind != "image":
            return xb
        x = xb.float().div_(255)
        if train and self.cfg.augment != "none":
            if "flip" in self.cfg.augment:
                mask = self.torch.rand(x.shape[0], device=x.device) < 0.5
                x = self.torch.where(mask.view(-1, 1, 1, 1), x.flip(3), x)
            if "shift" in self.cfg.augment:
                pad = max(1, x.shape[-1] // 8)
                xp = self.torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="replicate")
                dx, dy = (int(v) for v in np.random.randint(0, 2 * pad + 1, 2))  # noqa: NPY002
                x = xp[:, :, dy: dy + x.shape[2], dx: dx + x.shape[3]]
        return (x - self.mean) / self.std

    def _target(self, yb):
        if self.classification:
            return yb
        return ((yb - self.data.y_mean) / self.data.y_std).unsqueeze(1)

    def _l1(self):
        return sum(m.weight.abs().sum() for _, m in self.param_layers)

    def predict_np(self, X: np.ndarray, proba: bool = False) -> np.ndarray:
        """Predictions for numpy inputs (evaluation, boundary frames). Model must be in eval mode."""
        torch = self.torch
        outs = []
        with torch.no_grad():
            for s in range(0, len(X), 2048):
                xb = torch.from_numpy(np.ascontiguousarray(X[s: s + 2048])).to(self.device)
                out = self.model(self._prep(xb, train=False))
                if self.classification:
                    out = torch.softmax(out, 1)
                    outs.append(out if proba else out.argmax(1))
                else:
                    outs.append(out[:, 0] * self.data.y_std + self.data.y_mean)
        return torch.cat(outs).cpu().numpy()

    def evaluate(self, split: str) -> dict[str, float]:
        torch = self.torch
        X, Y = self.X[split], self.Y[split]
        self.model.eval()
        tot_loss, correct, n = 0.0, 0, len(X)
        sse = 0.0
        with torch.no_grad():
            for s in range(0, n, 2048):
                out = self.model(self._prep(X[s: s + 2048], train=False))
                yb = Y[s: s + 2048]
                tot_loss += float(self.loss_fn(out, self._target(yb))) * len(yb)
                if self.classification:
                    correct += int((out.argmax(1) == yb).sum())
                else:
                    pred = out[:, 0] * self.data.y_std + self.data.y_mean
                    sse += float(((pred - yb) ** 2).sum())
        self.model.train()
        res = {f"{split}_loss": tot_loss / n}
        if self.classification:
            res[f"{split}_acc"] = correct / n
        else:
            var = float(Y.float().var()) or 1.0
            res[f"{split}_r2"] = 1 - sse / n / var
        return res

    # -------------------------------------------------------------------------------------------- live views
    def _layers_payload(self) -> dict:
        lr = self.opt.param_groups[0]["lr"]
        layers = []
        for path, m in self.param_layers:
            w = m.weight
            g = w.grad
            wn = float(w.detach().norm())
            gn = float(g.norm()) if g is not None else 0.0
            layers.append({"path": path, "kind": "conv" if w.dim() == 4 else "dense", "shape": list(w.shape),
                           "w": _hist(self.torch, w), "g": _hist(self.torch, g) if g is not None else None,
                           "w_norm": wn, "g_norm": gn, "update_ratio": lr * gn / (wn or 1.0)})
        acts = {str(i + 1): {k: float(v) for k, v in st.items()} for i, st in self._stats.items()}
        return {"step": self.step, "epoch": self.epoch, "layers": layers, "activations": acts}

    def _graph_layers(self) -> list | None:
        """The dense layers in order, when the whole network is a plain chain of them small enough to draw."""
        torch = self.torch
        if self.data.kind == "image":
            return None
        layers = self.param_layers
        if any(not isinstance(m, torch.nn.Linear) or "." in p or " " in p for p, m in layers):
            return None
        if layers[0][1].in_features > GRAPH_MAX_INPUT:
            return None
        if any(b.in_features != a.out_features for (_, a), (_, b) in zip(layers, layers[1:], strict=False)):
            return None
        return layers

    def _graph_payload(self) -> dict:
        k = GRAPH_UNITS
        first = self._graph[0][1]
        sizes = [first.in_features] + [m.out_features for _, m in self._graph]
        layers = [{"path": p, "w": np.round(m.weight.detach()[:k, :k].float().cpu().numpy(), 4).tolist()}
                  for p, m in self._graph]
        units = {str(i + 1): np.round(t.float().cpu().numpy(), 4).tolist() for i, t in self._units.items()}
        outputs = self.data.classes if self.classification else ["prediction"]
        return {"step": self.step, "sizes": sizes, "shown": k, "layers": layers, "units": units,
                "inputs": self.data.feature_names[:k], "outputs": (outputs or [])[:k]}

    def send_final_views(self) -> None:
        """Layer stats and the node diagram for the finished model, so a run opened later still has them."""
        x, _y = self._probe()
        self.model.eval()
        self._capture = True
        with self.torch.no_grad():
            self.model(self._prep(x, train=False))
        self._capture = False
        self.tel.send("layers", self._layers_payload())
        if self._graph is not None:
            self.tel.send("graph", self._graph_payload())

    def _probe(self) -> tuple:
        if not hasattr(self, "_probe_idx"):
            split = "val" if "val" in self.X else "train"
            n = len(self.X[split])
            self._probe_split = split
            self._probe_idx = self.torch.from_numpy(np.linspace(0, n - 1, min(n, 24)).astype(np.int64)).to(self.device)
        return self.X[self._probe_split][self._probe_idx], self.Y[self._probe_split][self._probe_idx]

    def send_probe_images(self) -> None:
        if self.data.kind != "image":
            return
        x, y = self._probe()
        imgs = x.permute(0, 2, 3, 1).cpu().numpy()  # (N, H, W, C) like the dataset viewer
        self.tel.send("probe", {"shape": list(imgs.shape[1:]), "labels": y.cpu().tolist(),
                                "pixels": [_b64(i) for i in imgs], "classes": self.data.classes})

    def live_views(self) -> None:
        torch, tel = self.torch, self.tel
        inspect = tel.params.get("inspect")
        want_inspect = tel.due("inspect", hz=3)
        want_samples = self.data.kind == "image" and self.classification and tel.due("samples", hz=1)
        if want_inspect or want_samples:
            x, _y = self._probe()
            self.model.eval()
            n_blocks = len(self.model.blocks)
            idx = int(inspect) - 1 if isinstance(inspect, int | float) and 1 <= int(inspect) <= n_blocks else None
            self._inspect_idx = idx if want_inspect else None
            with torch.no_grad():
                out = self.model(self._prep(x, train=False))
            self._inspect_idx = None
            self.model.train()
            if want_samples:
                p = torch.softmax(out, 1)
                conf, pred = p.max(1)
                tel.send("samples", {"step": self.step, "pred": pred.cpu().tolist(),
                                     "conf": [round(float(v), 3) for v in conf.cpu()]})
            if want_inspect and idx is not None and self._inspected is not None:
                a = self._inspected
                payload: dict = {"step": self.step, "layer": idx + 1, "shape": list(a.shape[1:])}
                if a.dim() == 4:  # feature maps of the first probe sample, first 32 channels
                    maps = a[0, :32]
                    payload["maps"] = [_b64(_to_u8(m)) for m in maps]
                    payload["map_hw"] = list(maps.shape[1:])
                    payload["channels"] = int(a.shape[1])
                else:  # vector: samples x units heat strip (first 256 units)
                    v = a[:, :256]
                    payload["matrix"] = _b64(_to_u8(v))
                    payload["matrix_hw"] = list(v.shape)
                    payload["units"] = int(a.shape[1])
                tel.send("inspect", payload)
                self._inspected = None
        if self.first_conv is not None and tel.due("filters", hz=1):
            w = self.first_conv.weight.detach()[:64]  # (out, in, k, k)
            if w.shape[1] in (1, 3):
                imgs = _to_u8(w.permute(0, 2, 3, 1), symmetric=True)
                tel.send("filters", {"step": self.step, "k": int(w.shape[-1]), "channels": int(w.shape[1]),
                                     "filters": [_b64(i) for i in imgs], "total": int(self.first_conv.weight.shape[0])})

    # -------------------------------------------------------------------------------------------- checkpoints
    def save(self, name: str, state=None) -> None:
        if self.run_dir is not None:  # search trials keep no checkpoints
            self.torch.save(state or self.model.state_dict(), self.run_dir / f"{name}.pt")

    def on_pause(self) -> None:
        self.save("last")
        self.tel.log("Checkpoint saved (paused)")

    # -------------------------------------------------------------------------------------------- loop
    def fit(self, frame: Callable[[int, bool], None] | None = None,
            on_epoch: Callable[[int, dict], bool] | None = None) -> dict:
        """Train. `frame` draws live views; `on_epoch(epoch, val_metrics)` returning True ends training early
        (used by the hyperparameter search to prune bad trials)."""
        torch, c, tel = self.torch, self.cfg, self.tel
        tel.on_pause = self.on_pause
        Xtr, Ytr = self.X["train"], self.Y["train"]
        n = len(Xtr)
        bs = min(c.batch_size, n)
        has_val = "val" in self.X
        stale = 0
        t0 = time.monotonic()
        run_loss = torch.zeros((), device=self.device)
        run_correct = torch.zeros((), device=self.device)
        run_n = 0
        self.model.train()
        self.send_probe_images()
        tel.status("running", device=self.device, params=self.info["params"])
        stopped_early = False
        try:
            for epoch in range(1, c.epochs + 1):
                self.epoch = epoch
                perm = torch.randperm(n, generator=self.gen).to(self.device)
                for s in range(0, n, bs):
                    tel.poll()
                    if "lr" in tel.params:
                        for pg in self.opt.param_groups:
                            pg["lr"] = float(tel.params["lr"])
                    self.step += 1
                    idx = perm[s: s + bs]
                    xb, yb = self._prep(Xtr[idx], train=True), Ytr[idx]
                    want_layers = tel.due("layers", hz=2)
                    self._capture = want_layers
                    out = self.model(xb)
                    self._capture = False
                    loss = self.loss_fn(out, self._target(yb))
                    total = loss + c.l1 * self._l1() if c.l1 else loss
                    self.opt.zero_grad(set_to_none=True)
                    total.backward()
                    if c.grad_clip:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.grad_clip)
                    if want_layers:
                        tel.send("layers", self._layers_payload())
                        if self._graph is not None:
                            tel.send("graph", self._graph_payload())
                    self.opt.step()
                    if self.sched_per_step:
                        self.sched.step()

                    run_loss += loss.detach() * len(idx)
                    if self.classification:
                        run_correct += (out.detach().argmax(1) == yb).sum()
                    run_n += len(idx)
                    if self.step % 20 == 0:
                        vals = {"train_loss": (run_loss / run_n).item(), "lr": self.opt.param_groups[0]["lr"],
                                "epoch": self.step / self.steps_per_epoch}
                        if self.classification:
                            vals["train_acc"] = (run_correct / run_n).item()
                        tel.metric(self.step, **vals)
                        run_loss.zero_()
                        run_correct.zero_()
                        run_n = 0
                    self.live_views()
                    if frame:
                        frame(self.step, False)

                # ---- end of epoch
                ev = self.evaluate("val") if has_val else {}
                tel.metric(self.step, epoch=float(epoch), elapsed=time.monotonic() - t0, **ev)
                monitor = ev.get("val_loss", float((run_loss / max(run_n, 1)).item()) if run_n else math.inf)
                if self.sched is not None and not self.sched_per_step:
                    if c.scheduler == "plateau":
                        self.sched.step(monitor)
                    else:
                        self.sched.step()
                if has_val and monitor < self.best["val_loss"] - 1e-6:
                    state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                    self.best = {"val_loss": monitor, "epoch": epoch, "state": copy.deepcopy(state)}
                    stale = 0
                else:
                    stale += 1
                if on_epoch and on_epoch(epoch, ev):
                    stopped_early = True
                    break
                if c.early_stopping and has_val and stale >= c.early_stopping:
                    tel.log(f"Early stopping: {stale} epochs without a better validation loss "
                            f"(best was epoch {self.best['epoch']})")
                    stopped_early = True
                    break
        except StopJob:
            self.save("last")
            raise
        finally:
            tel.on_pause = None

        self.save("last")
        if self.best["state"] is not None:
            self.save("best", self.best["state"])
            self.model.load_state_dict({k: v.to(self.device) for k, v in self.best["state"].items()})
        if frame:
            frame(self.step, True)
        return {"epochs": self.epoch, "steps": self.step, "best_epoch": self.best["epoch"] or None,
                "stopped_early": stopped_early, "seconds": round(time.monotonic() - t0, 2)}
