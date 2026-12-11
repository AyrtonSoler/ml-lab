"""Export a finished run's model to portable formats.

  onnx         for ONNX Runtime (Python, C++, C#, the browser with onnxruntime-web...)
  pt2          a torch.export program: torch.export.load(path).module() runs it without this lab's code

What goes in and out is written into the file (ONNX metadata) and returned to the caller, because a model is only
useful if you know how to feed it. Image networks take float pixels in [0, 1], (N, C, H, W): the normalization is
inside the exported model. Exports are cached next to the weights and rebuilt when the weights change."""

from __future__ import annotations

import json
from pathlib import Path

FORMATS = {"onnx": ".onnx", "pt2": ".pt2"}


class ExportError(ValueError):
    pass


def onnx_available() -> bool:
    try:
        import onnx  # noqa: F401
        import onnxscript  # noqa: F401
    except Exception:  # noqa: BLE001 - missing, or blocked by the OS (e.g. Windows Smart App Control)
        return False
    return True


def _weights(run_dir: Path) -> Path:
    for name in ("best.pt", "last.pt", "policy.pt"):
        if (run_dir / name).is_file():
            return run_dir / name
    raise FileNotFoundError("este run no tiene pesos guardados")


def build_module(run: dict, run_dir: Path):
    """(torch module in eval mode, example input, description) for a run of any exportable kind."""
    import torch
    from torch import nn

    kind = run["kind"]
    state = torch.load(_weights(run_dir), map_location="cpu", weights_only=True)
    if kind == "nn":
        from .nn.graph import Graph, build

        meta = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
        net = build(Graph.model_validate(meta["graph"]), tuple(meta["input_shape"]), meta["n_out"])
        net.load_state_dict(state)
        if meta["kind"] == "image":
            c = meta["input_shape"][0]

            class WithNorm(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = net
                    self.register_buffer("mean", torch.tensor(meta["mean"]).view(1, c, 1, 1))
                    self.register_buffer("std", torch.tensor(meta["std"]).view(1, c, 1, 1))

                def forward(self, x):
                    return self.net((x - self.mean) / self.std)

            module = WithNorm()
            desc = {"input": f"float32 (N, {', '.join(map(str, meta['input_shape']))}): píxeles en [0, 1]"}
        else:
            module = net
            desc = {"input": f"float32 (N, {meta['input_shape'][0]}): variables ya preparadas (escaladas y codificadas "
                             "como en el entrenamiento)", "features": meta.get("feature_names")}
        example = torch.rand(2, *meta["input_shape"])
        desc["output"] = ("logits por clase (aplica softmax)" if meta["task"] == "classification"
                          else f"valor estandarizado: y = salida × {meta['y_std']:.6g} + {meta['y_mean']:.6g}")
        desc["classes"] = meta.get("classes")
    elif kind == "seq":
        from .nn import seq as S

        module, meta = S.load_for_inference(run_dir)
        if meta["mode"] == "text":
            example = torch.zeros(2, min(16, meta["block"]), dtype=torch.long)
            desc = {"input": f"int64 (N, T ≤ {meta['block']}): índices de caracteres",
                    "output": "logits (N, T, vocabulario): el siguiente carácter en cada posición",
                    "vocab": meta["vocab"]}
        elif meta["mode"] == "forecast":
            example = torch.zeros(2, meta["block"], 1)
            desc = {"input": f"float32 (N, T ≤ {meta['block']}, 1): serie normalizada (x − {meta['mean']:.6g}) / "
                             f"{meta['std']:.6g}",
                    "output": "predicción del siguiente valor en cada posición (normalizada)"}
        else:
            example = torch.zeros(2, meta["block"], meta["n_in"])
            desc = {"input": f"float32 (N, {meta['block']}, {meta['n_in']}): imagen fila por fila, normalizada",
                    "output": "logits por clase", "classes": meta.get("classes")}
    elif kind == "vae":
        from .jobs import vae

        model, meta = vae.load_decoder(run_dir)

        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.dec = model["dec"]

            def forward(self, z):
                c, h, w = meta["shape"]
                return self.dec(z).sigmoid().view(-1, c, h, w)

        module, example = Decoder(), torch.zeros(2, meta["latent"])
        desc = {"input": f"float32 (N, {meta['latent']}): punto del espacio latente",
                "output": f"float32 (N, {', '.join(map(str, meta['shape']))}): imagen en [0, 1]"}
    elif kind == "rl":
        from .rl import agents, envs

        cfg = run["config"]
        env = envs.ENVS[cfg["env"]]
        net = agents.mlp(env.OBS, cfg["hidden"], len(env.ACTIONS), cfg["activation"])
        if cfg["algo"] == "neuro":
            w, i = state["weights"], 0
            with torch.no_grad():
                for m in net:
                    if isinstance(m, nn.Linear):
                        a, b = m.in_features, m.out_features
                        m.weight.copy_(w[i: i + a * b].view(a, b).T)
                        m.bias.copy_(w[i + a * b: i + a * b + b])
                        i += a * b + b
        else:
            prefix = "actor." if cfg["algo"] == "ppo" else ""
            net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
        module, example = net, torch.zeros(2, env.OBS)
        desc = {"input": f"float32 (N, {env.OBS}): {', '.join(env.FEATURES)}",
                "output": f"una puntuación por acción ({', '.join(env.ACTIONS)}); se elige la mayor"}
    else:
        raise ExportError("este tipo de run no tiene un modelo exportable")
    module.eval()
    return module, example, desc


def export(run: dict, run_dir: Path, fmt: str) -> tuple[Path, dict]:
    import torch

    if fmt not in FORMATS:
        raise ExportError("formato desconocido")
    if fmt == "onnx" and not onnx_available():
        raise ExportError("la exportación a ONNX no está disponible en este servidor")
    out = run_dir / "export" / f"model{FORMATS[fmt]}"
    desc_path = run_dir / "export" / "model.json"
    if out.is_file() and desc_path.is_file() and out.stat().st_mtime >= _weights(run_dir).stat().st_mtime:
        return out, json.loads(desc_path.read_text(encoding="utf-8"))
    module, example, desc = build_module(run, run_dir)
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name("tmp-" + out.name)  # keeps the extension: torch.export.save expects .pt2
    dims = {0: torch.export.Dim("batch", min=1, max=65536)}
    if run["kind"] == "seq" and example.dim() >= 2:
        dims[1] = torch.export.Dim("time", min=2, max=max(2, int(json.loads(
            (run_dir / "model.json").read_text(encoding="utf-8"))["block"])))
    with torch.no_grad():
        if fmt == "pt2":
            torch.export.save(torch.export.export(module, (example,), dynamic_shapes=({**dims},)), str(tmp))
        else:
            import onnx

            prog = torch.onnx.export(module, (example,), dynamo=True, input_names=["input"], output_names=["output"],
                                     dynamic_shapes=({**dims},), optimize=True, verbose=False)
            prog.save(str(tmp))
            model = onnx.load(str(tmp))
            props = {p.key: p.value for p in model.metadata_props}
            for k, v in {**desc, "run": run["id"], "kind": run["kind"]}.items():
                if v is not None:
                    props[k] = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            onnx.helper.set_model_props(model, props)
            onnx.checker.check_model(model)
            onnx.save(model, str(tmp))
    tmp.replace(out)
    desc_path.write_text(json.dumps(desc, ensure_ascii=False), encoding="utf-8")
    return out, desc
