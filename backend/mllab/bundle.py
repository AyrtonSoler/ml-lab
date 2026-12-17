"""Export a finished run as a folder of Python code: the model, its weights, the preparation of the data, a
predict.py and a train.py that trains it again outside the lab. Delivered as a ZIP, cached next to the weights.

Every bundle carries a README with what goes in and out. Code that is the same for every run lives in
bundle_runtime/ and is copied as is; what depends on the run (the network's class, the settings) is generated."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from .codegen import model_source

RUNTIME = Path(__file__).resolve().parent / "bundle_runtime"
TEXT = (".py", ".json", ".md", ".txt")


class BundleError(ValueError):
    pass


def _runtime(name: str) -> bytes:
    return (RUNTIME / name).read_bytes()


def _json(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode()


def _newest(run_dir: Path) -> float:
    """When the run's model last changed: a newer model means the cached ZIP is stale."""
    names = ("best.pt", "last.pt", "policy.pt", "model.json", "preprocess.json")
    paths = [p for n in names if (p := run_dir / n).is_file()]
    paths += [p for p in (run_dir / "model").glob("*") if p.is_file()] if (run_dir / "model").is_dir() else []
    return max((p.stat().st_mtime for p in paths), default=0.0)


def _weights(run_dir: Path) -> Path:
    for name in ("best.pt", "last.pt"):
        if (run_dir / name).is_file():
            return run_dir / name
    raise BundleError("this run has no saved weights")


def _retrain_first() -> BundleError:
    return BundleError("this run was trained before export as code existed. Train it again to export its code")


# ------------------------------------------------------------------------------------------ networks
def _nn(run: dict, run_dir: Path) -> dict[str, bytes]:
    from .nn.graph import Graph

    meta = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    cfg = run["config"]
    kind, task = meta["kind"], meta["task"]
    spec = None
    if kind == "tabular":
        if not (run_dir / "preprocess.json").is_file():
            raise _retrain_first()
        spec = json.loads((run_dir / "preprocess.json").read_text(encoding="utf-8"))
    title = (f"{'Image' if kind == 'image' else 'Tabular'} network for {task}"
             + (f" of {meta.get('target')}" if meta.get("target") else ""))
    graph = Graph.model_validate(meta["graph"])
    files: dict[str, bytes] = {
        "model.py": model_source(graph, tuple(meta["input_shape"]), meta["n_out"], title).encode(),
        "weights.pt": _weights(run_dir).read_bytes(),
        "predict.py": _runtime("nn_predict.py"),
        "train.py": _runtime("nn_train.py"),
    }
    model_meta = {
        "kind": kind, "task": task, "classes": meta.get("classes"), "target": meta.get("target"),
        "input_shape": meta["input_shape"], "n_out": meta["n_out"], "mean": meta.get("mean"), "std": meta.get("std"),
        "y_mean": meta.get("y_mean", 0.0), "y_std": meta.get("y_std", 1.0), "run": run["id"],
        "columns": [c["name"] for c in spec["numeric"] + spec["categorical"]] if spec else None,
    }
    files["model_meta.json"] = _json(model_meta)
    recipe = cfg.get("recipe", {})
    num = [c["name"] for c in spec["numeric"]] if spec else []
    cat = [c["name"] for c in spec["categorical"]] if spec else []
    onehot = (all(c.get("encoding") == "onehot" for c in spec["categorical"]) if spec and cat
              else recipe.get("encoding", "onehot") == "onehot")
    from .nn.train import TrainCfg

    files["train_config.json"] = _json({
        "kind": kind, "task": task, "classes": meta.get("classes"), "target": meta.get("target"),
        "input_shape": meta["input_shape"], "numeric": num, "categorical": cat, "onehot": onehot,
        "recipe": {"val": recipe.get("val", 0.15), "test": recipe.get("test", 0.15), "seed": recipe.get("seed", 0),
                   "stratify": recipe.get("stratify", True), "missing": recipe.get("missing", "median"),
                   "scaling": recipe.get("scaling", "standard")},
        "max_rows": cfg.get("max_rows"), "seed": cfg.get("seed", 0),
        "train": TrainCfg.model_validate(cfg.get("train", {})).model_dump(),
    })
    req = ["torch>=2.6", "numpy"]
    if kind == "tabular":
        files["preprocess.py"] = _runtime("preprocess.py")
        files["preprocess.json"] = _json(spec)
        files["fit_tabular.py"] = _runtime("fit_tabular.py")
        req += ["pandas", "pyarrow  # Parquet files", "scikit-learn  # train.py only"]
    else:
        files["fit_tabular.py"] = _runtime("fit_tabular.py")  # the split
        req += ["pillow", "scikit-learn  # train.py only"]
    files["requirements.txt"] = ("\n".join(req) + "\n").encode()
    files["README.md"] = _nn_readme(title, run, model_meta, spec).encode()
    return files


PREPROCESS_ROW = "| `preprocess.py`, `preprocess.json` | Raw rows to the numbers the network reads (numpy only) |\n"


def _metrics_line(run: dict) -> str:
    s = run.get("summary") or {}
    keys = [k for k in ("test_acc", "test_r2", "val_acc", "val_r2", "accuracy", "r2", "rmse", "f1") if k in s]
    return ", ".join(f"{k.replace('_', ' ')} {s[k]:.4g}" for k in keys if isinstance(s[k], int | float))


def _nn_readme(title: str, run: dict, m: dict, spec: dict | None) -> str:
    if m["kind"] == "tabular":
        cols = ", ".join(f"`{c}`" for c in m["columns"])
        inputs = (f"Rows with these columns: {cols}. Use the original values: the preparation the lab learned "
                  "(missing values, scaling, categories) is applied by `preprocess.py` from `preprocess.json`.")
        example = ("import pandas as pd\nfrom predict import Predictor\n\np = Predictor()\n"
                   "rows = pd.read_csv(\"new_rows.csv\")\nprint(p.predict(rows))")
        cli, data_arg = "python predict.py new_rows.csv", "data.csv"
    else:
        c, h, w = m["input_shape"]
        inputs = (f"Images, resized to {w}×{h} ({'grayscale' if c == 1 else 'color'}). Pixels are scaled to [0, 1] "
                  "and normalized with the training mean and spread in `model_meta.json`.")
        example = "from predict import Predictor\n\np = Predictor()\nprint(p.predict([\"photo.png\"]))"
        cli, data_arg = "python predict.py photo.png", "images/  # one subfolder per class"
    if m["task"] == "classification":
        outputs = (f"One of {len(m['classes'])} classes ({', '.join(map(str, m['classes'][:12]))}"
                   f"{'…' if len(m['classes']) > 12 else ''}). `predict_proba` gives the probability of each.")
    else:
        outputs = "A number, in the target's units. The network outputs it standardized; `predict` converts it back."
    metrics = _metrics_line(run)
    return f"""# {title}

Exported from ML Lab, run `{run['id']}`.{f' Results in the lab: {metrics}.' if metrics else ''}

**Input.** {inputs}

**Output.** {outputs}

## Use it

```bash
pip install -r requirements.txt
{cli}
```

```python
{example}
```

## Train it again

```bash
python train.py {data_arg}
```

It prepares the data and trains with the settings in `train_config.json` (the ones this run used), then writes a
complete copy of this folder with the new weights to `retrained/`. Edit `train_config.json` to try other settings.

## Files

| File | What it is |
|---|---|
| `model.py` | The network as a PyTorch module, layer by layer, and `load_model()` |
| `weights.pt` | The trained weights (tensors only: `torch.load(..., weights_only=True)`) |
| `model_meta.json` | Classes, input shape, normalization and the output's scale |
| `predict.py` | `Predictor` for your code, and the command line |
| `train.py`, `train_config.json` | Training outside the lab, with this run's settings |
| `fit_tabular.py` | The lab's data preparation and train / validation / test split |
{PREPROCESS_ROW if spec else ''}"""


# ------------------------------------------------------------------------------------------ public
BUILDERS = {"nn": _nn}


def files(run: dict, run_dir: Path) -> dict[str, bytes]:
    builder = BUILDERS.get(run["kind"])
    if builder is None:
        raise BundleError("this kind of run has no model to export as code")
    if run.get("status") not in (None, "done", "stopped"):
        raise BundleError("the run has not finished")
    return builder(run, run_dir)


def build(run: dict, run_dir: Path) -> Path:
    """The bundle as a ZIP (cached until the model changes). Every file sits in a folder named after the run."""
    out = run_dir / "export" / "bundle.zip"
    if out.is_file() and out.stat().st_mtime >= _newest(run_dir):
        return out
    content = files(run, run_dir)
    out.parent.mkdir(exist_ok=True)
    buf = io.BytesIO()
    root = f"mllab-{run['kind']}-{run['id'][:8]}"
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(content):
            z.writestr(f"{root}/{name}", content[name])
    tmp = out.with_name("tmp-bundle.zip")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(out)
    return out


def listing(run: dict, run_dir: Path) -> list[dict]:
    """The bundle's files for the code viewer: text files with their content, others with their size only."""
    with zipfile.ZipFile(build(run, run_dir)) as z:
        out = []
        for info in z.infolist():
            name = info.filename.split("/", 1)[1]
            text = z.read(info).decode() if name.endswith(TEXT) else None
            out.append({"path": name, "size": info.file_size, "text": text})
    order = ["README.md", "predict.py", "model.py", "train.py"]
    return sorted(out, key=lambda f: (order.index(f["path"]) if f["path"] in order else len(order), f["path"]))
