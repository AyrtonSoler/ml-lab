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
                   "scaling": recipe.get("scaling", "standard"),
                   "use_predefined_split": recipe.get("use_predefined_split", True)},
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
        files["image_data.py"] = _runtime("image_data.py")
        req += ["pillow", "scikit-learn  # train.py only"]
    files["requirements.txt"] = ("\n".join(req) + "\n").encode()
    files["README.md"] = _nn_readme(title, run, model_meta, spec).encode()
    return files


PREPROCESS_ROW = "| `preprocess.py`, `preprocess.json` | Raw rows to the numbers the network reads (numpy only) |\n"


def _metrics_line(run: dict) -> str:
    s = run.get("summary") or {}
    keys = [k for k in ("test_acc", "test_r2", "val_acc", "val_r2", "accuracy", "r2", "rmse", "f1", "test_rmse",
                        "val_bpc", "eval_return") if k in s]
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
{PREPROCESS_ROW if spec else '| `image_data.py` | Reading image folders and .npz files, as the lab does |' + chr(10)}"""


# ------------------------------------------------------------------------------------------ classic models
ALGO_NAMES = {"linear": "Linear regression", "logistic": "Logistic regression", "knn": "k-nearest neighbors",
              "tree": "Decision tree", "random_forest": "Random forest", "gradient_boosting": "Gradient boosting",
              "xgboost": "XGBoost", "lightgbm": "LightGBM", "svm": "Support vector machine",
              "naive_bayes": "Naive Bayes", "kmeans": "k-means", "pca": "PCA"}


def _classic(run: dict, run_dir: Path) -> dict[str, bytes]:
    from .bundle_runtime.classic_save import NOT_SAVED

    cfg = run["config"]
    algo = cfg.get("algo")
    if algo in NOT_SAVED:
        raise BundleError(f"{NOT_SAVED[algo]} has no model to export: it describes the rows it was given and has "
                          "no rule for new ones")
    model_dir = run_dir / "model"
    if not (model_dir / "classic.json").is_file():
        raise _retrain_first()
    meta = json.loads((model_dir / "classic.json").read_text(encoding="utf-8"))
    inp = meta.get("input", {"kind": "tabular"})
    tabular = inp["kind"] == "tabular"
    spec = None
    if tabular:
        if not (run_dir / "preprocess.json").is_file():
            raise _retrain_first()
        spec = json.loads((run_dir / "preprocess.json").read_text(encoding="utf-8"))
    files: dict[str, bytes] = {f"model/{p.name}": p.read_bytes() for p in sorted(model_dir.iterdir()) if p.is_file()}
    files.update({"classic_model.py": _runtime("classic_model.py"), "classic_save.py": _runtime("classic_save.py"),
                  "fit_tabular.py": _runtime("fit_tabular.py"), "predict.py": _runtime("classic_predict.py"),
                  "train.py": _runtime("classic_train.py")})
    recipe = cfg.get("recipe", {})
    cat = [c["name"] for c in spec["categorical"]] if spec else []
    files["train_config.json"] = _json({
        "algo": algo, "params": meta.get("params", cfg.get("params", {})), "task": meta["task"],
        "classes": meta.get("classes"), "target": inp.get("target"), "input": inp,
        "numeric": [c["name"] for c in spec["numeric"]] if spec else [], "categorical": cat,
        "onehot": (all(c.get("encoding") == "onehot" for c in spec["categorical"]) if cat
                   else recipe.get("encoding", "onehot") == "onehot"),
        "recipe": {"val": recipe.get("val", 0.15), "test": recipe.get("test", 0.15), "seed": recipe.get("seed", 0),
                   "stratify": recipe.get("stratify", True), "missing": recipe.get("missing", "median"),
                   "scaling": recipe.get("scaling", "standard")},
        "max_rows": cfg.get("max_rows", 20000),
    })
    req = ["numpy"]
    if algo == "xgboost":
        req.append("xgboost")
    if algo == "lightgbm":
        req.append("lightgbm")
    if tabular:
        files["preprocess.py"] = _runtime("preprocess.py")
        files["preprocess.json"] = _json(spec)
        req += ["pandas", "pyarrow  # Parquet files"]
    else:
        req.append("pillow  # image files")
    req.append("scikit-learn  # train.py only")
    files["requirements.txt"] = ("\n".join(req) + "\n").encode()
    files["README.md"] = _classic_readme(run, algo, meta, spec).encode()
    return files


def _classic_readme(run: dict, algo: str, meta: dict, spec: dict | None) -> str:
    name = ALGO_NAMES.get(algo, algo)
    task, kind = meta["task"], meta["kind"]
    target = meta.get("input", {}).get("target")
    title = f"{name}" + (f" predicting {target}" if target and task != "none" else "")
    if spec:
        cols = ", ".join(f"`{c['name']}`" for c in spec["numeric"] + spec["categorical"])
        inputs = (f"Rows with these columns: {cols}. Use the original values: `preprocess.py` applies the "
                  "preparation the lab learned (missing values, scaling, categories) from `preprocess.json`.")
        cli, data_arg = "python predict.py new_rows.csv", "data.csv"
    else:
        h, w, c = meta["input"]["shape"]
        inputs = f"Images, resized to {w}×{h} ({'grayscale' if c == 1 else 'color'}); pixels are divided by 255."
        cli, data_arg = "python predict.py photo.png", "images/  # one subfolder per class"
    if kind == "kmeans":
        outputs = f"The number of the nearest of the {meta['params'].get('k')} clusters."
    elif kind == "pca":
        outputs = "The coordinates of each row on the principal components (`predict` or `model.transform`)."
    elif task == "classification":
        cls = meta.get("classes") or []
        outputs = (f"One of {len(cls)} classes ({', '.join(map(str, cls[:12]))}{'…' if len(cls) > 12 else ''})."
                   + (" `predict_proba` gives the probability of each." if kind != "svm" else
                      " `predict_proba` gives the lab's confidence scores (the decision function squashed to [0, 1])."))
    else:
        outputs = "A number, in the target's units."
    metrics = _metrics_line(run)
    native = {"xgboost": "XGBoost's own JSON (`model/booster.json`)",
              "lightgbm": "LightGBM's own text format (`model/booster.txt`)"}.get(kind)
    stored = native or "`model/classic.json` (settings, class names) and `model/classic.npz` (the numbers it learned)"
    pre_row = ("| `preprocess.py`, `preprocess.json` | Raw rows to the numbers the model reads (numpy only) |\n"
               if spec else "")
    return f"""# {title}

Exported from ML Lab, run `{run['id']}`.{f' Results in the lab: {metrics}.' if metrics else ''}

**Input.** {inputs}

**Output.** {outputs}

The model is stored as {stored}. `classic_model.py` evaluates it with numpy alone: no pickle, and no
scikit-learn needed to predict.

## Use it

```bash
pip install -r requirements.txt
{cli}
```

```python
from predict import Predictor

p = Predictor()
print(p.predict(rows))
```

## Train it again

```bash
python train.py {data_arg}
```

It prepares the data and trains with the settings in `train_config.json` (the ones this run used) and writes a
complete copy of this folder with the new model to `retrained/`. With the same data the model comes out the same.

## Files

| File | What it is |
|---|---|
| `model/` | The trained model |
| `classic_model.py` | Reads `model/` and predicts |
| `predict.py` | `Predictor` for your code, and the command line |
| `train.py`, `train_config.json` | Training outside the lab, with this run's settings |
| `classic_save.py` | Writes `model/` (used by train.py) |
| `fit_tabular.py` | The lab's data preparation and train / validation / test split |
{pre_row}"""


# ------------------------------------------------------------------------------------------ sequences
DEFAULT_RECIPE = {"val": 0.15, "test": 0.15, "seed": 0, "stratify": True, "use_predefined_split": True}
IMAGE_FILES = "| `image_data.py`, `fit_tabular.py` | Reading images and the lab's train / validation / test split |\n"


def _seq(run: dict, run_dir: Path) -> dict[str, bytes]:
    from .nn.seq import SeqTrain

    meta = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    cfg = run["config"]
    mode = meta["mode"]
    if mode == "rows" and not meta.get("img_shape"):
        raise _retrain_first()
    column = meta.get("column") or cfg.get("column")
    if mode == "forecast" and not column:
        report = run_dir / "eval.json"
        column = json.loads(report.read_text(encoding="utf-8")).get("column") if report.is_file() else None
    model_meta = {**meta, "column": column, "run": run["id"]}
    files: dict[str, bytes] = {
        "seq_model.py": _runtime("seq_model.py"), "weights.pt": _weights(run_dir).read_bytes(),
        "predict.py": _runtime("seq_predict.py"), "train.py": _runtime("seq_train.py"),
        "model_meta.json": _json(model_meta),
        "train_config.json": _json({
            "mode": mode, "model": meta["model"], "train": SeqTrain.model_validate(cfg.get("train", {})).model_dump(),
            "window": cfg.get("window", meta["block"]), "max_rows": cfg.get("max_rows"), "seed": cfg.get("seed", 0),
            "column": column, "classes": meta.get("classes"), "img_shape": meta.get("img_shape"),
            "recipe": DEFAULT_RECIPE}),
    }
    req = ["torch>=2.6", "numpy"]
    if mode == "forecast":
        req += ["pandas", "pyarrow  # Parquet files"]
    if mode == "rows":
        files["image_data.py"] = _runtime("image_data.py")
        files["fit_tabular.py"] = _runtime("fit_tabular.py")
        req += ["pillow", "scikit-learn  # train.py only"]
    files["requirements.txt"] = ("\n".join(req) + "\n").encode()
    files["README.md"] = _seq_readme(run, model_meta).encode()
    return files


def _seq_readme(run: dict, m: dict) -> str:
    arch = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "transformer": "Transformer"}[m["model"]["arch"]]
    mode = m["mode"]
    if mode == "text":
        title = f"{arch} character-level language model"
        what = (f"It reads up to {m['block']} characters and gives the probability of the next one, over "
                f"{len(m['vocab'])} characters it knows. Generating text means picking a character from those "
                "probabilities, adding it and repeating.")
        use = 'python predict.py "Once upon a time" --chars 300 --temperature 0.8'
        code = 'print(p.generate("Once upon a time", chars=300, temperature=0.8))\nprint(p.next_char("Once upo"))'
        data = "text.txt"
    elif mode == "forecast":
        title = f"{arch} forecasting {m['column']}"
        what = (f"It reads the last {m['block']} values of `{m['column']}` and predicts the next one. Further ahead, "
                "each prediction is fed back in as if it had happened, so errors add up.")
        use = "python predict.py series.csv --steps 10"
        code = "print(p.predict_next(values))\nprint(p.forecast(values, steps=10))"
        data = "series.csv"
    else:
        h, w, c = m["img_shape"]
        title = f"{arch} image classifier, reading rows"
        what = (f"It reads a {w}×{h} image one row of pixels at a time ({h} steps of {c * w} values) and picks one "
                f"of {len(m['classes'])} classes.")
        use = "python predict.py photo.png"
        code = 'print(p.predict(["photo.png"]))'
        data = "images/  # one subfolder per class"
    metrics = _metrics_line(run)
    return f"""# {title}

Exported from ML Lab, run `{run['id']}`.{f' Results in the lab: {metrics}.' if metrics else ''}

{what}

## Use it

```bash
pip install -r requirements.txt
{use}
```

```python
from predict import Predictor

p = Predictor()
{code}
```

## Train it again

```bash
python train.py {data}
```

With the settings in `train_config.json`, the ones this run used. It writes a complete copy of this folder with
the new weights to `retrained/`. On the CPU, with the same data, the weights come out the same as in the lab.

## Files

| File | What it is |
|---|---|
| `seq_model.py` | The network (PyTorch) and text generation |
| `weights.pt` | The trained weights (`torch.load(..., weights_only=True)`) |
| `model_meta.json` | Window, vocabulary or classes, scaling |
| `predict.py` | `Predictor` for your code, and the command line |
| `train.py`, `train_config.json` | Training outside the lab, with this run's settings |
{IMAGE_FILES if mode == "rows" else ""}"""


# ------------------------------------------------------------------------------------------ autoencoders
def _vae(run: dict, run_dir: Path) -> dict[str, bytes]:
    meta = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    cfg = run["config"]
    files: dict[str, bytes] = {
        "vae_model.py": _runtime("vae_model.py"), "weights.pt": _weights(run_dir).read_bytes(),
        "predict.py": _runtime("vae_predict.py"), "train.py": _runtime("vae_train.py"),
        "image_data.py": _runtime("image_data.py"), "fit_tabular.py": _runtime("fit_tabular.py"),
        "model_meta.json": _json({**meta, "run": run["id"]}),
        "train_config.json": _json({
            "variant": meta["variant"], "latent": meta["latent"], "hidden": meta["hidden"], "shape": meta["shape"],
            "classes": meta.get("classes"), "beta": cfg.get("beta", 1.0), "epochs": cfg.get("epochs", 20),
            "lr": cfg.get("lr", 1e-3), "batch_size": cfg.get("batch_size", 256), "max_rows": cfg.get("max_rows"),
            "seed": cfg.get("seed", 0), "recipe": DEFAULT_RECIPE}),
        "requirements.txt": b"torch>=2.6\nnumpy\npillow\nscikit-learn  # train.py only\n",
    }
    c, h, w = meta["shape"]
    vae = meta["variant"] == "vae"
    name = "Variational autoencoder" if vae else "Autoencoder"
    s = run.get("summary") or {}
    result = f" Validation loss in the lab: {s['val_loss']:.4g}." if "val_loss" in s else ""
    files["README.md"] = f"""# {name}, {w}×{h} images, {meta['latent']} latent dimensions

Exported from ML Lab, run `{run['id']}`.{result}

The encoder squeezes each {w}×{h} {'grayscale' if c == 1 else 'color'} image into {meta['latent']} numbers (its point
in the latent space); the decoder turns any such point back into an image.
{'Being variational, points drawn from a standard normal distribution decode into new, plausible images.' if vae else
 'A plain autoencoder: decoding points far from where its training images landed gives odd images.'}

## Use it

```bash
pip install -r requirements.txt
python predict.py encode photo.png
python predict.py decode {' '.join(['0.5'] * meta['latent'])} --out decoded.png
python predict.py sample 16 --out samples.png
```

```python
from predict import Autoencoder

ae = Autoencoder()
z = ae.encode(["photo.png"])
ae.save_grid(ae.decode(z), "reconstructed.png")
```

## Train it again

```bash
python train.py images/   # one subfolder per class, or an .npz with images and labels
```

With the settings in `train_config.json`, the ones this run used. It writes a complete copy of this folder with
the new weights to `retrained/`. On the CPU, with the same images, the weights come out the same as in the lab.

## Files

| File | What it is |
|---|---|
| `vae_model.py` | Encoder and decoder (PyTorch) |
| `weights.pt` | The trained weights (`torch.load(..., weights_only=True)`) |
| `model_meta.json` | Image size, latent size, layers |
| `predict.py` | `Autoencoder` for your code, and the command line |
| `train.py`, `train_config.json` | Training outside the lab, with this run's settings |
{IMAGE_FILES}"""
    return files


# ------------------------------------------------------------------------------------------ reinforcement learning
def _rl(run: dict, run_dir: Path) -> dict[str, bytes]:
    from .jobs.rl import Config
    from .rl import envs

    if not (run_dir / "policy.pt").is_file():
        raise BundleError("this run has no saved agent")
    cfg = Config.model_validate(run["config"]).model_dump()
    env_cls = envs.ENVS[cfg["env"]]
    algo = {"dqn": "DQN (deep Q-network)", "ppo": "PPO (proximal policy optimization)",
            "neuro": "neuroevolution (a genetic algorithm over the weights)"}[cfg["algo"]]
    s = run.get("summary") or {}
    files = {
        "agents.py": (RUNTIME.parent / "rl" / "agents.py").read_bytes(),
        "envs.py": (RUNTIME.parent / "rl" / "envs.py").read_bytes(),
        "policy.pt": (run_dir / "policy.pt").read_bytes(),
        "play.py": _runtime("rl_play.py"), "train.py": _runtime("rl_train.py"),
        "train_config.json": _json(cfg),
        "requirements.txt": b"torch>=2.6\nnumpy\n",
    }
    net = f"{env_cls.OBS} → {' → '.join(map(str, cfg['hidden']))} → {len(env_cls.ACTIONS)}"
    result = f" Mean reward in the lab over 10 games: {s['eval_return']:.4g}." if "eval_return" in s else ""
    files["README.md"] = f"""# {envs.NAMES[cfg['env']]} agent, trained with {algo.split(' (')[0]}

Exported from ML Lab, run `{run['id']}`.{result}

The agent sees {env_cls.OBS} numbers ({', '.join(env_cls.FEATURES)}) and picks one of {len(env_cls.ACTIONS)} actions
({', '.join(env_cls.ACTIONS)}) with a network of {net} units, trained with {algo}.

## Use it

```bash
pip install -r requirements.txt
python play.py --games 5
```

```python
from play import load_agent

agent, Game = load_agent()
env = Game(seed=1)
obs, done = env.reset(), False
while not done:
    obs, reward, done = env.step(agent.act(obs))
```

To control your own game, give `agent.act` the same {env_cls.OBS} numbers, scaled as `envs.py` does.

## Train it again

```bash
python train.py
```

With the settings in `train_config.json`, the ones this run used. It writes a complete copy of this folder with
the new `policy.pt` to `retrained/`.

## Files

| File | What it is |
|---|---|
| `policy.pt` | The trained network (`torch.load(..., weights_only=True)`) |
| `play.py` | Loads the agent and plays |
| `agents.py` | The lab's DQN, PPO and neuroevolution code |
| `envs.py` | The lab's games (numpy only) |
| `train.py`, `train_config.json` | Training outside the lab, with this run's settings |
"""
    return files


# ------------------------------------------------------------------------------------------ public
BUILDERS = {"nn": _nn, "classic": _classic, "seq": _seq, "vae": _vae, "rl": _rl}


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
    order = ["README.md", "predict.py", "play.py", "model.py", "train.py"]
    return sorted(out, key=lambda f: (order.index(f["path"]) if f["path"] in order else len(order), f["path"]))
