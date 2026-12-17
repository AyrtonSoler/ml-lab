"""Trains the model again, outside ML Lab, the way the lab trained it.

    python train.py DATA [--out retrained]

DATA
    tables  a CSV, TSV or Parquet file with the same columns (the target column included, if the model has one)
    images  a folder with one subfolder per class, or an .npz file with `images` (N, H, W, C) uint8 and `labels`

train_config.json holds this run's settings: the algorithm and its parameters, and the data recipe (columns,
missing values, scaling, categories, validation and test shares, seed). Edit it to try other settings.

The result is a complete copy of this folder in --out with the new model/ (and preprocess.json), so
`python predict.py` there uses it. With the same data and settings the model comes out the same as in the lab.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CONFIG = json.loads((HERE / "train_config.json").read_text(encoding="utf-8"))


def sample_idx(n: int, k: int, seed: int) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False))


# ---------------------------------------------------------------------------------------------- data
def load_table(path: str, cfg: dict):
    import fit_tabular as F
    import pandas as pd

    r = cfg["recipe"]
    df = (pd.read_parquet(path) if path.endswith(".parquet")
          else pd.read_csv(path, sep="\t" if path.endswith((".tsv", ".tab")) else ","))
    if len(df) > cfg["max_rows"]:
        df = df.sample(cfg["max_rows"], random_state=r["seed"]).reset_index(drop=True)
    target, num, cat = cfg["target"], cfg["numeric"], cfg["categorical"]
    missing_cols = [c for c in [*num, *cat, *([target] if target else [])] if c not in df.columns]
    if missing_cols:
        sys.exit(f"{path} has no column {', '.join(missing_cols)}")
    work = df[[*num, *cat, *([target] if target else [])]]
    if target:
        work = work[work[target].notna()]
    if r["missing"] == "drop":
        work = work.dropna()
    y = None
    if cfg["task"] == "classification":
        index = {c: i for i, c in enumerate(cfg["classes"])}
        labels = work[target].astype("string")
        known = labels.isin(list(index))
        if not known.all():
            print(f"{int((~known).sum())} rows have a class the model does not know and are left out")
            work, labels = work[known.to_numpy()], labels[known]
        y = labels.map(index).to_numpy(np.int64)
    elif cfg["task"] == "regression":
        y = pd.to_numeric(work[target], errors="coerce").to_numpy(np.float32)
    work = work.reset_index(drop=True)
    splits = F.split_indices(len(work), y if cfg["task"] == "classification" else None, r["val"], r["test"],
                             r["seed"], r["stratify"])
    ct, spec = F.fit(work.iloc[splits["train"]], num, cat, r["missing"], r["scaling"], cfg["onehot"])
    X = {k: np.asarray(ct.transform(F.cast(work.iloc[ix], num, cat)), dtype=np.float32) for k, ix in splits.items()}
    Y = {k: y[ix] for k, ix in splits.items()} if y is not None else {}
    return X, Y, spec


def load_images(path: str, cfg: dict):
    import fit_tabular as F

    h, w, c = cfg["input"]["shape"]
    p = Path(path)
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        x, y = z["images"], z["labels"].astype(np.int64)
        if x.ndim == 3:
            x = x[..., None]
    else:
        from PIL import Image

        index = {name: i for i, name in enumerate(cfg["classes"])}
        xs, ys = [], []
        for sub in sorted(q for q in p.iterdir() if q.is_dir() and q.name in index):
            for f in sorted(sub.iterdir()):
                try:
                    img = Image.open(f).convert("L" if c == 1 else "RGB").resize((w, h))
                except OSError:
                    continue
                a = np.asarray(img, dtype=np.uint8)
                xs.append(a[:, :, None] if a.ndim == 2 else a)
                ys.append(index[sub.name])
        x, y = np.stack(xs), np.asarray(ys, dtype=np.int64)
    if x.shape[1:] != (h, w, c):
        sys.exit(f"the images are {x.shape[1:]}, the model reads {(h, w, c)} (height, width, channels)")
    r = cfg["recipe"]
    idx = np.arange(len(y))
    if len(idx) > cfg["max_rows"]:
        from sklearn.model_selection import train_test_split

        idx, _ = F.tts(train_test_split, idx, y, len(idx) - cfg["max_rows"], r["seed"])
        idx = np.sort(idx)
    ys = y[idx]
    splits = F.split_indices(len(idx), ys if r["stratify"] else None, r["val"], r["test"], r["seed"], r["stratify"])
    flat = np.asarray(x[idx], dtype=np.float32).reshape(len(idx), -1) / 255.0
    return {k: flat[v] for k, v in splits.items() if len(v)}, {k: ys[v] for k, v in splits.items() if len(v)}, None


# ---------------------------------------------------------------------------------------------- algorithms
class Fitted:
    """What classic_save needs: the estimator, plus the polynomial step, the booster or the centroids."""

    def __init__(self, model, pre=None, raw=None):
        self.model, self.pre, self.raw = model, pre, raw


class GDModel:
    def __init__(self, W, b):
        self.W, self.b = W, b


def poly_step(X, degree: int):
    if degree == 1:
        return None
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    return make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler()).fit(X)


def gradient_descent(X, y, p: dict, logistic: bool, n_classes: int, seed: int) -> Fitted:
    """Linear or softmax regression by (mini-batch) gradient descent, with optional L1 / L2 penalty."""
    rng = np.random.default_rng(seed)
    pre = poly_step(X, p["degree"])
    Xtr = pre.transform(X).astype(np.float32) if pre is not None else X
    n, d = Xtr.shape
    k = max(n_classes, 2) if logistic else 1
    W, b = np.zeros((d, k)), np.zeros(k)
    Y = np.eye(k)[y] if logistic else y.reshape(-1, 1)

    def forward(A):
        z = A @ W + b
        if not logistic:
            return z
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    bs = n if p["batch_size"] == 0 else min(p["batch_size"], n)
    for _epoch in range(p["epochs"]):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            i = order[s: s + bs]
            g = (forward(Xtr[i]) - Y[i]) / len(i)
            gW = Xtr[i].T @ g
            if p["penalty"] == "l2":
                gW += p["alpha"] * W
            elif p["penalty"] == "l1":
                gW += p["alpha"] * np.sign(W)
            W -= p["lr"] * gW
            b -= p["lr"] * g.sum(0)
        if not np.all(np.isfinite(W)):
            sys.exit("the weights blew up (NaN or inf). Try a lower learning rate in train_config.json")
    return Fitted(GDModel(W, b), pre)


def fit(algo: str, p: dict, X, y, classification: bool, n_classes: int, seed: int) -> Fitted:
    n_jobs = 4
    if algo in ("linear", "logistic"):
        if algo == "logistic" or p["solver"] == "gd":
            return gradient_descent(X, y, p, algo == "logistic", n_classes, seed)
        from sklearn.linear_model import Lasso, LinearRegression, Ridge

        pre = poly_step(X, p["degree"])
        m = (LinearRegression() if p["penalty"] == "none" or p["alpha"] == 0
             else Ridge(alpha=p["alpha"]) if p["penalty"] == "l2" else Lasso(alpha=p["alpha"], max_iter=5000))
        return Fitted(m.fit(pre.transform(X) if pre is not None else X, y), pre)
    if algo == "knn":
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

        cls = KNeighborsClassifier if classification else KNeighborsRegressor
        return Fitted(cls(n_neighbors=min(p["k"], len(X)), weights=p["weights"], metric=p["metric"]).fit(X, y))
    if algo == "tree":
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

        if classification:
            m = DecisionTreeClassifier(max_depth=p["max_depth"], criterion=p["criterion"],
                                       min_samples_leaf=p["min_samples_leaf"], random_state=seed)
        else:
            m = DecisionTreeRegressor(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                      random_state=seed)
        return Fitted(m.fit(X, y))
    if algo == "random_forest":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        cls = RandomForestClassifier if classification else RandomForestRegressor
        m = cls(n_estimators=0, max_depth=p["max_depth"], max_features=None if p["max_features"] == "all"
                else p["max_features"], min_samples_leaf=p["min_samples_leaf"], bootstrap=p["bootstrap"],
                warm_start=True, random_state=seed, n_jobs=n_jobs)
        n, chunk = 0, max(1, p["n_estimators"] // 40)
        while n < p["n_estimators"]:  # grown in steps, as the lab draws them
            n = min(p["n_estimators"], n + (1 if n < 10 else chunk))
            m.set_params(n_estimators=n)
            m.fit(X, y)
        return Fitted(m)
    if algo == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

        cls = GradientBoostingClassifier if classification else GradientBoostingRegressor
        m = cls(n_estimators=1, learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                subsample=p["subsample"], warm_start=True, random_state=seed)
        n, chunk = 0, max(1, p["n_estimators"] // 60)
        while n < p["n_estimators"]:
            n = min(p["n_estimators"], n + chunk)
            m.set_params(n_estimators=n)
            m.fit(X, y)
        return Fitted(m)
    if algo == "xgboost":
        import xgboost as xgb

        params = {"eta": p["learning_rate"], "max_depth": p["max_depth"], "subsample": p["subsample"],
                  "colsample_bytree": p["colsample_bytree"], "lambda": p["reg_lambda"], "alpha": p["reg_alpha"],
                  "seed": seed, "nthread": n_jobs, "tree_method": "hist", "device": "cpu"}
        if classification:
            params.update({"objective": "multi:softprob", "num_class": n_classes} if n_classes > 2
                          else {"objective": "binary:logistic"})
        else:
            params["objective"] = "reg:squarederror"
        return Fitted(None, raw=xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=p["n_estimators"]))
    if algo == "lightgbm":
        import lightgbm as lgb

        params = {"learning_rate": p["learning_rate"], "num_leaves": p["num_leaves"], "max_depth": p["max_depth"],
                  "feature_fraction": p["feature_fraction"], "bagging_fraction": p["bagging_fraction"],
                  "bagging_freq": 1 if p["bagging_fraction"] < 1 else 0, "min_child_samples": p["min_child_samples"],
                  "seed": seed, "verbose": -1, "num_threads": n_jobs}
        if classification:
            params.update({"objective": "multiclass", "num_class": n_classes} if n_classes > 2
                          else {"objective": "binary"})
        else:
            params["objective"] = "regression"
        data = lgb.Dataset(X, label=y, free_raw_data=False)
        return Fitted(None, raw=lgb.train(params, data, num_boost_round=p["n_estimators"]))
    if algo == "svm":
        from sklearn.svm import SVC, SVR

        idx = sample_idx(len(X), p["max_train"], seed)  # SVM time grows with the square of the rows
        kw = {"C": p["C"], "kernel": p["kernel"], "gamma": "scale" if p["gamma"] is None else p["gamma"],
              "degree": p["degree"]}
        m = SVC(decision_function_shape="ovr", random_state=seed, **kw) if classification else SVR(**kw)
        return Fitted(m.fit(X[idx], y[idx]))
    if algo == "naive_bayes":
        from sklearn.naive_bayes import GaussianNB

        return Fitted(GaussianNB(var_smoothing=p["var_smoothing"]).fit(X, y))
    if algo == "kmeans":
        from sklearn.cluster import kmeans_plusplus

        A = X.astype(np.float64)
        rng = np.random.default_rng(seed)
        k = min(p["k"], len(A))
        C = (kmeans_plusplus(A, k, random_state=seed)[0] if p["init"] == "k-means++"
             else A[rng.choice(len(A), k, replace=False)].copy())
        for _ in range(p["max_iter"]):  # assign each row to its nearest centroid, move centroids to the mean
            labels = ((A[:, None, :] - C[None, :, :]) ** 2).sum(-1).argmin(1)
            new = np.array([A[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)])
            shift = float(np.sqrt(((new - C) ** 2).sum(1)).max())
            C = new
            if shift <= p["tol"]:
                break
        return Fitted(None, raw=C)
    if algo == "pca":
        from sklearn.decomposition import PCA

        return Fitted(PCA(min(p["n_components"], X.shape[1], len(X)), random_state=seed).fit(X))
    sys.exit(f"{algo} cannot be trained here")


def scores(model_dir: Path, X: dict, Y: dict, task: str) -> dict:
    from classic_model import ClassicModel

    m = ClassicModel.load(model_dir)
    out = {}
    if m.kind in ("kmeans", "pca"):  # clusters and coordinates have no right answer to score against
        return out
    for split in ("val", "test"):
        if split not in X or split not in Y:
            continue
        pred = m.predict(X[split])
        if task == "classification":
            out[f"{split}_accuracy"] = round(float((pred == Y[split]).mean()), 4)
        elif task == "regression":
            y = Y[split]
            ss = float(((y - y.mean()) ** 2).sum()) or 1.0
            out[f"{split}_r2"] = round(1 - float(((y - pred) ** 2).sum()) / ss, 4)
    return out


def main() -> None:
    import classic_save

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", default=str(HERE / "retrained"), help="folder for the new model (default: retrained)")
    a = ap.parse_args()
    cfg = CONFIG
    image = cfg["input"]["kind"] == "image"
    X, Y, spec = load_images(a.data, cfg) if image else load_table(a.data, cfg)
    classification = cfg["task"] == "classification"
    n_classes = len(cfg["classes"] or [])
    print(f"{cfg['algo']}: {len(X['train'])} training rows, {X['train'].shape[1]} features")
    f = fit(cfg["algo"], cfg["params"], X["train"], Y.get("train"), classification, n_classes, cfg["recipe"]["seed"])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for src in HERE.iterdir():
        if src.is_file() and (src.suffix in (".py", ".txt", ".md") or src.name == "train_config.json"):
            if src.resolve() != (out / src.name).resolve():
                shutil.copy2(src, out / src.name)
    if (out / "model").exists():
        shutil.rmtree(out / "model")
    classic_save.save_model(cfg["algo"], f.model, out / "model", task=cfg["task"], classes=cfg["classes"],
                            n_features=int(X["train"].shape[1]), params=cfg["params"], first_row=X["train"][:1],
                            pre=f.pre, raw=f.raw, feature_names=spec["features_out"] if spec else None,
                            input_info=cfg["input"])
    if spec is not None:
        (out / "preprocess.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(json.dumps(scores(out / "model", X, Y, cfg["task"])))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
