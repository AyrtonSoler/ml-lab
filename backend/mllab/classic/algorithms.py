"""Classic ML algorithm registry. Each algorithm declares its parameter schema (validated, bounded) and runs as
a sequence of *visible steps*: epochs, iterations, depth levels, trees or boosting rounds.

Heavy libraries are imported inside each algorithm, never at module level: on macOS PyTorch (t-SNE) and
XGBoost/LightGBM ship different OpenMP runtimes that deadlock or crash when loaded into the same process. Every
job runs in its own process, so a job only ever loads the runtime its algorithm needs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from .ctx import Ctx
from .data import sample_idx

Task = Literal["classification", "regression", "none"]


# Shown under "More settings" in the form; everything else is on the first screen.
ADVANCED = {"advanced": True}


class P(BaseModel):
    model_config = {"extra": "forbid"}


@dataclass
class Result:
    model: Any = None
    predict: Callable[[np.ndarray], np.ndarray] | None = None
    proba: Callable[[np.ndarray], np.ndarray] | None = None
    labels: np.ndarray | None = None  # clustering
    embedding: dict | None = None  # dimensionality reduction
    importance_names: list[str] | None = None
    extra: dict = field(default_factory=dict)
    raw: Any = None  # what describe.py draws in "The model" when `model` is a wrapper (boosters, centroids)
    pre: Any = None  # a fitted feature step applied before `model` (polynomial features + scaling), for saving


@dataclass(frozen=True)
class Algo:
    key: str
    name: str
    family: str  # regression | classification | supervised | clustering | dimred
    tasks: frozenset[str]
    description: str
    params: type[P]
    run: Callable[[Ctx], Result]
    default_delay_ms: int = 0
    gpu: bool = False


def _score(ctx: Ctx, pred: np.ndarray, y: np.ndarray) -> float:
    if ctx.classification:
        return float((pred.astype(int) == y).mean())
    ss = float(((y - y.mean()) ** 2).sum()) or 1.0
    return 1.0 - float(((y - pred) ** 2).sum()) / ss


SCORE_ROWS = 2000  # live scores use a fixed sample: cheap enough to compute at every visible step


def _scores(ctx: Ctx, predict: Callable) -> dict[str, float | None]:
    key = "acc" if ctx.classification else "r2"
    i = sample_idx(len(ctx.Xtr), SCORE_ROWS, ctx.seed)
    out = {f"train_{key}": _score(ctx, predict(ctx.Xtr[i]), ctx.ytr[i])}
    if ctx.Xva is not None:
        j = sample_idx(len(ctx.Xva), SCORE_ROWS, ctx.seed)
        out[f"val_{key}"] = _score(ctx, predict(ctx.Xva[j]), ctx.yva[j])
    return out


# ============================================================================ gradient-descent linear models
class LinearP(P):
    solver: Literal["gd", "exact"] = Field("gd", description="Gradient descent (step by step) or the exact solution")
    degree: int = Field(1, ge=1, le=8, description="Polynomial degree (1 = straight line or plane)")
    penalty: Literal["none", "l2", "l1"] = Field("none", description="Regularization", json_schema_extra=ADVANCED)
    alpha: float = Field(0.0, ge=0, le=10, description="Regularization strength", json_schema_extra=ADVANCED)
    lr: float = Field(0.05, gt=0, le=2, description="Learning rate")
    epochs: int = Field(300, ge=1, le=5000, description="Epochs")
    batch_size: int = Field(
        0, ge=0, le=8192, description="Batch size (0 = all rows at once)", json_schema_extra=ADVANCED
    )


class LogisticP(LinearP):
    solver: Literal["gd"] = Field("gd", description="Gradient descent")


def _poly(ctx: Ctx, degree: int):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    if degree == 1:
        return None, ctx.data.feature_names
    pipe = make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler()).fit(ctx.Xtr)
    names = list(pipe[0].get_feature_names_out(ctx.data.feature_names))
    return pipe, names


class _LinearModel:
    """Tiny holder so evaluation can read coefficients, and saving can read the whole model."""

    def __init__(self, coef: np.ndarray, W: np.ndarray | None = None, b: np.ndarray | None = None,
                 logistic: bool = False):
        self.coef_ = coef
        self.W, self.b, self.logistic = W, b, logistic


def _gd(ctx: Ctx, p: LinearP, logistic: bool) -> Result:
    rng = np.random.default_rng(ctx.seed)
    poly, names = _poly(ctx, p.degree)
    tf = (lambda X: poly.transform(X).astype(np.float32)) if poly is not None else (lambda X: X)
    Xtr, ytr = tf(ctx.Xtr), ctx.ytr
    Xva = tf(ctx.Xva) if ctx.Xva is not None else None
    n, d = Xtr.shape
    k = max(ctx.n_classes, 2) if logistic else 1
    W = np.zeros((d, k), dtype=np.float64)
    b = np.zeros(k)
    Y = np.eye(k)[ytr] if logistic else ytr.reshape(-1, 1)

    def forward(X):
        z = X @ W + b
        if not logistic:
            return z
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def loss_of(X, Yt):
        out = forward(X)
        if logistic:
            data_loss = -np.mean(np.sum(Yt * np.log(np.clip(out, 1e-12, 1)), axis=1))
        else:
            data_loss = 0.5 * np.mean((out - Yt) ** 2)
        reg = p.alpha * (np.sum(W * W) / 2 if p.penalty == "l2" else np.sum(np.abs(W)) if p.penalty == "l1" else 0)
        return data_loss + reg

    def predict(X):
        out = forward(tf(X))
        return out.argmax(1) if logistic else out[:, 0]

    def proba(X):
        return forward(tf(X))

    bs = n if p.batch_size == 0 else min(p.batch_size, n)
    for epoch in range(1, p.epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            i = order[s : s + bs]
            out = forward(Xtr[i])
            g = (out - Y[i]) / len(i)
            gW = Xtr[i].T @ g
            if p.penalty == "l2":
                gW += p.alpha * W
            elif p.penalty == "l1":
                gW += p.alpha * np.sign(W)
            W -= p.lr * gW
            b -= p.lr * g.sum(0)
        if not np.all(np.isfinite(W)):
            raise ValueError("the weights blew up (NaN or inf). Try a lower learning rate")
        vals = {"train_loss": loss_of(Xtr, Y)}
        if Xva is not None:
            vals["val_loss"] = loss_of(Xva, np.eye(k)[ctx.yva] if logistic else ctx.yva.reshape(-1, 1))
        if epoch % max(1, p.epochs // 200) == 0 or epoch == p.epochs:
            vals.update(_scores(ctx, predict))
        ctx.metric(epoch, **vals)
        ctx.frame(epoch, predict, proba if logistic else None, label=f"epoch {epoch}")
        ctx.step(force_wait=epoch % max(1, p.epochs // 100) == 0)
    ctx.frame(p.epochs, predict, proba if logistic else None, force=True, label="final")
    coef = W if logistic else W[:, 0]
    return Result(
        _LinearModel(coef.T if logistic else coef, W, b, logistic),
        predict,
        proba if logistic else None,
        importance_names=names,
        extra={"weights": np.round(coef, 5).tolist()[:50], "bias": np.round(b, 5).tolist()},
        pre=poly,
    )


def run_linear(ctx: Ctx) -> Result:
    p: LinearP = ctx.p
    if p.solver == "gd":
        return _gd(ctx, p, logistic=False)
    from sklearn.linear_model import Lasso, LinearRegression, Ridge

    poly, names = _poly(ctx, p.degree)
    tf = (lambda X: poly.transform(X)) if poly is not None else (lambda X: X)
    m = (
        LinearRegression()
        if p.penalty == "none" or p.alpha == 0
        else Ridge(alpha=p.alpha)
        if p.penalty == "l2"
        else Lasso(alpha=p.alpha, max_iter=5000)
    )
    m.fit(tf(ctx.Xtr), ctx.ytr)

    def predict(X):
        return m.predict(tf(X))

    ctx.metric(1, **_scores(ctx, predict))
    ctx.frame(1, predict, force=True, label="exact solution")
    return Result(m, predict, importance_names=names, extra={"intercept": float(m.intercept_)}, pre=poly)


def run_logistic(ctx: Ctx) -> Result:
    return _gd(ctx, ctx.p, logistic=True)


# ============================================================================ KNN
class KnnP(P):
    k: int = Field(5, ge=1, le=200, description="Neighbors (k)")
    weights: Literal["uniform", "distance"] = Field(
        "uniform", description="How each neighbor's vote is weighted", json_schema_extra=ADVANCED
    )
    metric: Literal["euclidean", "manhattan", "chebyshev"] = Field(
        "euclidean", description="Distance", json_schema_extra=ADVANCED
    )
    sweep: bool = Field(True, description="Try every k from 1 to the max, to see over- and underfitting")
    k_max: int = Field(30, ge=2, le=100, description="Largest k to try", json_schema_extra=ADVANCED)


def run_knn(ctx: Ctx) -> Result:
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    p: KnnP = ctx.p
    cls = KNeighborsClassifier if ctx.classification else KNeighborsRegressor
    n = len(ctx.Xtr)

    def make(k):
        return cls(n_neighbors=min(k, n), weights=p.weights, metric=p.metric, n_jobs=ctx.n_jobs).fit(ctx.Xtr, ctx.ytr)

    best = None
    if p.sweep:
        for k in range(1, min(p.k_max, n) + 1):
            m = make(k)
            sc = _scores(ctx, m.predict)
            ctx.metric(k, **sc)
            ctx.frame(k, m.predict, m.predict_proba if ctx.classification else None, label=f"k = {k}")
            v = sc.get("val_acc", sc.get("val_r2"))
            if v is not None and (best is None or v > best[1]):
                best = (k, v)
            ctx.step()
    m = make(p.k)
    ctx.frame(p.k, m.predict, m.predict_proba if ctx.classification else None, force=True, label=f"final k = {p.k}")
    return Result(
        m,
        m.predict,
        m.predict_proba if ctx.classification else None,
        extra={"best_k": best[0] if best else None, "best_val": best[1] if best else None},
    )


# ============================================================================ trees and ensembles
class TreeP(P):
    max_depth: int = Field(6, ge=1, le=30, description="Max depth")
    criterion: Literal["gini", "entropy"] = Field(
        "gini", description="Split criterion (classification)", json_schema_extra=ADVANCED
    )
    min_samples_leaf: int = Field(1, ge=1, le=500, description="Min rows per leaf", json_schema_extra=ADVANCED)
    grow: bool = Field(True, description="Grow one level at a time, up to the max depth")


def export_tree(tree, names: list[str], classes: list[str] | None, max_nodes: int = 255,
                unscale: dict[str, tuple[float, float]] | None = None) -> dict:
    """The tree as plain nodes. With `unscale`, split thresholds are given in the column's original units."""
    t = tree.tree_
    unscale = unscale or {}

    def threshold(i: int) -> float:
        name = names[t.feature[i]] if t.feature[i] < len(names) else ""
        a, b = unscale.get(name, (1.0, 0.0))
        v = a * float(t.threshold[i]) + b
        return float(f"{v:.4g}")

    nodes = []
    stack = [(0, 0)]
    while stack and len(nodes) < max_nodes:
        i, depth = stack.pop()
        leaf = t.children_left[i] == -1
        val = t.value[i]
        if classes is not None:
            dist = (val[0] / (val[0].sum() or 1)).round(3).tolist()
            pred = classes[int(np.argmax(val[0]))] if classes else str(int(np.argmax(val[0])))
        else:
            dist, pred = None, round(float(val[0][0]), 4)
        nodes.append(
            {
                "id": int(i),
                "depth": depth,
                "leaf": bool(leaf),
                "samples": int(t.n_node_samples[i]),
                "impurity": round(float(t.impurity[i]), 4),
                "prediction": pred,
                "dist": dist,
                "feature": None if leaf else names[t.feature[i]] if t.feature[i] < len(names) else str(t.feature[i]),
                "threshold": None if leaf else threshold(i),
                "left": None if leaf else int(t.children_left[i]),
                "right": None if leaf else int(t.children_right[i]),
            }
        )
        if not leaf:
            stack.append((t.children_right[i], depth + 1))
            stack.append((t.children_left[i], depth + 1))
    return {
        "nodes": nodes,
        "truncated": len(nodes) >= max_nodes,
        "depth": int(tree.get_depth()),
        "leaves": int(tree.get_n_leaves()),
    }


def run_tree(ctx: Ctx) -> Result:
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    p: TreeP = ctx.p

    def make(depth):
        if ctx.classification:
            return DecisionTreeClassifier(
                max_depth=depth, criterion=p.criterion, min_samples_leaf=p.min_samples_leaf, random_state=ctx.seed
            ).fit(ctx.Xtr, ctx.ytr)
        return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=p.min_samples_leaf, random_state=ctx.seed).fit(
            ctx.Xtr, ctx.ytr
        )

    m = None
    for depth in range(1, p.max_depth + 1) if p.grow else [p.max_depth]:
        m = make(depth)
        ctx.metric(depth, **_scores(ctx, m.predict), leaves=m.get_n_leaves())
        ctx.frame(
            depth, m.predict, m.predict_proba if ctx.classification else None, force=True, label=f"depth {depth}"
        )
        ctx.tel.send("tree", export_tree(m, ctx.data.feature_names, ctx.data.classes if ctx.classification else None,
                                         unscale=ctx.data.unscale))
        ctx.step()
        if m.get_depth() < depth:  # the tree stopped growing: nothing left to split
            break
    return Result(
        m,
        m.predict,
        m.predict_proba if ctx.classification else None,
        extra={"depth": int(m.get_depth()), "leaves": int(m.get_n_leaves())},
    )


class ForestP(P):
    n_estimators: int = Field(100, ge=1, le=1000, description="Trees")
    max_depth: int | None = Field(None, ge=1, le=50, description="Max depth (empty = no limit)")
    max_features: Literal["sqrt", "log2", "all"] = Field(
        "sqrt", description="Features tried at each split", json_schema_extra=ADVANCED
    )
    min_samples_leaf: int = Field(1, ge=1, le=500, description="Min rows per leaf", json_schema_extra=ADVANCED)
    bootstrap: bool = Field(True, description="Sample rows with replacement (bagging)", json_schema_extra=ADVANCED)


def run_forest(ctx: Ctx) -> Result:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    p: ForestP = ctx.p
    cls = RandomForestClassifier if ctx.classification else RandomForestRegressor
    m = cls(
        n_estimators=0,
        max_depth=p.max_depth,
        max_features=None if p.max_features == "all" else p.max_features,
        min_samples_leaf=p.min_samples_leaf,
        bootstrap=p.bootstrap,
        warm_start=True,
        random_state=ctx.seed,
        n_jobs=ctx.n_jobs,
    )
    chunk = max(1, p.n_estimators // 40)
    n = 0
    while n < p.n_estimators:
        n = min(p.n_estimators, n + (1 if n < 10 else chunk))
        m.set_params(n_estimators=n)
        m.fit(ctx.Xtr, ctx.ytr)
        ctx.metric(n, **_scores(ctx, m.predict))
        ctx.frame(n, m.predict, m.predict_proba if ctx.classification else None, label=f"{n} trees")
        ctx.step()
    ctx.frame(n, m.predict, m.predict_proba if ctx.classification else None, force=True, label=f"{n} trees")
    return Result(m, m.predict, m.predict_proba if ctx.classification else None)


class BoostP(P):
    n_estimators: int = Field(200, ge=1, le=2000, description="Rounds (trees)")
    learning_rate: float = Field(0.1, gt=0, le=1, description="Learning rate (shrinkage)")
    max_depth: int = Field(3, ge=1, le=16, description="Depth of each tree")
    subsample: float = Field(1.0, gt=0, le=1, description="Share of rows used per round", json_schema_extra=ADVANCED)


def run_gboost(ctx: Ctx) -> Result:
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    p: BoostP = ctx.p
    cls = GradientBoostingClassifier if ctx.classification else GradientBoostingRegressor
    m = cls(
        n_estimators=1,
        learning_rate=p.learning_rate,
        max_depth=p.max_depth,
        subsample=p.subsample,
        warm_start=True,
        random_state=ctx.seed,
    )
    chunk = max(1, p.n_estimators // 60)
    n = 0
    while n < p.n_estimators:
        n = min(p.n_estimators, n + chunk)
        m.set_params(n_estimators=n)
        m.fit(ctx.Xtr, ctx.ytr)
        ctx.metric(n, train_loss=float(m.train_score_[-1]), **_scores(ctx, m.predict))
        ctx.frame(n, m.predict, m.predict_proba if ctx.classification else None, label=f"round {n}")
        ctx.step()
    ctx.frame(n, m.predict, m.predict_proba if ctx.classification else None, force=True, label=f"round {n}")
    return Result(m, m.predict, m.predict_proba if ctx.classification else None)


class XgbP(BoostP):
    n_estimators: int = Field(300, ge=1, le=5000, description="Rounds (trees)")
    max_depth: int = Field(6, ge=0, le=16, description="Depth of each tree (0 = no limit)")
    colsample_bytree: float = Field(
        1.0, gt=0, le=1, description="Share of columns used per tree", json_schema_extra=ADVANCED
    )
    reg_lambda: float = Field(1.0, ge=0, le=100, description="L2 regularization", json_schema_extra=ADVANCED)
    reg_alpha: float = Field(0.0, ge=0, le=100, description="L1 regularization", json_schema_extra=ADVANCED)
    use_gpu: bool = Field(False, description="Train on the GPU (CUDA)")


class _ProbaModel:
    def __init__(self, predict, proba, importances=None):
        self.predict, self.predict_proba = predict, proba
        if importances is not None:
            self.feature_importances_ = importances


def run_xgboost(ctx: Ctx) -> Result:
    import xgboost as xgb

    from ..telemetry import StopJob

    p: XgbP = ctx.p
    k = ctx.n_classes
    params: dict[str, Any] = {
        "eta": p.learning_rate,
        "max_depth": p.max_depth,
        "subsample": p.subsample,
        "colsample_bytree": p.colsample_bytree,
        "lambda": p.reg_lambda,
        "alpha": p.reg_alpha,
        "seed": ctx.seed,
        "nthread": ctx.n_jobs,
        "tree_method": "hist",
        "device": "cuda" if p.use_gpu and ctx.device == "cuda" else "cpu",
    }
    if ctx.classification:
        params.update(
            {"objective": "multi:softprob", "num_class": k, "eval_metric": "mlogloss"}
            if k > 2
            else {"objective": "binary:logistic", "eval_metric": "logloss"}
        )
    else:
        params.update(objective="reg:squarederror", eval_metric="rmse")
    dtr = xgb.DMatrix(ctx.Xtr, label=ctx.ytr)
    evals = [(dtr, "train")]
    if ctx.Xva is not None:
        evals.append((xgb.DMatrix(ctx.Xva, label=ctx.yva), "val"))

    def to_proba(raw):
        return raw if raw.ndim == 2 else np.c_[1 - raw, raw]

    def predictors(booster, upto):
        def proba(X):
            return to_proba(booster.predict(xgb.DMatrix(X), iteration_range=(0, upto)))

        def predict(X):
            raw = booster.predict(xgb.DMatrix(X), iteration_range=(0, upto))
            return to_proba(raw).argmax(1) if ctx.classification else raw

        return predict, proba

    class Live(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            vals = {
                f"{name}_{metric}": float(hist[-1]) for name, ms in evals_log.items() for metric, hist in ms.items()
            }
            it = epoch + 1
            if it % max(1, p.n_estimators // 100) == 0 or it == p.n_estimators:
                pr, pb = predictors(model, it)
                vals.update(_scores(ctx, pr))
                ctx.frame(it, pr, pb if ctx.classification else None, label=f"round {it}")
            ctx.metric(it, **vals)
            try:
                ctx.step(force_wait=it % max(1, p.n_estimators // 100) == 0)
            except StopJob:
                raise
            return False

    booster = xgb.train(
        params, dtr, num_boost_round=p.n_estimators, evals=evals, callbacks=[Live()], verbose_eval=False
    )
    predict, proba = predictors(booster, p.n_estimators)
    ctx.frame(p.n_estimators, predict, proba if ctx.classification else None, force=True, label="final")
    gain = booster.get_score(importance_type="gain")
    imp = np.array([gain.get(f"f{i}", 0.0) for i in range(ctx.Xtr.shape[1])])
    model = _ProbaModel(predict, proba, imp / (imp.sum() or 1))
    extra = {"device": params["device"]}
    return Result(model, predict, proba if ctx.classification else None, extra=extra, raw=booster)


class LgbmP(P):
    n_estimators: int = Field(300, ge=1, le=5000, description="Rounds (trees)")
    learning_rate: float = Field(0.1, gt=0, le=1, description="Learning rate")
    num_leaves: int = Field(31, ge=2, le=1024, description="Leaves per tree")
    max_depth: int = Field(-1, ge=-1, le=32, description="Max depth (-1 = no limit)", json_schema_extra=ADVANCED)
    feature_fraction: float = Field(
        1.0, gt=0, le=1, description="Share of columns used per tree", json_schema_extra=ADVANCED
    )
    bagging_fraction: float = Field(
        1.0, gt=0, le=1, description="Share of rows used per tree", json_schema_extra=ADVANCED
    )
    min_child_samples: int = Field(20, ge=1, le=1000, description="Min rows per leaf", json_schema_extra=ADVANCED)


def run_lightgbm(ctx: Ctx) -> Result:
    import lightgbm as lgb

    p: LgbmP = ctx.p
    k = ctx.n_classes
    params: dict[str, Any] = {
        "learning_rate": p.learning_rate,
        "num_leaves": p.num_leaves,
        "max_depth": p.max_depth,
        "feature_fraction": p.feature_fraction,
        "bagging_fraction": p.bagging_fraction,
        "bagging_freq": 1 if p.bagging_fraction < 1 else 0,
        "min_child_samples": p.min_child_samples,
        "seed": ctx.seed,
        "verbose": -1,
        "num_threads": ctx.n_jobs,
    }
    if ctx.classification:
        params.update({"objective": "multiclass", "num_class": k} if k > 2 else {"objective": "binary"})
    else:
        params["objective"] = "regression"
    dtr = lgb.Dataset(ctx.Xtr, label=ctx.ytr, free_raw_data=False)
    sets, names = [dtr], ["train"]
    if ctx.Xva is not None:
        sets.append(lgb.Dataset(ctx.Xva, label=ctx.yva, reference=dtr))
        names.append("val")

    def to_proba(raw):
        return raw if raw.ndim == 2 else np.c_[1 - raw, raw]

    # Predictions must use the same thread count as training: with MSVC's OpenMP (Windows) a different team size
    # between predict and the next boosting round made every round ~14x slower (MNIST: 0.08 s -> 1.1 s).
    def predictors(booster, upto):
        def proba(X):
            return to_proba(booster.predict(X, num_iteration=upto, num_threads=ctx.n_jobs))

        def predict(X):
            raw = booster.predict(X, num_iteration=upto, num_threads=ctx.n_jobs)
            return to_proba(raw).argmax(1) if ctx.classification else raw

        return predict, proba

    def live(env):
        it = env.iteration + 1
        vals = {f"{d}_{m}": float(v) for d, m, v, *_ in env.evaluation_result_list}
        if it % max(1, p.n_estimators // 100) == 0 or it == p.n_estimators:
            pr, pb = predictors(env.model, it)
            vals.update(_scores(ctx, pr))
            ctx.frame(it, pr, pb if ctx.classification else None, label=f"round {it}")
        ctx.metric(it, **vals)
        ctx.step(force_wait=it % max(1, p.n_estimators // 100) == 0)

    booster = lgb.train(
        params, dtr, num_boost_round=p.n_estimators, valid_sets=sets, valid_names=names, callbacks=[live]
    )
    predict, proba = predictors(booster, p.n_estimators)
    ctx.frame(p.n_estimators, predict, proba if ctx.classification else None, force=True, label="final")
    imp = booster.feature_importance(importance_type="gain").astype(float)
    model = _ProbaModel(predict, proba, imp / (imp.sum() or 1))
    return Result(model, predict, proba if ctx.classification else None, raw=booster)


# ============================================================================ SVM, Naive Bayes
class SvmP(P):
    C: float = Field(1.0, ge=1e-3, le=1e3, description="C, the cost of each misclassified point (high = strict margin)")
    kernel: Literal["rbf", "linear", "poly", "sigmoid"] = Field("rbf", description="Kernel")
    gamma: float | None = Field(
        None, ge=1e-5, le=100, description="Kernel gamma (empty = 'scale')", json_schema_extra=ADVANCED
    )
    degree: int = Field(3, ge=2, le=6, description="Degree (poly kernel)", json_schema_extra=ADVANCED)
    max_train: int = Field(
        4000, ge=100, le=20000, description="Max training rows (SVM time grows with n²)", json_schema_extra=ADVANCED
    )


def run_svm(ctx: Ctx) -> Result:
    from sklearn.svm import SVC, SVR

    p: SvmP = ctx.p
    idx = sample_idx(len(ctx.Xtr), p.max_train, ctx.seed)
    X, y = ctx.Xtr[idx], ctx.ytr[idx]
    kw = {"C": p.C, "kernel": p.kernel, "gamma": "scale" if p.gamma is None else p.gamma, "degree": p.degree}
    m = SVC(decision_function_shape="ovr", random_state=ctx.seed, **kw) if ctx.classification else SVR(**kw)
    m.fit(X, y)

    def proba(A):
        """Scores from the decision function, squashed to [0, 1] (rankings for ROC, confidence for the view)."""
        d = m.decision_function(A)
        if d.ndim == 1:
            p1 = 1 / (1 + np.exp(-d))
            return np.c_[1 - p1, p1]
        e = np.exp(d - d.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    pb = proba if ctx.classification else None
    ctx.metric(1, **_scores(ctx, m.predict))
    ctx.frame(1, m.predict, pb, force=True, label="final")
    sv = m.support_vectors_[:600]
    pts = ctx.view.to2d(sv) if ctx.view.d >= 2 else np.c_[sv[:, 0], np.zeros(len(sv))]
    ctx.tel.send("overlay", {"label": "support vectors", "points": np.round(pts, 5).tolist()})
    extra = {"support_vectors": int(len(m.support_vectors_)), "trained_on": int(len(idx))}
    return Result(m, m.predict, pb, extra=extra)


class NbP(P):
    var_smoothing: float = Field(1e-9, ge=1e-12, le=1.0, description="Variance smoothing", json_schema_extra=ADVANCED)


def run_nb(ctx: Ctx) -> Result:
    from sklearn.naive_bayes import GaussianNB

    m = GaussianNB(var_smoothing=ctx.p.var_smoothing).fit(ctx.Xtr, ctx.ytr)
    ctx.metric(1, **_scores(ctx, m.predict))
    ctx.frame(1, m.predict, m.predict_proba, force=True, label="final")
    return Result(m, m.predict, m.predict_proba, extra={"class_prior": np.round(m.class_prior_, 4).tolist()})


# ============================================================================ clustering
class KmeansP(P):
    k: int = Field(3, ge=1, le=30, description="Number of clusters (k)")
    init: Literal["k-means++", "random"] = Field(
        "k-means++", description="How the centroids start", json_schema_extra=ADVANCED
    )
    max_iter: int = Field(50, ge=1, le=500, description="Max iterations", json_schema_extra=ADVANCED)
    tol: float = Field(
        1e-4, ge=0, le=1, description="Stop when centroids move less than this", json_schema_extra=ADVANCED
    )


def run_kmeans(ctx: Ctx) -> Result:
    from sklearn.cluster import kmeans_plusplus

    p: KmeansP = ctx.p
    X = ctx.Xtr.astype(np.float64)
    rng = np.random.default_rng(ctx.seed)
    k = min(p.k, len(X))
    C = (
        kmeans_plusplus(X, k, random_state=ctx.seed)[0]
        if p.init == "k-means++"
        else X[rng.choice(len(X), k, replace=False)].copy()
    )
    idx = sample_idx(len(X), 2500, ctx.seed)

    def assign(A):
        d = ((A[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        return d.argmin(1), d.min(1)

    labels = np.zeros(len(X), dtype=int)
    for it in range(1, p.max_iter + 1):
        labels, dist = assign(X)
        ctx.metric(it, inertia=float(dist.sum()))
        ctx.clusters(it, labels, C, idx, force=True)
        ctx.frame(it, lambda G: assign(G.astype(np.float64))[0], force=True, label=f"iteration {it}", as_classes=True)
        ctx.step()
        newC = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)])
        shift = float(np.sqrt(((newC - C) ** 2).sum(1)).max())
        C = newC
        if shift <= p.tol:
            break
    labels, dist = assign(X)
    ctx.clusters(it, labels, C, idx, force=True)

    def predict(A):
        return assign(A.astype(np.float64))[0]

    return Result(
        None, predict, labels=labels, extra={"iterations": it, "inertia": round(float(dist.sum()), 4)}, raw=C
    )


class DbscanP(P):
    eps: float = Field(0.5, gt=0, le=50, description="Neighborhood radius (eps)")
    min_samples: int = Field(5, ge=1, le=200, description="Neighbors needed to be a core point")
    max_rows: int = Field(8000, ge=100, le=30000, description="Max rows", json_schema_extra=ADVANCED)


def run_dbscan(ctx: Ctx) -> Result:
    from sklearn.cluster import DBSCAN

    p: DbscanP = ctx.p
    m = DBSCAN(eps=p.eps, min_samples=p.min_samples, n_jobs=ctx.n_jobs).fit(ctx.Xtr[: p.max_rows])
    labels = np.full(len(ctx.Xtr), -1)
    labels[: p.max_rows] = m.labels_
    idx = sample_idx(min(len(ctx.Xtr), p.max_rows), 2500, ctx.seed)
    ctx.clusters(1, labels, None, idx, force=True)
    ctx.metric(
        1,
        clusters=float(len(set(m.labels_)) - (1 if -1 in m.labels_ else 0)),
        noise_frac=float((m.labels_ == -1).mean()),
    )
    return Result(m, labels=labels)


# ============================================================================ dimensionality reduction
class PcaP(P):
    n_components: int = Field(10, ge=2, le=100, description="Components to compute")


def _embedding_payload(ctx: Ctx, Y: np.ndarray, idx: np.ndarray, step: int, method: str) -> dict:
    lab = ctx.ytr[idx] if ctx.ytr is not None else None
    return {
        "step": step,
        "method": method,
        "x": np.round(Y[:, 0], 4).tolist(),
        "y": np.round(Y[:, 1], 4).tolist(),
        "labels": None if lab is None else (lab.tolist() if ctx.classification else np.round(lab, 4).tolist()),
        "task": ctx.data.task,
        "classes": ctx.data.classes,
    }


def run_pca(ctx: Ctx) -> Result:
    from sklearn.decomposition import PCA

    p: PcaP = ctx.p
    n = min(p.n_components, ctx.Xtr.shape[1], len(ctx.Xtr))
    m = PCA(n, random_state=ctx.seed).fit(ctx.Xtr)
    idx = sample_idx(len(ctx.Xtr), 3000, ctx.seed)
    Y = m.transform(ctx.Xtr[idx])[:, :2]
    emb = _embedding_payload(ctx, Y, idx, 1, "PCA")
    ctx.tel.send("embedding", emb)
    evr = m.explained_variance_ratio_
    for i, v in enumerate(evr, start=1):
        ctx.metric(i, explained=float(v), cumulative=float(evr[:i].sum()))
    names = ctx.data.feature_names
    loadings = []
    for c in range(min(2, n)):
        order = np.argsort(-np.abs(m.components_[c]))[:8]
        loadings.append([{"feature": names[j], "weight": round(float(m.components_[c][j]), 4)} for j in order])
    return Result(
        m,
        embedding=emb,
        extra={
            "explained": np.round(evr, 4).tolist(),
            "loadings": loadings,
            "image_components": _image_components(ctx, m),
        },
    )


def _image_components(ctx: Ctx, m) -> list | None:
    shape = ctx.data.image_shape
    if not shape:
        return None
    comps = []
    for c in m.components_[:8]:
        v = c / (np.abs(c).max() or 1)
        comps.append(((v * 127) + 128).clip(0, 255).astype(np.uint8).tolist())
    return [{"shape": shape, "pixels": c} for c in comps]


class TsneP(P):
    perplexity: float = Field(30, ge=2, le=100, description="Perplexity (about how many neighbors each point looks at)")
    iterations: int = Field(750, ge=100, le=3000, description="Iterations")
    learning_rate: float = Field(
        0, ge=0, le=5000, description="Learning rate (0 = automatic)", json_schema_extra=ADVANCED
    )
    exaggeration: float = Field(12, ge=1, le=50, description="Early exaggeration", json_schema_extra=ADVANCED)
    max_points: int = Field(
        1500, ge=100, le=4000, description="Max points (exact t-SNE time grows with n²)", json_schema_extra=ADVANCED
    )


def run_tsne(ctx: Ctx) -> Result:
    from .tsne import run_tsne as tsne

    p: TsneP = ctx.p
    idx = sample_idx(len(ctx.Xtr), p.max_points, ctx.seed)
    device = ctx.device if ctx.device in ("cuda", "mps", "cpu") else "cpu"
    holder: dict = {}

    def on_frame(it, Y, kl):
        ctx.metric(it, **({"kl": kl} if np.isfinite(kl) else {}))
        if ctx.tel.due("embedding", hz=10) or it == p.iterations:
            holder["last"] = _embedding_payload(ctx, Y, idx, it, "t-SNE")
            ctx.tel.send("embedding", holder["last"])
        ctx.step(force_wait=False)

    Y = tsne(
        ctx.Xtr[idx],
        perplexity=p.perplexity,
        iterations=p.iterations,
        learning_rate=p.learning_rate,
        exaggeration=p.exaggeration,
        seed=ctx.seed,
        device=device,
        on_frame=on_frame,
    )
    emb = _embedding_payload(ctx, Y, idx, p.iterations, "t-SNE")
    ctx.tel.send("embedding", emb)
    return Result(None, embedding=emb, extra={"points": int(len(idx)), "device": device})


class UmapP(P):
    n_neighbors: int = Field(15, ge=2, le=200, description="Neighbors")
    min_dist: float = Field(0.1, ge=0, le=0.99, description="Min distance between points in the embedding")
    metric: Literal["euclidean", "manhattan", "cosine"] = Field(
        "euclidean", description="Distance", json_schema_extra=ADVANCED
    )
    max_points: int = Field(5000, ge=100, le=20000, description="Max points", json_schema_extra=ADVANCED)


def run_umap(ctx: Ctx) -> Result:
    import umap

    p: UmapP = ctx.p
    idx = sample_idx(len(ctx.Xtr), p.max_points, ctx.seed)
    ctx.tel.log("UMAP builds a neighbor graph and optimizes it in one go, so there are no intermediate frames")
    Y = umap.UMAP(
        n_neighbors=p.n_neighbors, min_dist=p.min_dist, metric=p.metric, random_state=ctx.seed, n_jobs=1,
        compatibility_layout=False,
    ).fit_transform(ctx.Xtr[idx])
    emb = _embedding_payload(ctx, Y, idx, 1, "UMAP")
    ctx.tel.send("embedding", emb)
    return Result(None, embedding=emb, extra={"points": int(len(idx))})


# ============================================================================ registry
SUP = frozenset({"classification", "regression"})
CLS = frozenset({"classification"})
REG = frozenset({"regression"})
ANY = frozenset({"classification", "regression", "none"})

ALGORITHMS: dict[str, Algo] = {
    a.key: a
    for a in [
        Algo(
            "linear",
            "Linear / polynomial regression",
            "regression",
            REG,
            "Fits a line, plane or polynomial by minimizing squared error. "
            "With gradient descent you can watch every epoch.",
            LinearP,
            run_linear,
            20,
        ),
        Algo(
            "logistic",
            "Logistic regression",
            "classification",
            CLS,
            "A linear classifier (softmax) trained by gradient descent. With degree above 1 the boundary can curve.",
            LogisticP,
            run_logistic,
            20,
        ),
        Algo(
            "knn",
            "k-nearest neighbors (KNN)",
            "supervised",
            SUP,
            "Predicts by a vote of the k closest training points. Small k overfits, large k underfits, "
            "and the sweep shows both.",
            KnnP,
            run_knn,
            150,
        ),
        Algo(
            "tree",
            "Decision tree",
            "supervised",
            SUP,
            "Splits the space with one cut per feature at a time. You can watch it grow level by level.",
            TreeP,
            run_tree,
            600,
        ),
        Algo(
            "random_forest",
            "Random forest",
            "supervised",
            SUP,
            "Averages many trees, each trained on a random sample of rows and features. "
            "The boundary smooths out as trees are added.",
            ForestP,
            run_forest,
            100,
        ),
        Algo(
            "gradient_boosting",
            "Gradient boosting (scikit-learn)",
            "supervised",
            SUP,
            "Each new tree fits the errors the previous ones left.",
            BoostP,
            run_gboost,
            60,
        ),
        Algo(
            "xgboost",
            "XGBoost",
            "supervised",
            SUP,
            "Regularized boosting. Fast, and can train on the GPU.",
            XgbP,
            run_xgboost,
            0,
            gpu=True,
        ),
        Algo(
            "lightgbm",
            "LightGBM",
            "supervised",
            SUP,
            "Boosting that grows trees leaf by leaf over binned features. Handles large datasets well.",
            LgbmP,
            run_lightgbm,
            0,
        ),
        Algo(
            "svm",
            "Support vector machine (SVM)",
            "supervised",
            SUP,
            "Finds the widest margin between classes. Kernels let the boundary curve.",
            SvmP,
            run_svm,
        ),
        Algo(
            "naive_bayes",
            "Gaussian naive Bayes",
            "classification",
            CLS,
            "Assumes each feature is normally distributed within a class, independent of the others.",
            NbP,
            run_nb,
        ),
        Algo(
            "kmeans",
            "K-means",
            "clustering",
            ANY,
            "Groups points into k clusters. Repeats two steps: assign each point to the nearest centroid, "
            "then move each centroid to the mean of its points.",
            KmeansP,
            run_kmeans,
            500,
        ),
        Algo(
            "dbscan",
            "DBSCAN",
            "clustering",
            ANY,
            "Groups points by density. Finds clusters of any shape and labels sparse points as noise.",
            DbscanP,
            run_dbscan,
        ),
        Algo("pca", "PCA", "dimred", ANY, "Projects the data onto the directions with the most variance.", PcaP,
             run_pca),
        Algo(
            "tsne",
            "t-SNE",
            "dimred",
            ANY,
            "A nonlinear map that keeps neighbors close. You can watch it form "
            "iteration by iteration, on the GPU if there is one.",
            TsneP,
            run_tsne,
            0,
            gpu=True,
        ),
        Algo("umap", "UMAP", "dimred", ANY, "A fast nonlinear map built from a graph of nearest neighbors.", UmapP,
             run_umap),
    ]
}


def catalog() -> list[dict]:
    return [
        {
            "key": a.key,
            "name": a.name,
            "family": a.family,
            "tasks": sorted(a.tasks),
            "description": a.description,
            "schema": a.params.model_json_schema(),
            "default_delay_ms": a.default_delay_ms,
            "gpu": a.gpu,
        }
        for a in ALGORITHMS.values()
    ]
