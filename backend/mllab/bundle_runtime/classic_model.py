"""A classic model trained in ML Lab, evaluated with numpy alone.

The folder holds `classic.json` (what kind of model, its settings, the class names) and `classic.npz` (its learned
numbers, loaded without pickle). XGBoost and LightGBM models are kept in their own formats (booster.json,
booster.txt) and need that library installed.

    model = ClassicModel.load("model")
    model.predict(X)          # class index (classification) or value (regression); cluster for k-means;
                              # PCA: the same as transform
    model.predict_proba(X)    # one column per class, when the model gives probabilities
    model.transform(X)        # PCA: the coordinates on the principal components

X is the prepared matrix (rows, features): see preprocess.py for raw rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class ClassicModel:
    def __init__(self, meta: dict, arrays: dict[str, np.ndarray], folder: Path):
        self.meta, self.a, self.folder = meta, arrays, folder
        self.kind: str = meta["kind"]
        self.task: str = meta.get("task", "none")
        self.classes: list[str] | None = meta.get("classes")
        self._booster = None

    @classmethod
    def load(cls, folder: str | Path) -> ClassicModel:
        folder = Path(folder)
        meta = json.loads((folder / "classic.json").read_text(encoding="utf-8"))
        npz = folder / "classic.npz"
        arrays = dict(np.load(npz, allow_pickle=False)) if npz.exists() else {}
        return cls(meta, arrays, folder)

    # ------------------------------------------------------------------ public
    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        k = self.kind
        if k == "kmeans":
            return self._sq_dist(X, self.a["centroids"]).argmin(1)
        if k == "pca":
            return self.transform(X)
        if k == "svm" and self.task == "classification":
            return self.a["labels"][self._svm_votes(X).argmax(1)]
        if k == "knn" and self.task == "regression":
            return self._knn(X)
        if self.task == "classification":
            if k in ("xgboost", "lightgbm", "linear"):
                return self.predict_proba(X).argmax(1)
            return self.a["labels"][self._proba_own(X).argmax(1)]
        return self._regress(X)

    def predict_proba(self, X) -> np.ndarray:
        if self.task != "classification":
            raise ValueError("this model predicts numbers, not classes")
        X = np.asarray(X, dtype=np.float64)
        if self.kind in ("xgboost", "lightgbm"):
            raw = self._booster_predict(X)
            return raw if raw.ndim == 2 else np.c_[1 - raw, raw]
        if self.kind == "svm":
            return self._svm_scores(X)
        if self.kind == "linear":
            return _softmax(self._pre(X) @ self.a["W"] + self.a["b"])
        own = self._proba_own(X)
        full = np.zeros((len(X), len(self.classes or [])))
        full[:, self.a["labels"]] = own  # classes missing from the training split keep probability 0
        return full

    def transform(self, X) -> np.ndarray:
        if self.kind != "pca":
            raise ValueError("only PCA transforms")
        return (np.asarray(X, dtype=np.float64) - self.a["mean"]) @ self.a["components"].T

    # ------------------------------------------------------------------ feature step (polynomial models)
    def _pre(self, X: np.ndarray) -> np.ndarray:
        if "powers" not in self.a:
            return X
        Z = np.prod(X[:, None, :] ** self.a["powers"][None, :, :], axis=2)
        Z = (Z - self.a["poly_mean"]) / self.a["poly_scale"]
        return Z.astype(np.float32).astype(np.float64) if self.meta.get("poly_float32") else Z

    # ------------------------------------------------------------------ per kind
    def _regress(self, X: np.ndarray) -> np.ndarray:
        k = self.kind
        if k == "linear":
            return (self._pre(X) @ self.a["W"] + self.a["b"])[:, 0]
        if k in ("tree", "forest"):
            return self._trees(X).mean(axis=0)[:, 0]
        if k == "gboost":
            return self._gboost_raw(X)[:, 0]
        if k == "svm":
            return self._svm_dec(X)[:, 0]
        if k in ("xgboost", "lightgbm"):
            return self._booster_predict(X)
        raise ValueError(f"{k} does not predict values")

    def _proba_own(self, X: np.ndarray) -> np.ndarray:
        """Probabilities over the classes seen in training (self.a['labels'])."""
        k = self.kind
        if k in ("tree", "forest"):
            leaf = self._trees(X)
            leaf = leaf / np.maximum(leaf.sum(axis=2, keepdims=True), 1e-300)
            return leaf.mean(axis=0)
        if k == "gboost":
            raw = self._gboost_raw(X)
            if raw.shape[1] == 1:
                p = 1 / (1 + np.exp(-raw[:, 0]))
                return np.c_[1 - p, p]
            return _softmax(raw)
        if k == "knn":
            return self._knn(X)
        if k == "nb":
            jll = self.a["log_prior"] + (
                -0.5 * np.sum(np.log(2 * np.pi * self.a["var"]), axis=1)
                - 0.5 * ((X[:, None, :] - self.a["theta"][None]) ** 2 / self.a["var"][None]).sum(axis=2))
            return _softmax(jll)
        raise ValueError(f"{k} does not predict classes")

    # trees: sklearn compares float32 features against float64 thresholds
    def _trees(self, X: np.ndarray) -> np.ndarray:
        """Leaf values of every tree: (trees, rows, outputs)."""
        Xf = X.astype(np.float32)
        left, right, feat, thr, val = (self.a[n] for n in ("left", "right", "feature", "threshold", "value"))
        roots = self.a["roots"]
        rows = np.arange(len(X))
        out = np.empty((len(roots), len(X), val.shape[1]))
        for t, root in enumerate(roots):
            node = np.full(len(X), root)
            while True:
                inner = left[node] != -1
                if not inner.any():
                    break
                n = node[inner]
                go_left = Xf[rows[inner], feat[n]] <= thr[n]
                node[inner] = np.where(go_left, left[n], right[n])
            out[t] = val[node]
        return out

    def _gboost_raw(self, X: np.ndarray) -> np.ndarray:
        per = self._trees(X)[:, :, 0]  # (n_estimators * K, rows)
        K = len(self.a["init"])
        sums = per.reshape(-1, K, len(X)).sum(axis=0).T
        return self.a["init"][None, :] + self.meta["learning_rate"] * sums

    # k nearest neighbors (brute force, in chunks)
    def _knn(self, X: np.ndarray) -> np.ndarray:
        Xt, yt = self.a["X"], self.a["y"]
        k, metric, weights = self.meta["k"], self.meta["metric"], self.meta["weights"]
        out = []
        for s in range(0, len(X), 256):
            q = X[s: s + 256]
            diff = np.abs(q[:, None, :] - Xt[None, :, :])
            d = (np.sqrt((diff ** 2).sum(2)) if metric == "euclidean" else diff.sum(2) if metric == "manhattan"
                 else diff.max(2))
            nn = np.argsort(d, axis=1, kind="stable")[:, :k]
            dn = np.take_along_axis(d, nn, axis=1)
            if weights == "distance":
                with np.errstate(divide="ignore"):
                    w = 1 / dn
                exact = np.isinf(w)
                w = np.where(exact.any(1, keepdims=True), exact.astype(float), w)
            else:
                w = np.ones_like(dn)
            if self.task == "classification":
                labels = self.a["labels"]
                votes = np.zeros((len(q), len(labels)))
                pos = np.searchsorted(labels, yt[nn])
                np.add.at(votes, (np.arange(len(q))[:, None], pos), w)
                out.append(votes / votes.sum(1, keepdims=True))
            else:
                out.append((yt[nn] * w).sum(1) / w.sum(1))
        return np.concatenate(out)

    # support vector machines: libsvm's one-vs-one values, then sklearn's one-vs-rest view
    def _kernel(self, X: np.ndarray) -> np.ndarray:
        sv, m = self.a["support_vectors"], self.meta
        g, c0, kern = m["gamma"], m["coef0"], m["kernel"]
        if kern == "rbf":
            return np.exp(-g * self._sq_dist(X, sv))
        dot = X @ sv.T
        if kern == "linear":
            return dot
        if kern == "poly":
            return (g * dot + c0) ** m["degree"]
        return np.tanh(g * dot + c0)

    def _svm_dec(self, X: np.ndarray) -> np.ndarray:
        """One column per pair of classes (i, j), i < j: positive means i. Regression: one column."""
        Kx = self._kernel(X)
        coef, b = self.a["dual_coef"], self.a["intercept"]
        if self.task != "classification":
            return (Kx @ coef[0] + b[0])[:, None]
        n_sv = self.a["n_support"]
        start = np.r_[0, np.cumsum(n_sv)]
        cols, p = [], 0
        for i in range(len(n_sv)):
            for j in range(i + 1, len(n_sv)):
                si, sj = slice(start[i], start[i + 1]), slice(start[j], start[j + 1])
                cols.append(Kx[:, si] @ coef[j - 1, si] + Kx[:, sj] @ coef[i, sj] + b[p])
                p += 1
        return np.stack(cols, axis=1)

    def _svm_votes(self, X: np.ndarray) -> np.ndarray:
        dec = self._svm_dec(X)
        n = len(self.a["n_support"])
        votes = np.zeros((len(X), n))
        p = 0
        for i in range(n):
            for j in range(i + 1, n):
                votes[:, i] += dec[:, p] > 0
                votes[:, j] += dec[:, p] <= 0
                p += 1
        return votes

    def _svm_scores(self, X: np.ndarray) -> np.ndarray:
        """What the lab shows as confidence: the decision function squashed to [0, 1]."""
        dec = self._svm_dec(X)
        n = len(self.a["n_support"])
        if n == 2:
            p1 = 1 / (1 + np.exp(dec[:, 0]))  # libsvm's sign: positive = the first class
            own = np.c_[1 - p1, p1]
        else:
            votes, conf = np.zeros((len(X), n)), np.zeros((len(X), n))
            p = 0
            for i in range(n):
                for j in range(i + 1, n):
                    conf[:, i] += dec[:, p]
                    conf[:, j] -= dec[:, p]
                    votes[:, i] += dec[:, p] >= 0  # sklearn's one-vs-rest view counts a tie for i
                    votes[:, j] += dec[:, p] < 0
                    p += 1
            own = _softmax(votes + conf / (3 * (np.abs(conf) + 1)))
        full = np.zeros((len(X), len(self.classes or [])))
        full[:, self.a["labels"]] = own
        return full

    # boosters keep their own format
    def _booster_predict(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "xgboost":
            import xgboost as xgb

            if self._booster is None:
                self._booster = xgb.Booster(model_file=str(self.folder / "booster.json"))
            return self._booster.predict(xgb.DMatrix(X))
        import lightgbm as lgb

        if self._booster is None:
            self._booster = lgb.Booster(model_file=str(self.folder / "booster.txt"))
        return self._booster.predict(X)

    @staticmethod
    def _sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
