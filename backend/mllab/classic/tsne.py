"""Exact t-SNE in PyTorch (O(N²), meant for a few thousand points) so the embedding can be watched forming,
iteration by iteration, on CPU, MPS or CUDA. Follows van der Maaten & Hinton (2008): perplexity-calibrated
Gaussian affinities, Student-t low-dimensional kernel, early exaggeration and momentum."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _affinities(X: np.ndarray, perplexity: float, tol: float = 1e-5, max_iter: int = 60) -> np.ndarray:
    """Row-wise binary search of the Gaussian precision that matches the target perplexity."""
    n = X.shape[0]
    sq = np.sum(X * X, axis=1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
    target = np.log(perplexity)
    P = np.zeros((n, n), dtype=np.float64)
    beta = np.ones(n)
    for i in range(n):
        lo, hi = -np.inf, np.inf
        Di = np.delete(D[i], i)
        for _ in range(max_iter):
            Pi = np.exp(-(Di - Di.min()) * beta[i])
            s = Pi.sum()
            H = np.log(s) + beta[i] * np.sum((Di - Di.min()) * Pi) / s
            if abs(H - target) < tol:
                break
            if H > target:
                lo = beta[i]
                beta[i] = beta[i] * 2 if hi == np.inf else (beta[i] + hi) / 2
            else:
                hi = beta[i]
                beta[i] = beta[i] / 2 if lo == -np.inf else (beta[i] + lo) / 2
        P[i, np.arange(n) != i] = Pi / s
    P = (P + P.T) / (2 * n)
    return np.maximum(P, 1e-12)


def run_tsne(
    X: np.ndarray,
    *,
    perplexity: float,
    iterations: int,
    learning_rate: float,
    exaggeration: float,
    seed: int,
    device: str,
    on_frame: Callable[[int, np.ndarray, float], None],
) -> np.ndarray:
    import torch

    n = X.shape[0]
    perplexity = min(perplexity, (n - 1) / 3)
    if X.shape[1] > 50:  # standard preprocessing: PCA to 50 dimensions
        from sklearn.decomposition import PCA

        X = PCA(50, random_state=seed).fit_transform(X)
    P = torch.tensor(_affinities(X.astype(np.float64), perplexity), dtype=torch.float32, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    Y = (torch.randn(n, 2, generator=g) * 1e-4).to(device)
    vel = torch.zeros_like(Y)
    gains = torch.ones_like(Y)
    lr = learning_rate if learning_rate > 0 else max(n / exaggeration / 4, 50)
    stop_exag = min(250, iterations // 4)

    for it in range(1, iterations + 1):
        exag = exaggeration if it <= stop_exag else 1.0
        momentum = 0.5 if it <= stop_exag else 0.8
        sum_y = (Y * Y).sum(1)
        num = 1.0 / (1.0 + sum_y[:, None] + sum_y[None, :] - 2 * Y @ Y.T)
        num.fill_diagonal_(0)
        Q = torch.clamp(num / num.sum(), min=1e-12)
        PQ = (exag * P - Q) * num
        grad = 4 * (torch.diag(PQ.sum(1)) - PQ) @ Y
        gains = torch.where(torch.sign(grad) != torch.sign(vel), gains + 0.2, gains * 0.8).clamp(min=0.01)
        vel = momentum * vel - lr * gains * grad
        Y = Y + vel
        Y = Y - Y.mean(0)
        if it % 10 == 0 or it == iterations:
            kl = float((P * torch.log(P / Q)).sum()) if it % 50 == 0 or it == iterations else float("nan")
            on_frame(it, Y.detach().cpu().numpy(), kl)
    return Y.detach().cpu().numpy()
