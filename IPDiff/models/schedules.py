# SYNC_FROM: targetdiff/models/schedules.py
# SYNC_SHA256: a574b4cc4b16ea9e76e09203bf7c873516887d98c44757a0423a5cafab0c0ef0
"""Coupling-aware timestep schedule for accelerated hybrid discrete-continuous
diffusion sampling in SBDD.

Maps (K, alpha_bar, beta) to a deterministic, strictly increasing integer
timestep schedule via importance-weighted CDF partitioning:
    rho(t) = |d(alpha_bar)/dt| * (1 / (2 * alpha_bar * (1 - alpha_bar)) + beta)
"""
import numpy as np


def coupling_aware_schedule(K, alpha_bar, beta=1.0):
    """Return a length-(K+1) ascending integer schedule for fast sampling.

    Args:
        K: int, number of sampling steps. Must satisfy 1 <= K < len(alpha_bar).
        alpha_bar: 1-D array-like of length T (np.ndarray or torch.Tensor)
            matching `alphas_cumprod` of the diffusion model.
        beta: float, coupling weight in [0, infinity).
            beta = 0     -> logSNR-uniform schedule (continuous-only importance)
            beta -> inf  -> alpha_bar-uniform schedule (discrete-only importance)
            beta > 0     -> coupling-aware trade-off between continuous and discrete rates

    Returns:
        tau: list of K+1 strictly increasing ints in [0, T-1] with
            tau[0] == 0 and tau[-1] == T - 1.
    """
    if hasattr(alpha_bar, 'detach'):
        alpha_bar = alpha_bar.detach().cpu().numpy()
    alpha_bar = np.asarray(alpha_bar, dtype=np.float64)
    assert alpha_bar.ndim == 1, (
        f"alpha_bar must be 1-D, got shape {alpha_bar.shape}"
    )

    T = len(alpha_bar)
    assert isinstance(K, (int, np.integer)) and K >= 1, (
        f"K must be int >= 1, got {K!r}"
    )
    assert K < T, f"K must be < T={T}, got K={K}"
    assert beta >= 0.0, f"beta must be >= 0, got {beta}"

    eps = 1e-12
    denom = 2.0 * alpha_bar * (1.0 - alpha_bar) + eps
    amplify = 1.0 / denom
    dalpha = np.abs(np.gradient(alpha_bar))

    rho = dalpha * (amplify + beta)
    Phi = np.cumsum(rho)
    Phi_total = Phi[-1]

    if Phi_total <= 0.0:
        targets_idx = np.linspace(0, T - 1, K + 1).round().astype(int)
        raw_tau = targets_idx.tolist()
    else:
        Phi = Phi / Phi_total
        targets = np.linspace(0.0, 1.0, K + 1)
        raw_tau = [int(np.searchsorted(Phi, t, side='left')) for t in targets]

    tau = [0] * (K + 1)
    tau[0] = 0
    for i in range(1, K):
        lower = tau[i - 1] + 1
        upper = (T - 1) - (K - i)
        tau[i] = int(np.clip(raw_tau[i], lower, upper))
    tau[K] = T - 1

    return tau
