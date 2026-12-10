"""Unit tests for coupling-aware timestep schedules and cross-backbone sync."""
import sys
from pathlib import Path

import numpy as np
import pytest

from models.schedules import coupling_aware_schedule


def _sigmoid_alphas_cumprod(T=1000, beta_start=1e-7, beta_end=2e-3):
    betas = np.linspace(-6, 6, T)
    betas = 1.0 / (1.0 + np.exp(-betas)) * (beta_end - beta_start) + beta_start
    alphas = 1.0 - betas
    return np.cumprod(alphas, axis=0)


@pytest.mark.parametrize("K", [10, 25, 50, 100])
@pytest.mark.parametrize("beta", [0.0, 0.25, 0.5, 1.0, 2.0, 1e6])
def test_coupling_aware_schedule_invariants(K, beta):
    alpha_bar = _sigmoid_alphas_cumprod()
    tau = coupling_aware_schedule(K, alpha_bar, beta=beta)
    assert len(tau) == K + 1
    assert tau[0] == 0
    assert tau[-1] == len(alpha_bar) - 1
    assert all(isinstance(t, int) for t in tau)
    assert all(tau[i] < tau[i + 1] for i in range(K))
    assert coupling_aware_schedule(K, alpha_bar, beta=beta) == tau


def test_schedules_sync_across_backbones():
    repo_root = Path(__file__).resolve().parent.parent
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from check_schedules_sync import check_schedules_sync, REGISTERED_COPIES

    assert len(REGISTERED_COPIES) == 2
    check_schedules_sync()
