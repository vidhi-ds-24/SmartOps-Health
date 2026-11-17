"""Tests for the Stage 3 extension of the quantile MLP (3 outputs -> 20 staffing levels).

AI-assisted: drafted with Claude, reviewed by Vidhi Kothari.
"""

import numpy as np
import pytest
import torch

from smartops.ladder_models import MLP_COLUMNS, QUANTILES, QuantileMLP, _mlp_quantile_columns
from smartops.staffing import STAFFING_LEVELS, level_column


def test_mlp_predicts_every_staffing_level():
    # One list, one truth: the model's levels are exactly the staffing analysis's levels.
    assert QUANTILES == STAFFING_LEVELS
    assert len(QUANTILES) == 20
    model = QuantileMLP(n_numeric=7, n_states=5)
    out = model(torch.randn(64, 7), torch.randint(0, 5, (64,)))
    assert out.shape == (64, 20)


def test_quantiles_never_cross_even_for_random_weights():
    # Crossing must be impossible by construction, not just unlikely after training:
    # an untrained network with random weights must already give ordered outputs.
    torch.manual_seed(0)
    model = QuantileMLP(n_numeric=7, n_states=5)
    out = model(10 * torch.randn(2_000, 7), torch.randint(0, 5, (2_000,)))
    assert (out.diff(dim=1) >= 0).all()


def test_three_quantile_version_matches_the_original_formula():
    # With (0.1, 0.5, 0.9) the generalised forward pass must reduce to Madhav's original:
    # p10 = raw_median - softplus(raw_0), p50 = raw_median, p90 = raw_median + softplus(raw_2).
    torch.manual_seed(1)
    model = QuantileMLP(n_numeric=7, n_states=5, quantiles=(0.1, 0.5, 0.9))
    model.eval()  # switch dropout off, so both forward passes below are deterministic
    numeric, state = torch.randn(32, 7), torch.randint(0, 5, (32,))
    raw = model.network(torch.cat((numeric, model.state_embedding(state)), dim=1))
    softplus = torch.nn.functional.softplus
    expected = torch.stack(
        (raw[:, 1] - softplus(raw[:, 0]), raw[:, 1], raw[:, 1] + softplus(raw[:, 2])), dim=1
    )
    assert torch.allclose(model(numeric, state), expected)


def test_quantile_columns_keep_original_names_and_floor_at_zero():
    base = np.array([10.0, 0.5])
    change = np.tile(np.linspace(-2, 2, len(QUANTILES)), (2, 1))
    columns = _mlp_quantile_columns(base, change)
    assert set(columns) == set(MLP_COLUMNS)
    # p10/p50/p90 keep their names, so evaluate.py and audit.py still find them.
    for name in ("quantile_mlp_p10", "quantile_mlp_p50", "quantile_mlp_p90", "quantile_mlp"):
        assert name in columns
    assert np.array_equal(columns["quantile_mlp"], columns[level_column(0.5)])
    assert (columns[level_column(0.05)] >= 0).all()  # 0.5 beds - 2 is floored at 0


def test_unsorted_or_median_free_levels_are_rejected():
    with pytest.raises(ValueError):
        QuantileMLP(n_numeric=7, n_states=5, quantiles=(0.9, 0.5, 0.1))
    with pytest.raises(ValueError):
        QuantileMLP(n_numeric=7, n_states=5, quantiles=(0.1, 0.9))


def test_macos_deadlock_guard_applies_on_import():
    # Loading a saved bundle never calls _seed_everything(), so the macOS single-thread guard
    # must already be active once ladder_models is imported (it deadlocked without it).
    import sys

    import smartops.ladder_models  # noqa: F401  (import is the point of the test)

    if sys.platform == "darwin":
        assert torch.get_num_threads() == 1
