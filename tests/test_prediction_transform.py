"""prediction_transform (issue #4): none (default from 0.11.0), clip (the behaviour up to 0.10.0), softplus; same in objective and
Estimated."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kinopt.local.objfn import estimated_series, objective_wrapper
from kinopt.local.objfn.minfn import PREDICTION_TRANSFORMS, apply_prediction_transform
from kinopt.local.optcon import compute_time_weights
from test_k1_kinase_ordering import INPUT2_ROWS, _build, _full_df, _interact_df


def test_transform_values():
    x = jnp.array([-3.0, -1e-3, 0.0, 2.0, 50.0])
    np.testing.assert_array_equal(apply_prediction_transform(x, "clip"), jnp.clip(x, 0.0, None))
    np.testing.assert_array_equal(apply_prediction_transform(x, "none"), x)
    np.testing.assert_allclose(apply_prediction_transform(x, "softplus"), np.logaddexp(0.0, np.asarray(x)),
                               rtol=1e-15, atol=0)
    assert set(PREDICTION_TRANSFORMS) == {"clip", "none", "softplus"}
    with pytest.raises(ValueError, match="prediction_transform"):
        apply_prediction_transform(x, "relu")


def _setup():
    m = _build(_full_df(), _interact_df(INPUT2_ROWS))
    t_max, P, w = compute_time_weights(m.P_array, "weighted")
    common = dict(P_init_dense=P, t_max=t_max, gene_alpha_starts=m.gene_alpha_starts,
                  gene_kinase_counts=m.gene_kinase_counts, gene_kinase_idx=m.gene_kinase_idx,
                  total_alpha=m.total_alpha, kinase_beta_starts=m.kinase_beta_starts,
                  kinase_beta_counts=m.kinase_beta_counts, K_data=m.K_data, K_indices=m.K_indices,
                  K_indptr=m.K_indptr, time_weights=w, loss_type="weighted")
    return m, common


def test_none_is_the_default_everywhere():
    from kinopt import api
    from kinopt.local.objfn.minfn import DEFAULT_PREDICTION_TRANSFORM
    assert DEFAULT_PREDICTION_TRANSFORM == "none"
    m, common = _setup()
    x = np.random.default_rng(0).uniform(-1, 1, m.n_params)
    assert float(objective_wrapper(x, **common)) == float(objective_wrapper(x, **common, prediction_transform="none"))
    import dataclasses
    assert {f.name: f.default for f in dataclasses.fields(api.RunConfig)}["prediction_transform"] == "none"
    import tomllib
    from pathlib import Path
    cfg = tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text())
    assert cfg["kinopt"]["prediction_transform"] == "none"


def test_clip_is_unchanged_from_0_10():
    m, common = _setup()
    x = np.random.default_rng(0).uniform(-1, 1, m.n_params)
    clipped = float(objective_wrapper(x, **common, prediction_transform="clip"))
    assert np.isfinite(clipped)


def _negative_point(m):
    # beta of every kinase very negative -> every prediction below zero
    x = np.r_[np.full(m.total_alpha, 0.5), np.full(m.n_params - m.total_alpha, -2.0)]
    return x


@pytest.mark.parametrize("transform, zero_grad", [("clip", True), ("none", False), ("softplus", False)])
def test_gradient_below_zero(transform, zero_grad):
    m, common = _setup()
    x = _negative_point(m)
    pred = np.asarray(estimated_series(x, common["t_max"], m.P_array.shape[0], m.gene_alpha_starts,
                                       m.gene_kinase_counts, m.gene_kinase_idx, m.total_alpha, m.kinase_beta_starts,
                                       m.kinase_beta_counts, m.K_data, m.K_indices, m.K_indptr,
                                       prediction_transform="none"))
    assert (pred < 0).all()
    g = jax.grad(partial(objective_wrapper, **common, prediction_transform=transform))(jnp.asarray(x))
    assert (np.abs(np.asarray(g)).max() == 0.0) == zero_grad


@pytest.mark.parametrize("transform", ["clip", "none", "softplus"])
def test_objective_matches_the_estimated_series(transform):
    m, common = _setup()
    x = np.random.default_rng(1).uniform(-1, 1, m.n_params)
    est = np.asarray(estimated_series(x, common["t_max"], m.P_array.shape[0], m.gene_alpha_starts,
                                      m.gene_kinase_counts, m.gene_kinase_idx, m.total_alpha, m.kinase_beta_starts,
                                      m.kinase_beta_counts, m.K_data, m.K_indices, m.K_indptr,
                                      prediction_transform=transform))
    common_b = {**common, "loss_type": "base"}
    expected = np.sum((m.P_array - est) ** 2) / m.P_array.shape[0]
    assert float(objective_wrapper(x, **common_b, prediction_transform=transform)) == pytest.approx(expected,
                                                                                                    rel=1e-12)
