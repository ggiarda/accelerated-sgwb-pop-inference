"""Tests for gwnet.inference."""

import numpy as np
import pytest
import torch

bilby = pytest.importorskip("bilby")

from gwnet.model import MLP, PLPP_PARAM_KEYS


def _tiny_mlp():
    """Return a minimal MLP(13,1) with output normalization set."""
    model = MLP(13, 1)
    model.eval()
    return model


def test_build_priors_has_all_keys():
    from gwnet.inference import build_priors

    priors = build_priors()
    assert set(priors.keys()) == set(PLPP_PARAM_KEYS)


def test_build_priors_types():
    from bilby.core.prior import LogUniform, Uniform, Gaussian
    from gwnet.inference import build_priors

    priors = build_priors()
    assert isinstance(priors["rate"], LogUniform)
    assert isinstance(priors["alpha"], Uniform)
    assert isinstance(priors["kappa"], Gaussian)


def test_model_gwb_output_shape():
    from gwnet.inference import model_gwb

    model = _tiny_mlp()
    freqs = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
    params = {k: 1.0 for k in PLPP_PARAM_KEYS}

    result = model_gwb(freqs, model, **params)
    assert result.shape == (5,)


def test_model_gwb_wrong_param_count_raises():
    from gwnet.inference import model_gwb

    model = _tiny_mlp()
    freqs = np.array([10.0, 20.0], dtype=np.float32)
    params = {k: 1.0 for k in PLPP_PARAM_KEYS[:-1]}  # 11 params

    with pytest.raises(ValueError):
        model_gwb(freqs, model, **params)


def test_custom_likelihood_log_likelihood_finite():
    from gwnet.inference import CustomLikelihood

    n = 10
    x = np.linspace(10, 100, n).astype(np.float32)
    y = np.ones(n, dtype=np.float32) * 1e-9
    sigma = np.ones(n, dtype=np.float32) * 1e-10
    sigma_rel = lambda f: np.ones_like(f) * 0.01

    model = _tiny_mlp()
    likelihood = CustomLikelihood(model, x, y, sigma, sigma_rel, PLPP_PARAM_KEYS)

    log_l = likelihood.log_likelihood(parameters={k: 1.0 for k in PLPP_PARAM_KEYS})
    assert np.isfinite(log_l)


def test_make_noisy_observation_shape():
    from gwnet.inference import make_noisy_observation

    omega = np.ones(20) * 1e-9
    sigma = np.ones(20) * 1e-11
    rng = np.random.default_rng(42)

    noisy = make_noisy_observation(omega, sigma, rng=rng)
    assert noisy.shape == omega.shape
    assert not np.allclose(noisy, omega, atol=0, rtol=1e-3)
