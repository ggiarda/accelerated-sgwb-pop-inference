"""Tests for gwnet.model."""

import os
import numpy as np
import pytest
import torch


def test_make_input_format_torch_shape():
    from gwnet.model import make_input_format_torch

    lambdas = np.ones((3, 12), dtype=np.float32)
    freqs = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
    result = make_input_format_torch(lambdas, freqs)
    assert result.shape == (15, 13)


def test_make_input_format_torch_log_freq_column():
    from gwnet.model import make_input_format_torch

    lambdas = np.ones((2, 12), dtype=np.float32)
    freqs = np.array([10.0, 100.0, 1000.0], dtype=np.float32)
    result = make_input_format_torch(lambdas, freqs)
    expected_log_freqs = np.log(freqs)
    # column 0 should be log(freqs) tiled for each lambda row
    np.testing.assert_allclose(result[:3, 0], expected_log_freqs, rtol=1e-5)
    np.testing.assert_allclose(result[3:, 0], expected_log_freqs, rtol=1e-5)


def test_make_input_format_torch_scalar_freq():
    from gwnet.model import make_input_format_torch

    lambdas = np.ones((4, 12), dtype=np.float32)
    freqs = np.array([50.0])
    result = make_input_format_torch(lambdas, freqs)
    assert result.shape == (4, 13)


def test_make_input_format_torch_dtype():
    from gwnet.model import make_input_format_torch

    lambdas = np.ones((2, 12))
    freqs = np.array([10.0, 20.0])
    result = make_input_format_torch(lambdas, freqs)
    assert result.dtype == np.float32


def test_mlp_forward_shape():
    from gwnet.model import MLP

    model = MLP(13, 1)
    x = torch.randn(20, 13)
    out = model(x)
    assert out.shape == (20, 1)


def test_mlp_normalization_stores_params():
    from gwnet.model import MLP

    model = MLP(13, 1)
    x = torch.randn(50, 13)
    model.compute_input_normalization_params(x)
    assert model.input_mean is not None
    assert model.input_std is not None


def test_early_stopper_saves_on_improvement(tmp_path):
    from gwnet.model import MLP, EarlyStopper

    model = MLP(13, 1)
    ckpt = str(tmp_path / "best.pth")
    stopper = EarlyStopper(patience=5, tol=1e-4, model=model, checkpoint_path=ckpt)

    assert not stopper.early_stop(1.0)
    assert os.path.exists(ckpt)
    assert not stopper.early_stop(0.5)


def test_early_stopper_triggers_at_patience(tmp_path):
    from gwnet.model import MLP, EarlyStopper

    model = MLP(13, 1)
    ckpt = str(tmp_path / "best.pth")
    stopper = EarlyStopper(patience=3, tol=1e-4, model=model, checkpoint_path=ckpt)

    stopper.early_stop(1.0)   # improvement — saves checkpoint
    assert not stopper.early_stop(1.0)  # counter=1
    assert not stopper.early_stop(1.0)  # counter=2
    result = stopper.early_stop(1.0)    # counter=3 → True
    assert result is True


def test_set_seed_reproducible():
    from gwnet.model import set_seed

    set_seed(123)
    t1 = torch.randn(5)
    set_seed(123)
    t2 = torch.randn(5)
    assert torch.allclose(t1, t2)
