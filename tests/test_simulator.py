"""Tests for gwnet.simulator."""

import json
import pytest

gwpopulation = pytest.importorskip("gwpopulation")


def test_build_lambda_for_model_uses_samples():
    from gwnet.simulator import Simulator

    lambda_samples = {"alpha": [2.5, 3.0], "beta": [1.0, 1.5]}
    base_params = {"alpha": 0.0, "beta": 0.0, "rate": 15.0}
    sim = Simulator(freqs=None, lambda_samples=lambda_samples, models={})

    result = sim.build_lambda_for_model(0, base_params)
    assert result["alpha"] == 2.5
    assert result["beta"] == 1.0
    assert result["rate"] == 15.0  # not in lambda_samples → uses base_params


def test_build_lambda_for_model_uses_default_for_missing_key():
    from gwnet.simulator import Simulator

    lambda_samples = {"alpha": [2.5]}
    base_params = {"alpha": 0.0, "mmax": 100.0}
    sim = Simulator(freqs=None, lambda_samples=lambda_samples, models={})

    result = sim.build_lambda_for_model(0, base_params)
    assert result["mmax"] == 100.0  # missing in lambda_samples → base_params default


def test_run_multiple_creates_files(tmp_path, monkeypatch):
    from gwnet.simulator import Simulator

    fake_result = {"Lambdas": [], "Neff": [], "omega_gw": [], "freqs": []}

    lambda_samples = {"alpha": [2.5, 3.0]}
    base_params = {"alpha": 2.5}
    sim = Simulator(freqs=None, lambda_samples=lambda_samples, models={})

    monkeypatch.setattr(sim, "run_single", lambda base_params, **kw: fake_result)

    import os
    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        sim.run_multiple(base_params, n_runs=2, outfile_prefix="spectra_run")
    finally:
        os.chdir(original_cwd)

    assert (tmp_path / "spectra_run_0.json").exists()
    assert (tmp_path / "spectra_run_1.json").exists()
