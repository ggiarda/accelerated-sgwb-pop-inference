"""Tests for gwnet.utils."""

import json
import os
import pytest
import numpy as np


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


def test_load_lambda_samples_returns_dict(tmp_path):
    from gwnet.utils import load_lambda_samples

    data = {"alpha": [1.0, 2.0], "beta": [0.5, 0.6]}
    fpath = tmp_path / "lambdas.json"
    fpath.write_text(json.dumps(data))

    result = load_lambda_samples(str(fpath))
    assert isinstance(result, dict)
    assert result["alpha"] == [1.0, 2.0]


def test_summarize_omega_gw_spectra_mean_shape(tmp_path):
    from gwnet.utils import summarize_omega_gw_spectra

    lambdas = {"alpha": 2.5, "beta": 1.0}
    freqs = [10.0, 20.0, 30.0]
    for i in range(3):
        data = {
            "Lambdas": lambdas,
            "omega_gw": [[float(i + 1)] * 3],
            "freqs": freqs,
        }
        _write_json(str(tmp_path / f"run_{i}.json"), data)

    out_file = str(tmp_path / "summary.json")
    result = summarize_omega_gw_spectra(str(tmp_path / "run_*.json"), out_file)

    mean = np.array(result["mean_omega_gw"])
    assert mean.shape == (1, 3)
    # mean of [[1,1,1],[2,2,2],[3,3,3]] = [[2,2,2]]
    np.testing.assert_allclose(mean, [[2.0, 2.0, 2.0]])


def test_summarize_omega_gw_spectra_no_files_raises(tmp_path):
    from gwnet.utils import summarize_omega_gw_spectra

    with pytest.raises(FileNotFoundError):
        summarize_omega_gw_spectra(str(tmp_path / "nonexistent_*.json"), str(tmp_path / "out.json"))


def test_extract_features_correct_order(tmp_path):
    from gwnet.utils import extract_features

    entries = [{"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 4.0, "b": 5.0, "c": 6.0}]
    keys = ["b", "a"]
    result = extract_features(entries, keys)
    assert result == [[2.0, 1.0], [5.0, 4.0]]


def test_split_summary_for_training_sizes():
    from gwnet.utils import split_summary_for_training

    n = 10
    summary = {
        "Lambdas": [{"alpha": float(i), "beta": float(i) * 2} for i in range(n)],
        "mean_omega_gw": [[float(i)] * 5 for i in range(n)],
        "sigma_omega_gw": [[0.1] * 5 for _ in range(n)],
    }
    labels = ["alpha", "beta"]
    result = split_summary_for_training(summary, labels, test_size=0.2, random_seed=42)

    assert len(result["X_train"]) == 8
    assert len(result["X_test"]) == 2


def test_split_summary_saves_files(tmp_path):
    from gwnet.utils import split_summary_for_training

    n = 10
    summary = {
        "Lambdas": [{"alpha": float(i)} for i in range(n)],
        "mean_omega_gw": [[float(i)] * 3 for i in range(n)],
        "sigma_omega_gw": [[0.1] * 3 for _ in range(n)],
    }
    labels = ["alpha"]
    split_summary_for_training(
        summary, labels, test_size=0.2, random_seed=42,
        save_dir=str(tmp_path), prefix="plpp"
    )

    assert (tmp_path / "train_plpp.json").exists()
    assert (tmp_path / "test_plpp.json").exists()
