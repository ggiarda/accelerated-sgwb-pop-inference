"""Generate OmegaGW population spectra and save to JSON files.

Usage
-----
Local (2 runs):
    python scripts/01_generate_spectra.py \\
        --lambdas-file data/hyperparameters/lambdas_plpp.json \\
        --output-dir data/spectra/plpp \\
        --n-runs 2 --n-proposal 1000

SLURM array job:
    #SBATCH --array=0-99
    python scripts/01_generate_spectra.py \\
        --lambdas-file data/hyperparameters/lambdas_plpp.json \\
        --output-dir data/spectra/plpp \\
        --run-id $SLURM_ARRAY_TASK_ID \\
        --n-proposal 1000000
"""

import argparse
import json
import os

import numpy as np

from gwnet.simulator import Simulator
from gwnet.utils import load_lambda_samples

BASE_PARAMS = {
    "alpha": 2.5,
    "beta": 1.0,
    "delta_m": 3.0,
    "lam": 0.04,
    "mmax": 100.0,
    "mmin": 4.0,
    "mpp": 33.0,
    "sigpp": 5.0,
    "gamma": 2.7,
    "kappa": 3.0,
    "z_peak": 1.9,
    "rate": 15.0,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate OmegaGW spectra.")
    parser.add_argument("--lambdas-file", required=True, help="Path to lambdas_plpp.json")
    parser.add_argument("--output-dir", required=True, help="Directory to save spectra JSONs")
    parser.add_argument("--output-prefix", default="spectra_run", help="Filename prefix")
    parser.add_argument("--n-runs", type=int, default=1,
                        help="Number of runs (ignored if --run-id is set)")
    parser.add_argument("--run-id", type=int, default=None,
                        help="SLURM array job: generate only this run index")
    parser.add_argument("--n-freqs", type=int, default=400,
                        help="Number of log-spaced frequency points")
    parser.add_argument("--f-min", type=float, default=10.0, help="Min frequency (Hz)")
    parser.add_argument("--f-max", type=float, default=2000.0, help="Max frequency (Hz)")
    parser.add_argument("--n-proposal", type=int, default=100000,
                        help="Number of importance sampling proposals")
    parser.add_argument("--wave-approx", default="IMRPhenomD", help="Waveform approximant")
    parser.add_argument("--sampling-freq", type=int, default=2048, help="Sampling frequency")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)

    freqs = np.logspace(
        np.log(args.f_min), np.log(args.f_max),
        num=args.n_freqs, base=np.e
    )

    lambda_samples = load_lambda_samples(args.lambdas_file)

    from gwpopulation.models.mass import SinglePeakSmoothedMassDistribution
    from gwpopulation.models.redshift import MadauDickinsonRedshift

    models = {
        "mass_model": SinglePeakSmoothedMassDistribution(),
        "redshift_model": MadauDickinsonRedshift(z_max=10),
    }

    sim = Simulator(freqs=freqs, lambda_samples=lambda_samples, models=models)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.run_id is not None:
        run_ids = [args.run_id]
    else:
        run_ids = list(range(args.n_runs))

    for run_id in run_ids:
        result = sim.run_single(
            base_params=BASE_PARAMS,
            n_proposal_samples=args.n_proposal,
            wave_approx=args.wave_approx,
            sampling_frequency=args.sampling_freq,
        )
        filename = os.path.join(args.output_dir, f"{args.output_prefix}_{run_id}.json")
        with open(filename, "w") as f:
            json.dump(result, f, indent=4)
        print(f"Saved: {filename}")


if __name__ == "__main__":
    main()
