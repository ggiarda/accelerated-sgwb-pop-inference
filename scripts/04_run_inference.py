"""Run bilby/dynesty population inference using the MLP surrogate.

Usage — single node (multiprocessing):
    python scripts/04_run_inference.py \\
        --model-file     data/models/plpp/mlp_plpp.pth \\
        --sigma-rel-file data/models/plpp/sigma_rel_interpolator.pkl \\
        --data-file      data/inference/plpp/omega_plpp.json \\
        --output-dir     data/inference/plpp/outdir_ce \\
        --npool 4

Usage — multi-node (MPI):
    mpirun -n 16 python scripts/04_run_inference.py \\
        --model-file     data/models/plpp/mlp_plpp.pth \\
        --sigma-rel-file data/models/plpp/sigma_rel_interpolator.pkl \\
        --data-file      data/inference/plpp/omega_plpp.json \\
        --output-dir     data/inference/plpp/outdir_ce \\
        --use-mpi --npool 1

Note: do NOT combine --npool > 1 with --use-mpi.
"""

import argparse
import functools
import json
import pickle

import numpy as np
import torch  # needed for torch.load
import bilby

from gwnet.inference import build_priors, build_psd_sigma, make_noisy_observation, CustomLikelihood
from gwnet.model import PLPP_PARAM_KEYS


def parse_args():
    parser = argparse.ArgumentParser(description="Run SGWB population inference.")
    parser.add_argument("--model-file", required=True, help="Path to mlp_plpp.pth")
    parser.add_argument("--sigma-rel-file", required=True,
                        help="Path to sigma_rel_interpolator.pkl")
    parser.add_argument("--data-file", required=True, help="Path to omega_plpp.json")
    parser.add_argument("--output-dir", required=True, help="bilby output directory")
    parser.add_argument("--label", default="inference_ce", help="bilby run label")
    parser.add_argument("--nlive", type=int, default=2500, help="dynesty live points")
    parser.add_argument("--dlogz", type=float, default=1.0,
                        help="dynesty stopping criterion")
    parser.add_argument("--npool", type=int, default=4,
                        help="Number of parallel processes (single-node)")
    parser.add_argument("--f-max-ce", type=float, default=1000.0,
                        help="CE frequency upper cutoff (Hz)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume previous bilby run")
    parser.add_argument("--seed", type=int, default=42, help="Noise realization seed")
    parser.add_argument("--use-mpi", action="store_true",
                        help="Use MPI parallelism (requires mpi4py)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load model
    gwbnet = torch.load(args.model_file, weights_only=False)
    gwbnet.eval()

    # Load sigma_rel interpolator
    with open(args.sigma_rel_file, "rb") as f:
        sigma_rel = pickle.load(f)

    # Load injection data
    with open(args.data_file, "r") as f:
        data_dict = json.load(f)

    freqs = np.array(data_dict["Frequency"])
    omega = np.array(np.squeeze(data_dict["Omega"]))
    injection_parameters = data_dict["Lambdas"]

    # Build noise model (CE only)
    sigma_ce, _ = build_psd_sigma(freqs)

    # Noisy observation
    rng = np.random.default_rng(args.seed)
    omega_noisy = make_noisy_observation(omega, sigma_ce, rng=rng)

    # CE frequency mask
    mask = freqs < args.f_max_ce
    x = freqs[mask]
    y = omega_noisy[mask]
    sigma = sigma_ce[mask]

    # Priors
    priors = build_priors()

    from gwnet.inference import model_gwb
    likelihood_model = functools.partial(model_gwb, gwbnet=gwbnet)

    likelihood = CustomLikelihood(
        model=likelihood_model,
        x=x,
        y=y,
        sigma=sigma,
        sigma_rel=sigma_rel,
        prior_keys=PLPP_PARAM_KEYS,
    )

    bilby.utils.check_directory_exists_and_if_not_mkdir(args.output_dir)

    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        nlive=args.nlive,
        injection_parameters=injection_parameters,
        outdir=args.output_dir,
        label=args.label,
        dlogz=args.dlogz,
        resume=args.resume,
        npool=args.npool,
        use_mpi=args.use_mpi,
    )

    result.plot_corner(priors=True)
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
