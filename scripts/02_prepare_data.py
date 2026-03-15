"""Prepare training/test data from generated spectra.

Usage
-----
    python scripts/02_prepare_data.py \\
        --spectra-pattern "data/spectra/plpp/spectra_run*.json" \\
        --summary-file data/training/plpp/omega_summary_plpp.json \\
        --training-dir data/training/plpp \\
        --prefix plpp
"""

import argparse

from gwnet.model import PLPP_PARAM_KEYS
from gwnet.utils import summarize_omega_gw_spectra, split_summary_for_training


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare training/test data from spectra.")
    parser.add_argument("--spectra-pattern", required=True,
                        help="Glob pattern for spectra JSONs (quote it)")
    parser.add_argument("--summary-file", required=True,
                        help="Path to write omega summary JSON")
    parser.add_argument("--training-dir", required=True,
                        help="Directory to write train/test splits")
    parser.add_argument("--prefix", default="plpp",
                        help="Filename prefix for train/test files")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Fraction of data for test set")
    parser.add_argument("--seed", type=int, default=42, help="Split random seed")
    return parser.parse_args()


def main():
    args = parse_args()

    print("Summarising spectra...")
    summary = summarize_omega_gw_spectra(args.spectra_pattern, args.summary_file)

    print("Splitting into train/test...")
    split_summary_for_training(
        summary_data=summary,
        labels=PLPP_PARAM_KEYS,
        test_size=args.test_size,
        random_seed=args.seed,
        save_dir=args.training_dir,
        prefix=args.prefix,
    )
    print("Done.")


if __name__ == "__main__":
    main()
