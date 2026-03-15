"""Inspect a bilby result JSON: print posterior summary and optionally regenerate corner plot."""

import argparse

import bilby
import numpy as np

from gwnet.model import PLPP_PARAM_KEYS


def print_summary(result):
    header = f"{'Parameter':<12}  {'Injected':>10}  {'Median':>10}  {'90% CI'}"
    print(header)
    print("-" * len(header))

    injection = result.injection_parameters or {}

    for param in PLPP_PARAM_KEYS:
        injected = injection.get(param, None)
        injected_str = f"{injected:.4g}" if injected is not None else "N/A"

        if param in result.posterior.columns:
            q5, q50, q95 = result.posterior[param].quantile([0.05, 0.5, 0.95])
            median_str = f"{q50:.4g}"
            ci_str = f"[{q5:.4g}, {q95:.4g}]"
        else:
            median_str = "N/A"
            ci_str = "N/A"

        print(f"{param:<12}  {injected_str:>10}  {median_str:>10}  {ci_str}")


def main():
    parser = argparse.ArgumentParser(
        description="Print posterior summary for a bilby result JSON."
    )
    parser.add_argument("result_file", help="Path to bilby result JSON file")
    parser.add_argument(
        "--plot", action="store_true", help="Regenerate corner plot"
    )
    args = parser.parse_args()

    result = bilby.result.read_in_result(args.result_file)
    print_summary(result)

    if args.plot:
        result.plot_corner(priors=True)
        print("\nCorner plot saved.")


if __name__ == "__main__":
    main()
