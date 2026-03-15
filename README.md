# accelerated-sgwb-pop-inference

Code companion for [Giarda et al. (2025)](https://doi.org/10.1088/1361-6382/ae07a0), *Accelerated inference of binary black-hole populations from the stochastic gravitational-wave background*, Classical and Quantum Gravity **42**, 195015. The repository implements a neural network surrogate that replaces expensive SGWB spectrum evaluations, enabling efficient Bayesian population inference with `bilby`/`dynesty` on laptop-scale hardware.

## Installation

```bash
conda env create -f environment.yml
conda activate sgwb-pop-inference
pip install -e ".[dev]"
```

## Pipeline

The pipeline consists of four sequential steps:

1. **Generate spectra** — sample hyperparameter space and compute SGWB spectra
2. **Prepare training data** — aggregate spectra into train/test splits
3. **Train the network** — fit an MLP surrogate to the spectrum evaluations
4. **Run inference** — sample the posterior with `bilby`/`dynesty` using the surrogate

Pre-trained model files are included in the repository and are sufficient to run Step 4 directly:
- `data/models/plpp/mlp_plpp.pth`
- `data/models/plpp/sigma_rel_interpolator.pkl`
- `data/inference/plpp/omega_plpp.json`

To reproduce all steps from scratch, run Steps 1–4 in order. Steps 1 and 3 are computationally intensive and are designed to run on a cluster.

### Step 1 — Generate spectra

```bash
python scripts/01_generate_spectra.py \
  --lambdas-file data/hyperparameters/lambdas_plpp.json \
  --output-dir   data/spectra/plpp \
  --n-runs 2 --n-proposal 1000
```

### Step 2 — Prepare training data

```bash
python scripts/02_prepare_data.py \
  --spectra-pattern "data/spectra/plpp/spectra_run*.json" \
  --summary-file data/training/plpp/omega_summary_plpp.json \
  --training-dir data/training/plpp \
  --prefix plpp
```

### Step 3 — Train the network

```bash
python scripts/03_train_network.py \
  --train-file data/training/plpp/train_plpp.json \
  --test-file  data/training/plpp/test_plpp.json \
  --output-dir data/models/plpp
```

### Step 4 — Run inference

```bash
python scripts/04_run_inference.py \
  --model-file     data/models/plpp/mlp_plpp.pth \
  --sigma-rel-file data/models/plpp/sigma_rel_interpolator.pkl \
  --data-file      data/inference/plpp/omega_plpp.json \
  --output-dir     data/inference/plpp/outdir_ce \
  --npool 4
```

#### Quick local test

The following command runs inference with reduced sampler settings and completes in minutes on a laptop using the pre-trained model already in the repository:

```bash
python scripts/04_run_inference.py \
  --model-file     data/models/plpp/mlp_plpp.pth \
  --sigma-rel-file data/models/plpp/sigma_rel_interpolator.pkl \
  --data-file      data/inference/plpp/omega_plpp.json \
  --output-dir     data/inference/plpp/outdir_ce_test \
  --npool 4 \
  --nlive 100 --dlogz 0.5
```

#### Checking results

To print a posterior summary table (median and 90% CI for each parameter vs. injected values):

```bash
python scripts/05_check_result.py <output-dir>/<label>_result.json
```

Add `--plot` to regenerate the corner plot.

## Results

A corner plot is automatically generated at `<output-dir>/<label>_corner.png` upon completion. To reload a saved result and re-plot:

```python
import bilby
result = bilby.result.read_in_result("data/inference/plpp/outdir_ce/inference_ce_result.json")
result.plot_corner(priors=True)
```

## Tests

```bash
pytest tests/ -v
```

## Citation

```bibtex
@article{Giarda2025Accelerated,
  author  = {Giarda, G. and Renzini, A.~I. and Pacilio, C. and Gerosa, D.},
  title   = {Accelerated inference of binary black-hole populations from the stochastic gravitational-wave background},
  journal = {Classical and Quantum Gravity},
  year    = {2025},
  volume  = {42},
  number  = {19},
  pages   = {195015},
  doi     = {10.1088/1361-6382/ae07a0},
}
```
