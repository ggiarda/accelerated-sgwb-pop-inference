# accelerated-sgwb-pop-inference

Code companion for [arXiv:2506.12572](https://arxiv.org/abs/2506.12572) — *Accelerated inference of binary black-hole populations from the stochastic gravitational-wave background*.

Neural network surrogate for fast evaluation of the SGWB spectrum, enabling efficient population inference with `bilby`/`dynesty`.

## Setup

```bash
conda env create -f environment.yml
conda activate sgwb-pop-inference
pip install -e ".[dev]"
```

## Pipeline

```
Step 1: 01_generate_spectra.py  →  data/spectra/plpp/spectra_run_*.json
Step 2: 02_prepare_data.py      →  data/training/plpp/train_plpp.json + test_plpp.json
Step 3: 03_train_network.py     →  data/models/plpp/mlp_plpp.pth + sigma_rel_interpolator.pkl
Step 4: 04_run_inference.py     →  data/inference/plpp/outdir_ce/
```

Pre-trained model files are provided in the repo:
- `data/models/plpp/mlp_plpp.pth`
- `data/models/plpp/sigma_rel_interpolator.pkl`
- `data/inference/plpp/omega_plpp.json`

To reproduce from scratch, run steps 1–4 in order. Steps 1 and 3 are computationally intensive and are designed to run on a cluster.

## Step 1 — Generate spectra

**Local (quick test):**
```bash
python scripts/01_generate_spectra.py \
  --lambdas-file data/hyperparameters/lambdas_plpp.json \
  --output-dir data/spectra/plpp \
  --n-runs 2 --n-proposal 1000
```

**Cluster (SLURM array, 100 runs):**
```bash
#SBATCH --array=0-99
python scripts/01_generate_spectra.py \
  --lambdas-file data/hyperparameters/lambdas_plpp.json \
  --output-dir   data/spectra/plpp \
  --run-id       $SLURM_ARRAY_TASK_ID \
  --n-proposal   1000000
```

## Step 2 — Prepare training data

```bash
python scripts/02_prepare_data.py \
  --spectra-pattern "data/spectra/plpp/spectra_run*.json" \
  --summary-file data/training/plpp/omega_summary_plpp.json \
  --training-dir data/training/plpp \
  --prefix plpp
```

## Step 3 — Train the network

```bash
python scripts/03_train_network.py \
  --train-file data/training/plpp/train_plpp.json \
  --test-file  data/training/plpp/test_plpp.json \
  --output-dir data/models/plpp
```

## Step 4 — Run inference

**Single-node (multiprocessing):**
```bash
python scripts/04_run_inference.py \
  --model-file     data/models/plpp/mlp_plpp.pth \
  --sigma-rel-file data/models/plpp/sigma_rel_interpolator.pkl \
  --data-file      data/inference/plpp/omega_plpp.json \
  --output-dir     data/inference/plpp/outdir_ce \
  --npool 4
```

**Multi-node (MPI):**
```bash
mpirun -n 16 python scripts/04_run_inference.py \
  --model-file     data/models/plpp/mlp_plpp.pth \
  --sigma-rel-file data/models/plpp/sigma_rel_interpolator.pkl \
  --data-file      data/inference/plpp/omega_plpp.json \
  --output-dir     data/inference/plpp/outdir_ce \
  --use-mpi --npool 1
```

> Do **not** combine `--npool > 1` with `--use-mpi`.

## Tests

```bash
pytest tests/ -v
```

## Citation

```bibtex
@article{2506.12572,
  title={Accelerated inference of binary black-hole populations from the stochastic gravitational-wave background},
  year={2025},
  eprint={2506.12572},
  archivePrefix={arXiv},
}
```
