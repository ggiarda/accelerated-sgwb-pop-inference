# Developer Guide: accelerated-sgwb-pop-inference

Code companion for arXiv:2506.12572 — *Accelerated inference of binary black-hole populations from the stochastic gravitational-wave background*.

## Pipeline

```
Step 1: 01_generate_spectra.py  →  data/spectra/plpp/spectra_run_*.json
Step 2: 02_prepare_data.py      →  data/training/plpp/train_plpp.json + test_plpp.json
Step 3: 03_train_network.py     →  data/models/plpp/mlp_plpp.pth + sigma_rel_interpolator.pkl
Step 4: 04_run_inference.py     →  data/inference/plpp/outdir_ce/
```

**Pre-provided in the repo** (generated on cluster):
- `data/models/plpp/mlp_plpp.pth` — trained MLP
- `data/models/plpp/sigma_rel_interpolator.pkl` — relative uncertainty interpolator
- `data/inference/plpp/omega_plpp.json` — averaged spectra for injection study

## Package layout

```
src/gwnet/
├── __init__.py      public API
├── simulator.py     OmegaGW population simulator (gwpopulation / popstock)
├── utils.py         data I/O helpers
├── model.py         MLP, EarlyStopper, make_input_format_torch, set_seed
└── inference.py     CustomLikelihood, model_gwb, build_priors, build_psd_sigma
scripts/
├── 01_generate_spectra.py
├── 02_prepare_data.py
├── 03_train_network.py
└── 04_run_inference.py
tests/
├── test_utils.py
├── test_model.py
├── test_simulator.py
└── test_inference.py
```

## Setup

```bash
conda env create -f environment.yml
conda activate sgwb-pop-inference
pip install -e ".[dev]"
```

## Running the pipeline

### Step 1 — Generate spectra

**Local (2 runs, fast proposal):**
```bash
python scripts/01_generate_spectra.py \
  --lambdas-file data/hyperparameters/lambdas_plpp.json \
  --output-dir   data/spectra/plpp \
  --n-runs 2 --n-proposal 1000
```

**Cluster (SLURM array job, 100 runs):**
```bash
#SBATCH --array=0-99
python scripts/01_generate_spectra.py \
  --lambdas-file data/hyperparameters/lambdas_plpp.json \
  --output-dir   data/spectra/plpp \
  --run-id       $SLURM_ARRAY_TASK_ID \
  --n-proposal   1000000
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

Do **not** combine `--npool > 1` with `--use-mpi`.

## Running tests

```bash
pytest tests/ -v
```

## Key design decisions

- `PLPP_PARAM_KEYS` in `gwnet/model.py` is the single source of truth for parameter ordering.
- `CustomLikelihood` pre-allocates a `(N_freqs, 13)` float32 buffer and pre-fills the log(freq) column once — each of ~10⁶ likelihood calls only updates the 12 λ columns.
- `model_gwb` uses `torch.from_numpy` (zero-copy) and `torch.no_grad()` throughout.
- Scripts use `argparse` with explicit paths — no hard-coded paths anywhere in library code.
