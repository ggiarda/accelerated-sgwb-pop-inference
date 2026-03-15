"""gwnet — neural network surrogate for accelerated SGWB population inference."""

from gwnet.simulator import Simulator
from gwnet.model import MLP, EarlyStopper, make_input_format_torch, set_seed, PLPP_PARAM_KEYS
from gwnet.utils import (
    load_lambda_samples,
    summarize_omega_gw_spectra,
    extract_features,
    split_summary_for_training,
)
from gwnet.inference import (
    CustomLikelihood,
    model_gwb,
    build_priors,
    build_psd_sigma,
    make_noisy_observation,
)

__version__ = "0.1.0"
