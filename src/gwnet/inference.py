"""Inference utilities: likelihood, priors, PSD helpers for SGWB population inference."""

import numpy as np
import torch
from scipy.interpolate import interp1d

import bilby
from bilby.core.prior import Uniform, LogUniform, Gaussian

from pygwb.constants import H0

from gwnet.model import PLPP_PARAM_KEYS, make_input_format_torch


def build_priors() -> dict:
    """Return bilby prior dict for all 12 PLPP+MadauDickinson parameters."""
    return {
        'alpha':   Uniform(2., 5., '$\\alpha$'),
        'beta':    Gaussian(1.2, 0.9, '$\\beta$'),
        'delta_m': Gaussian(3.5, 0.4, '$\\delta_{m}$'),
        'lam':     Uniform(0, 0.25, '$\\lambda$'),
        'mmax':    Uniform(60, 100, '$m_{max}$'),
        'mmin':    Uniform(2, 7.5, '$m_{min}$'),
        'mpp':     Uniform(22, 34, '$\\mu_{pp}$'),
        'sigpp':   Uniform(1, 10, '$\\sigma_{pp}$'),
        'rate':    LogUniform(0.1, 100, '$\\mathcal{R}_0$'),
        'gamma':   Uniform(0.5, 6, '$\\gamma$'),
        'kappa':   Gaussian(5.6, 0.1, '$\\kappa$'),
        'z_peak':  Gaussian(1.9, 0.3, '$z_{peak}$'),
    }


def build_psd_sigma(
    freqs,
    delta_f: float = 1e-4,
    f_max: float = 2048.,
    f_low: float = 10.,
    noise_scale: float = 1e-5,
):
    """
    Compute CE noise sigma and PSD evaluated at freqs.

    Returns
    -------
    sigma_ce : np.ndarray
        Noise standard deviation at each frequency in freqs.
    psd_ce_at_freqs : np.ndarray
        CE PSD normalised by S_alpha at each frequency in freqs.
    """
    from pycbc.psd.analytical import CosmicExplorerP1600143
    flen = int(f_max / delta_f)
    psd_ce = CosmicExplorerP1600143(flen, delta_f, f_low)
    psd_freqs = psd_ce.sample_frequencies

    S_alpha = 3 * H0.si.value ** 2 / (10 * np.pi ** 2) / freqs ** 3

    psd_ce_func = interp1d(psd_freqs, psd_ce, kind='linear',
                           bounds_error=False, fill_value=0)
    psd_ce_at_freqs = psd_ce_func(freqs) / S_alpha
    sigma_ce = psd_ce_at_freqs * noise_scale

    return sigma_ce, psd_ce_at_freqs


def make_noisy_observation(omega: np.ndarray, sigma: np.ndarray, rng=None) -> np.ndarray:
    """Add Gaussian noise to an omega_gw spectrum."""
    if rng is None:
        rng = np.random.default_rng()
    return omega + rng.normal(scale=sigma)


def model_gwb(freqs, gwbnet, **params) -> np.ndarray:
    """
    Evaluate MLP surrogate to predict omega_gw.

    Parameters
    ----------
    freqs : array-like
        Frequency array.
    gwbnet : MLP
        Loaded torch model.
    **params : float
        Exactly 12 PLPP+MD parameters (keyed by PLPP_PARAM_KEYS).

    Returns
    -------
    np.ndarray, shape (len(freqs),)
        Predicted omega_gw values.
    """
    if len(params) != 12:
        raise ValueError(f"Expected 12 parameters, got {len(params)}")
    args = np.array([params[key] for key in PLPP_PARAM_KEYS], dtype=np.float32)
    nn_input = torch.from_numpy(make_input_format_torch(args, freqs=freqs))
    with torch.no_grad():
        nn_output = gwbnet(nn_input).numpy().squeeze()
    return np.exp(nn_output)


class CustomLikelihood(bilby.Likelihood):
    """
    Gaussian likelihood for SGWB population inference using the MLP surrogate.

    Efficiency improvements over the original pe_ce.py:
    - Pre-allocates (N_freqs, N_params+1) float32 buffer once in __init__
    - Pre-computes log(freqs) into buffer column 0 — never recomputed per call
    - log_likelihood() only updates the lambda columns each call
    - Uses torch.no_grad() and torch.from_numpy throughout
    """

    def __init__(self, model, x, y, sigma, sigma_rel, prior_keys):
        super().__init__(parameters=None)
        self.model = model
        self.x = x
        self.y = y
        self.sigma = sigma
        self.sigma_rel = sigma_rel
        self._prior_keys = list(prior_keys)

        n_freqs = len(x)
        n_params = len(prior_keys)
        self._input_buf = np.empty((n_freqs, n_params + 1), dtype=np.float32)
        self._input_buf[:, 0] = np.log(x).astype(np.float32)

    def log_likelihood(self, parameters=None) -> float:
        if parameters is None:
            parameters = self.parameters
        params_vec = np.array(
            [parameters[k] for k in self._prior_keys], dtype=np.float32
        )
        self._input_buf[:, 1:] = params_vec  # broadcast (n_freqs, n_params)
        nn_input = torch.from_numpy(self._input_buf)
        with torch.no_grad():
            predictions = np.exp(self.model(nn_input).numpy().squeeze())
        sigma_y = self.sigma_rel(self.x) * predictions
        residuals = self.y - predictions
        sigma_eff = np.sqrt(self.sigma ** 2 + sigma_y ** 2)
        log_l = -0.5 * np.sum(
            (residuals / sigma_eff) ** 2 + 2 * np.log(sigma_eff) + np.log(2 * np.pi)
        )
        return log_l
