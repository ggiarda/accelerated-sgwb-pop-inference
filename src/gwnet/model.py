"""Neural network model and training utilities for SGWB population inference."""

import random

import numpy as np
import torch
import torch.nn as nn

PLPP_PARAM_KEYS = [
    'alpha', 'beta', 'delta_m', 'lam', 'mmax', 'mmin', 'mpp',
    'sigpp', 'rate', 'gamma', 'kappa', 'z_peak',
]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_input_format_torch(
    lambdas: np.ndarray,
    freqs: np.ndarray,
) -> np.ndarray:
    """
    Build (N_freqs * N_lambdas, N_params+1) float32 input array for the MLP.

    Column 0 is log(freq); columns 1..N are the population parameters.
    Output dtype is explicitly float32, enabling zero-copy torch.from_numpy().
    """
    lambdas = np.atleast_2d(np.asarray(lambdas, dtype=np.float32))  # (N, P)
    log_freqs = np.log(np.asarray(freqs, dtype=np.float32))          # (F,)
    N, P = lambdas.shape
    F = log_freqs.shape[0]
    freq_col = np.tile(log_freqs, N).reshape(-1, 1)    # (N*F, 1)
    lambda_cols = np.repeat(lambdas, F, axis=0)         # (N*F, P)
    return np.concatenate([freq_col, lambda_cols], axis=1)  # (N*F, P+1)


class MLP(nn.Module):
    def __init__(self, input_size, output_size):
        super(MLP, self).__init__()
        self.hidden1 = nn.Linear(input_size, 128)
        self.hidden2 = nn.Linear(128, 64)
        self.output = nn.Linear(64, output_size)

        self.input_mean = None
        self.input_std = None

        self.output_mean = None
        self.output_std = None

    def normalize_input(self, x):
        if self.input_mean is not None and self.input_std is not None:
            x = (x - self.input_mean) / self.input_std
        return x

    def denormalize_output(self, x):
        if self.output_mean is not None and self.output_std is not None:
            x = (x * self.output_std) + self.output_mean
        return x

    def forward(self, x):
        x = self.normalize_input(x)
        x = torch.relu(self.hidden1(x))
        x = torch.relu(self.hidden2(x))
        x = self.output(x)
        x = self.denormalize_output(x)
        return x

    def compute_input_normalization_params(self, x):
        self.input_mean = torch.mean(x, dim=0)
        self.input_std = torch.std(x, dim=0)

    def compute_output_normalization_params(self, x):
        self.output_mean = torch.mean(x, dim=0)
        self.output_std = torch.std(x, dim=0)


class EarlyStopper:
    def __init__(self, patience=3, tol=0.0, model=None, checkpoint_path="best_model.pth"):
        self.patience = patience
        self.tol = tol
        self.counter = 0
        self.min_validation_loss = float('inf')
        self.model = model
        self.checkpoint_path = checkpoint_path

    def early_stop(self, validation_loss) -> bool:
        if validation_loss < self.min_validation_loss * (1 - self.tol):
            self.min_validation_loss = validation_loss
            self.counter = 0
            if self.model is not None:
                torch.save(self.model, self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print("Restoring best model before stopping...")
                if self.model is not None:
                    self.model = torch.load(self.checkpoint_path, weights_only=False)
                return True
        return False
