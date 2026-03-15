"""Train the MLP surrogate for OmegaGW population inference.

Usage
-----
    python scripts/03_train_network.py \\
        --train-file data/training/plpp/train_plpp.json \\
        --test-file  data/training/plpp/test_plpp.json \\
        --output-dir data/models/plpp

Smoke test (fast):
    python scripts/03_train_network.py \\
        --train-file /tmp/test_training/train_plpp.json \\
        --output-dir /tmp/test_models \\
        --epochs 5 --n-freqs 10
"""

import argparse
import json
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from scipy.interpolate import interp1d
from torch.utils.data import DataLoader, TensorDataset, random_split

from gwnet.model import MLP, EarlyStopper, make_input_format_torch, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train MLP surrogate.")
    parser.add_argument("--train-file", required=True, help="Path to train_plpp.json")
    parser.add_argument("--test-file", default=None,
                        help="Optional path to test_plpp.json (for sigma_rel generation)")
    parser.add_argument("--output-dir", required=True,
                        help="Directory for model and logs")
    parser.add_argument("--model-name", default="mlp_plpp.pth", help="Final model filename")
    parser.add_argument("--checkpoint-name", default="best_model.pth",
                        help="Early-stop checkpoint filename")
    parser.add_argument("--n-freqs", type=int, default=400,
                        help="Number of log-spaced frequency points")
    parser.add_argument("--f-min", type=float, default=10.0, help="Min frequency (Hz)")
    parser.add_argument("--f-max", type=float, default=2000.0, help="Max frequency (Hz)")
    parser.add_argument("--epochs", type=int, default=1000, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation fraction")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--es-tol", type=float, default=1e-4,
                        help="Early stopping relative tolerance")
    parser.add_argument("--lr-patience", type=int, default=5,
                        help="LR scheduler patience")
    parser.add_argument("--lr-factor", type=float, default=0.5,
                        help="LR scheduler reduction factor")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, args.checkpoint_name)

    freqs = np.logspace(
        np.log(args.f_min), np.log(args.f_max),
        num=args.n_freqs, base=np.e
    )

    with open(args.train_file, "r") as f:
        data = json.load(f)

    Xtrain = np.array(data["X_train"])
    ytrain = np.array(data["y_train"])

    ytrain = np.log(ytrain.transpose(0, 2, 1).reshape(-1, 2))
    Xtrain = make_input_format_torch(Xtrain, freqs)

    ytrain_t = torch.tensor(ytrain, dtype=torch.float32)[:, 0].unsqueeze(1)
    Xtrain_t = torch.tensor(Xtrain, dtype=torch.float32)

    input_size = Xtrain_t.shape[1]
    output_size = ytrain_t.shape[1]

    ytrain_norm = (ytrain_t - torch.mean(ytrain_t, dim=0)) / torch.std(ytrain_t, dim=0)

    model = MLP(input_size, output_size)
    model.compute_input_normalization_params(Xtrain_t)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience
    )

    dataset = TensorDataset(Xtrain_t, ytrain_norm)
    val_size = int(args.val_split * len(dataset))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    early_stopper = EarlyStopper(
        patience=args.patience, tol=args.es_tol,
        model=model, checkpoint_path=checkpoint_path
    )

    train_losses, val_losses = [], []

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}/{args.epochs}  "
              f"train={train_loss:.6f}  val={val_loss:.6f}")

        scheduler.step(val_loss)

        if early_stopper.early_stop(val_loss):
            print(f"Early stopping at epoch {epoch + 1}")
            break

    print("Loading best saved model...")
    model = torch.load(checkpoint_path, weights_only=False)
    model.compute_output_normalization_params(ytrain_t)

    model_path = os.path.join(args.output_dir, args.model_name)
    torch.save(model, model_path)
    print(f"Model saved: {model_path}")

    log_path = os.path.join(args.output_dir, "training_log.json")
    with open(log_path, "w") as f:
        json.dump({
            "train_losses": train_losses,
            "val_losses": val_losses,
            "epochs_trained": len(train_losses),
        }, f, indent=4)
    print(f"Training log saved: {log_path}")

    if args.test_file:
        print("Computing sigma_rel from test set...")
        with open(args.test_file, "r") as f:
            test_data = json.load(f)

        Xtest = np.array(test_data["X_test"])
        ytest = np.array(test_data["y_test"])

        ytest_omega = ytest[:, :, 0]  # mean omega, shape (N_samples, N_freqs)

        model.eval()
        predictions = []
        for i in range(len(Xtest)):
            x_i = make_input_format_torch(Xtest[i:i+1], freqs)
            t_i = torch.tensor(x_i, dtype=torch.float32)
            with torch.no_grad():
                pred = np.exp(model(t_i).numpy().squeeze())
            predictions.append(pred)

        predictions = np.array(predictions)  # (N_samples, N_freqs)
        sigma_rel_vals = np.std(predictions - ytest_omega, axis=0) / np.mean(predictions, axis=0)

        sigma_rel_interp = interp1d(freqs, sigma_rel_vals, kind="linear",
                                    bounds_error=False, fill_value="extrapolate")

        pkl_path = os.path.join(args.output_dir, "sigma_rel_interpolator.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(sigma_rel_interp, f)
        print(f"sigma_rel interpolator saved: {pkl_path}")


if __name__ == "__main__":
    main()
