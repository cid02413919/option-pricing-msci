"""Train a neural network on sampled S&P 500 constituent-stock options.

The data is sampled in exactly the same way as random_forest_indv_stocks.py
(the sampling functions are imported from there), so the two models can be
compared fairly.

Run from the repository root with:
    python source/ML_models/neural_net_indv_stocks.py

After training, load the fitted network in another script with:
    from source.ML_models.neural_net_indv_stocks import load_model, predict_price
    model = load_model()
    prices = predict_price(model, features, strike)
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from source.ML_models.random_forest_indv_stocks import (
    FEATURES,
    load_quotes,
    make_training_data,
)


MODEL_PATH = Path(__file__).resolve().parent / "saved" / "neural_net_indv_stocks.pt"
EPOCHS = 50
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
RANDOM_SEED = 0


class OptionNet(nn.Module):
    """A small fully connected network: 4 features -> 64 -> 64 -> 1 price."""

    def __init__(self, n_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def train_model(training_data):
    """Fit the network to all supplied training rows; no test split is used."""
    torch.manual_seed(RANDOM_SEED)

    X = training_data[FEATURES].to_numpy(np.float32)
    y = training_data["price_over_strike"].to_numpy(np.float32)

    # Neural networks train best when inputs and target are on a similar scale,
    # so shift and scale every column to mean 0 and standard deviation 1.
    x_mean, x_std = X.mean(axis=0), X.std(axis=0)
    y_mean, y_std = y.mean(), y.std()
    X = torch.tensor((X - x_mean) / x_std)
    y = torch.tensor((y - y_mean) / y_std)

    net = OptionNet(len(FEATURES))
    optimiser = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    for epoch in range(EPOCHS):
        # Visit the rows in a new random order each epoch, a batch at a time.
        order = torch.randperm(len(X))
        total_loss = 0.0
        for start in range(0, len(X), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            prediction = net(X[batch])
            loss = loss_fn(prediction, y[batch])

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(batch)
        print(f"Epoch {epoch + 1}/{EPOCHS}: mean squared error {total_loss / len(X):.4f}")

    net.eval()
    return {
        "net": net,
        "x_mean": x_mean, "x_std": x_std,
        "y_mean": y_mean, "y_std": y_std,
    }


def load_model(path=MODEL_PATH):
    """Load the trained network together with its scaling constants."""
    bundle = torch.load(path, weights_only=False)
    net = OptionNet(len(FEATURES))
    net.load_state_dict(bundle["state_dict"])
    net.eval()
    return {**bundle["scaling"], "net": net}


def predict_price(model, features, strike):
    """Predict option prices from rows containing FEATURES and matching strikes."""
    X = features[FEATURES].to_numpy(np.float32)
    X = torch.tensor((X - model["x_mean"]) / model["x_std"])
    with torch.no_grad():
        scaled = model["net"](X).numpy()
    price_over_strike = scaled * model["y_std"] + model["y_mean"]
    return price_over_strike * np.asarray(strike)


def main():
    origins, future_quotes = load_quotes()
    training_data = make_training_data(origins, future_quotes)
    model = train_model(training_data)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model["net"].state_dict(),
        "scaling": {k: model[k] for k in ("x_mean", "x_std", "y_mean", "y_std")},
        "features": FEATURES,
    }, MODEL_PATH)
    print(f"Trained on {len(training_data):,} sampled future-price rows.")
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
