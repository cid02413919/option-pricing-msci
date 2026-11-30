"""Evaluate the saved stock-option models (random forest and/or neural network)
on randomly sampled later dates.

Both models are tested on the same sampled test data, so their errors can be
compared directly. Choose which models to test with the booleans below.

Run from the repository root:
    python source/ML_models/test_ml_models_indv_stocks.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from source.ML_models import random_forest_indv_stocks as pipeline


TEST_RANDOM_FOREST = True
TEST_NEURAL_NET = True

TEST_START = "2023-11-01"
TEST_END = "2023-12-31"
N_BINS = 10


def load_models():
    """Return {name: (model, predict_price function, plot colour)} for the chosen models."""
    models = {}
    if TEST_RANDOM_FOREST:
        models["Random forest"] = (pipeline.load_model(), pipeline.predict_price, "teal")
    if TEST_NEURAL_NET:
        from source.ML_models import neural_net_indv_stocks as nn_pipeline
        models["Neural network"] = (nn_pipeline.load_model(), nn_pipeline.predict_price, "navy")
    if not models:
        raise ValueError("Set TEST_RANDOM_FOREST and/or TEST_NEURAL_NET to True")
    return models


def rmse_by_bucket(data, column, error_column):
    """Return RMSE and readable bucket labels for roughly equal-sized groups."""
    bin_count = min(N_BINS, data[column].nunique())
    if bin_count < 2:
        return [], []

    bucket = pd.qcut(data[column], q=bin_count, duplicates="drop")
    grouped = data.assign(bucket=bucket).groupby("bucket", observed=True)
    rmse = np.sqrt(grouped[error_column].mean())
    labels = [f"{interval.left:.3g}–{interval.right:.3g}" for interval in rmse.index]
    return labels, rmse.to_list()


def main():
    models = load_models()

    # Sample the test data once, so every model is tested on the same options.
    pipeline.START = TEST_START
    pipeline.END = TEST_END
    origins, future_quotes = pipeline.load_quotes()
    test_data = pipeline.make_training_data(origins, future_quotes)

    actual_prices = test_data["price_over_strike"] * test_data["strike"]
    test_data = test_data.assign(
        moneyness=test_data["spot_to_strike_future"],
        market_price=actual_prices,
    )

    print(f"Test dates: {TEST_START} to {TEST_END}")
    print(f"Sampled options with a future quote: {len(test_data):,}")

    for name, (model, predict_price, _) in models.items():
        predicted_prices = predict_price(model, test_data, test_data["strike"])
        rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
        test_data[f"squared_error_{name}"] = (actual_prices - predicted_prices) ** 2
        print(f"{name} RMSE: ${rmse:.4f}")

    plots = [
        ("moneyness", "Future moneyness (spot / strike)"),
        ("days_to_expiry_future", "Days to expiry at future date"),
        ("market_price", "Future market option price ($)"),
        ("days_ahead", "Days ahead"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (column, xlabel) in zip(axes.flat, plots):
        for name, (_, _, colour) in models.items():
            labels, values = rmse_by_bucket(test_data, column, f"squared_error_{name}")
            ax.plot(labels, values, "o-", color=colour, label=name)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("RMSE ($)")
        ax.tick_params(axis="x", labelrotation=35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes.flat[0].legend()

    fig.suptitle(f"{' vs '.join(models)} RMSE by option characteristics")
    fig.tight_layout()
    file_name = "_".join(name.lower().replace(" ", "_") for name in models)
    figure_path = ROOT_DIR / "figures" / f"{file_name}_indv_stocks_rmse_by_feature.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Saved RMSE plots to {figure_path}")

    if TEST_RANDOM_FOREST:
        forest = models["Random forest"][0]
        print("\nRandom forest feature importance:")
        for name, importance in sorted(
            zip(pipeline.FEATURES, forest.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        ):
            print(f"{name:28s} {importance:.4f}")


if __name__ == "__main__":
    main()
