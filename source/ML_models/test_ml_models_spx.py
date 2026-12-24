"""Evaluate the saved S&P 500 index (SPX) neural network against the sticky
strike model on randomly sampled later dates.

The neural network predicts the correction to today's implied volatility
(neural_net_iv_correction_spx.py). Sticky strike prices the option with
Black-Scholes using today's implied volatility for the same strike, with
nothing learned on top. Both are tested on the same sampled test data, so
their errors can be compared directly. Choose which to test with the booleans below.

Run from the repository root:
    python source/ML_models/test_ml_models_spx.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from source.ML_models.neural_networks import neural_net_iv_correction_spx as pipeline
from source.ML_models.test_ml_models_indv_stocks import PLOTS, mean_by_bucket, rmse_by_bucket


TEST_NN_IV_CORRECTION = True
TEST_STICKY_STRIKE = True         # Black-Scholes with today's IV, no correction

# Choose which error plots to draw (each is a 2x2 grid against the option characteristics).
PLOT_RMSE = True
PLOT_MEAN_ERROR = False           # signed: predicted − market, so over/underpricing shows

TEST_START = "2023-11-01"
TEST_END = "2023-12-31"


def sticky_strike_price(model, features, strike):
    """Sticky strike price, in the same form as the models' predict_price.

    Black-Scholes on the future date using today's implied volatility for the
    option's strike, with the S&P 500 dividend yield. `model` is unused; it is
    only there so this can be called like the others.
    """
    return pipeline.bs_price_over_strike(features, features["iv_today"]) * np.asarray(strike)


def load_models():
    """Return {name: (model, predict_price function, plot colour)} for the chosen models."""
    models = {}
    if TEST_NN_IV_CORRECTION:
        models["NN IV correction"] = (pipeline.load_model(), pipeline.predict_price, "deeppink")
    if TEST_STICKY_STRIKE:
        models["Sticky strike"] = (None, sticky_strike_price, "grey")
    if not models:
        raise ValueError("Set at least one of the TEST_ booleans to True")
    return models


def plot_by_feature(models, test_data, bucket_function, column_prefix, ylabel, title, file_suffix,
                    zero_line=False):
    """Draw the 2x2 grid of an error measure against each option characteristic and save it."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (column, xlabel) in zip(axes.flat, PLOTS):
        for name, (_, _, colour) in models.items():
            labels, values = bucket_function(test_data, column, f"{column_prefix}{name}")
            ax.plot(labels, values, "o-", color=colour, label=name)
        if zero_line:
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes.flat[0].legend()

    fig.suptitle(f"S&P 500 index options: {' vs '.join(models)} {title}")
    fig.tight_layout()
    file_name = "_".join(name.lower().replace(" ", "_") for name in models)
    figure_path = ROOT_DIR / "figures" / f"{file_name}_spx_{file_suffix}.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    print(f"Saved {title} plots to {figure_path}")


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
    print(f"Sampled S&P 500 index options with a future quote: {len(test_data):,}")

    for name, (model, predict_price, _) in models.items():
        predicted_prices = predict_price(model, test_data, test_data["strike"])
        rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
        # Signed error: positive means the model overprices, negative means it underprices.
        error = predicted_prices - actual_prices
        test_data[f"squared_error_{name}"] = error ** 2
        test_data[f"error_{name}"] = error
        print(f"{name} RMSE: ${rmse:.4f}   mean error: ${np.mean(error):+.4f}")

    if PLOT_RMSE:
        plot_by_feature(
            models, test_data, rmse_by_bucket, "squared_error_",
            ylabel="RMSE ($)",
            title="RMSE by option characteristics",
            file_suffix="rmse_by_feature",
        )
    if PLOT_MEAN_ERROR:
        plot_by_feature(
            models, test_data, mean_by_bucket, "error_",
            ylabel="Mean error, predicted − market ($)",
            title="mean error by option characteristics",
            file_suffix="mean_error_by_feature",
            zero_line=True,
        )
    if PLOT_RMSE or PLOT_MEAN_ERROR:
        plt.show()


if __name__ == "__main__":
    main()
