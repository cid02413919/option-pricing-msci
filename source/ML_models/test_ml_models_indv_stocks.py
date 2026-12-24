"""Evaluate the saved stock-option models on randomly sampled later dates:
random forest, neural network, the random forest and neural network that
correct the lagged-IV Black-Scholes model, the random forest and neural network
that predict the future implied volatility, the random forest and neural network
that predict the correction to today's implied volatility, and plain lagged-IV
Black-Scholes (no correction) for comparison.

All models are tested on the same sampled test data, so their errors can be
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

from source.ML_models.random_forests import random_forest_indv_stocks as pipeline


TEST_RANDOM_FOREST = False
TEST_NEURAL_NET = False
TEST_RF_BS_CORRECTION = False
TEST_NN_BS_CORRECTION = True
TEST_RF_IV = False
TEST_NN_IV = True
TEST_RF_IV_CORRECTION = False
TEST_NN_IV_CORRECTION = False
TEST_LAGGED_IV_BS = True          # plain lagged-IV Black-Scholes, no correction

# Choose which error plots to draw (each is a 2x2 grid against the option characteristics).
PLOT_RMSE = True
PLOT_MEAN_ERROR = False           # signed: predicted − market, so over/underpricing shows

TEST_START = "2023-11-01"
TEST_END = "2023-12-31"
N_BINS = 10


def lagged_iv_bs_price(model, features, strike):
    """Lagged-IV Black-Scholes price, in the same form as the models' predict_price.

    Uses the same Black-Scholes calculation the correction models are built on.
    `model` is unused; it is only there so this can be called like the others.
    """
    from source.ML_models.random_forests.random_forest_bs_correction_indv_stocks import (
        lagged_iv_bs_over_strike,
    )
    return lagged_iv_bs_over_strike(features) * np.asarray(strike)


def load_models():
    """Return {name: (model, predict_price function, plot colour)} for the chosen models."""
    models = {}
    if TEST_RANDOM_FOREST:
        models["Random forest"] = (pipeline.load_model(), pipeline.predict_price, "teal")
    if TEST_NEURAL_NET:
        from source.ML_models.neural_networks import neural_net_indv_stocks as nn_pipeline
        models["Neural network"] = (nn_pipeline.load_model(), nn_pipeline.predict_price, "navy")
    if TEST_RF_BS_CORRECTION:
        from source.ML_models.random_forests import random_forest_bs_correction_indv_stocks as rf_bs
        models["RF BS correction"] = (rf_bs.load_model(), rf_bs.predict_price, "crimson")
    if TEST_NN_BS_CORRECTION:
        from source.ML_models.neural_networks import neural_net_bs_correction_indv_stocks as nn_bs
        models["NN BS correction"] = (nn_bs.load_model(), nn_bs.predict_price, "darkorange")
    if TEST_RF_IV:
        from source.ML_models.random_forests import random_forest_iv_indv_stocks as rf_iv
        models["RF IV"] = (rf_iv.load_model(), rf_iv.predict_price, "forestgreen")
    if TEST_NN_IV:
        from source.ML_models.neural_networks import neural_net_iv_indv_stocks as nn_iv
        models["NN IV"] = (nn_iv.load_model(), nn_iv.predict_price, "purple")
    if TEST_RF_IV_CORRECTION:
        from source.ML_models.random_forests import random_forest_iv_correction_indv_stocks as rf_ivc
        models["RF IV correction"] = (rf_ivc.load_model(), rf_ivc.predict_price, "olive")
    if TEST_NN_IV_CORRECTION:
        from source.ML_models.neural_networks import neural_net_iv_correction_indv_stocks as nn_ivc
        models["NN IV correction"] = (nn_ivc.load_model(), nn_ivc.predict_price, "deeppink")
    if TEST_LAGGED_IV_BS:
        # Not a trained model: Black-Scholes using today's IV, with nothing learned on top.
        models["Lagged IV BS"] = (None, lagged_iv_bs_price, "grey")
    if not models:
        raise ValueError("Set at least one of the TEST_ booleans to True")
    return models


def mean_by_bucket(data, column, value_column):
    """Return the mean of value_column and readable bucket labels for roughly equal-sized groups."""
    bin_count = min(N_BINS, data[column].nunique())
    if bin_count < 2:
        return [], []

    bucket = pd.qcut(data[column], q=bin_count, duplicates="drop")
    grouped = data.assign(bucket=bucket).groupby("bucket", observed=True)
    means = grouped[value_column].mean()
    labels = [f"{interval.left:.3g}–{interval.right:.3g}" for interval in means.index]
    return labels, means.to_list()


def rmse_by_bucket(data, column, error_column):
    """Return RMSE and readable bucket labels for roughly equal-sized groups."""
    labels, mean_squared = mean_by_bucket(data, column, error_column)
    return labels, list(np.sqrt(mean_squared))


PLOTS = [
    ("moneyness", "Future moneyness (spot / strike)"),
    ("days_to_expiry_future", "Days to expiry at future date"),
    ("market_price", "Future market option price ($)"),
    ("days_ahead", "Days ahead"),
]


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

    fig.suptitle(f"{' vs '.join(models)} {title}")
    fig.tight_layout()
    file_name = "_".join(name.lower().replace(" ", "_") for name in models)
    figure_path = ROOT_DIR / "figures" / f"{file_name}_indv_stocks_{file_suffix}.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    print(f"Saved {title} plots to {figure_path}")


def random_forest_features(models):
    """Return {name: (forest, feature names)} for the random forests being tested."""
    from source.ML_models.random_forests import random_forest_bs_correction_indv_stocks as rf_bs
    from source.ML_models.random_forests import random_forest_iv_indv_stocks as rf_iv
    from source.ML_models.random_forests import random_forest_iv_correction_indv_stocks as rf_ivc

    feature_lists = {
        "Random forest": pipeline.FEATURES,
        "RF BS correction": rf_bs.FEATURES,
        "RF IV": rf_iv.FEATURES,
        "RF IV correction": rf_ivc.FEATURES,
    }
    return {
        name: (models[name][0], features)
        for name, features in feature_lists.items()
        if name in models
    }


def print_feature_importance(forests):
    """Print each random forest's feature importance, most important first."""
    for name, (forest, features) in forests.items():
        print(f"\n{name} feature importance:")
        for feature, importance in sorted(
            zip(features, forest.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        ):
            print(f"{feature:28s} {importance:.4f}")


def main():
    models = load_models()

    # Sample the test data once, so every model is tested on the same options.
    # The data code is identical in all the model files, so the random
    # forest file's copy is used here.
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

    print_feature_importance(random_forest_features(models))


if __name__ == "__main__":
    main()
