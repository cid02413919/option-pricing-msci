"""A simple random forest that predicts S&P 500 (SPX) call option prices.

The idea:
  - A random forest is a collection of many decision trees.
  - Each tree is trained on a random sample of the data and asks a series of
    yes/no questions ("is moneyness > 1.05?", "is T < 0.1?") to reach a price.
  - The forest's prediction is the average of all the trees' predictions.

Steps in this script:
  1. Load the SPX option data (from source/data if saved, otherwise from WRDS)
  2. Keep only calls and clean the data
  3. Choose the features (inputs, X) and the future target (what we predict, y)
  4. Walk-forward test: price each month with a forest trained only on earlier months
  5. Measure how good the predictions are
  6. Plot predicted vs actual prices

Run from the repo root:  python source/ML_models/random_forests/random_forest.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

sys.path.append("source")
from classical_models.black_scholes.bs_funcs import black_scholes_call

# ---- What the forest predicts: every target set to True is run ----
PREDICT = {
    "price_over_S":    True,   # future option price / future S
    "bs_correction":   True,   # future price correction to Black-Scholes using the latest available IV
    "impl_volatility": True,   # future implied vol, then priced with Black-Scholes
}

USERNAME = "kairogers"     # WRDS username (only needed if the data isn't saved yet)
SECID = 108105
START, END = "2023-01-01", "2023-12-31"

DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "data",
                         f"cache_weekly_chains_{SECID}_{START}_{END}.pkl")


def to_price(test, prediction, target):
    """Turn the forest's prediction into a future call price."""
    if target == "bs_correction":
        return test["bs_price"] + prediction * test["S_future"]
    if target == "impl_volatility":
        return black_scholes_call(
            test["S_future"], test["strike"], prediction, test["r_today"], test["T"], test["q_today"]
        )
    return prediction * test["S_future"]


def main():
    # =============================================================================
    # 1. Load the data
    # =============================================================================
    # Weekly SPX option chains (secid 108105 = SPX). If the data has already been
    # downloaded (by this script or compare_funcs.py) it is loaded from source/data,
    # otherwise it is downloaded from WRDS and saved there for next time.
    if os.path.exists(DATA_FILE):
        print("Loading saved option data...")
        df = pd.read_pickle(DATA_FILE)
    else:
        print("No saved option data found, downloading from WRDS...")
        sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))  # so python can find data_importing
        from data_importing.data_import import multi_option_multi_day, return_multi_day, wednesdays

        trading_days = return_multi_day(USERNAME, START, END, lookback=0, secid=SECID, save=False).index
        dates = wednesdays(trading_days, START, END)
        df = multi_option_multi_day(USERNAME, dates, secid=SECID, save=False, calc_q=True)
        pd.to_pickle(df, DATA_FILE)

    # =============================================================================
    # 2. Keep only calls and clean the data
    # =============================================================================
    df = df[df["cp_flag"] == "C"]           # calls only
    df = df[df["best_bid"] > 0]             # drop options nobody is bidding on
    df = df[df["T"] > 0]                    # drop options expiring today
    df = df.dropna(subset=["S", "strike", "T", "r", "q", "mid", "impl_volatility"])

    # Turn the columns we use into plain floats
    for col in ["S", "strike", "T", "r", "q", "mid", "impl_volatility", "optionid"]:
        df[col] = df[col].astype(float)
    df = df.reset_index(drop=True)

    print(f"Number of call options: {len(df)}")

    # =============================================================================
    # 3. Features (X) and future target (y)
    # =============================================================================
    # Each row is a future quote, with the previous observed weekly chain as the
    # prediction date. Future S is an input, as requested.
    quotes = df.copy()
    dates = np.sort(quotes["date"].unique())
    previous_date = dict(zip(dates[1:], dates[:-1]))
    df = quotes[quotes["date"].isin(dates[1:])].copy()
    df["origin_date"] = df["date"].map(previous_date)
    df["S_future"] = df["S"]
    df["price_over_S"] = df["mid"] / df["S_future"]

    df["S_today"] = np.nan
    df["r_today"] = np.nan
    df["q_today"] = np.nan
    df["iv_lag"] = np.nan
    df["iv_age_days"] = np.nan
    df["is_new"] = 0
    df["atm_iv_lag"] = np.nan

    latest_iv = {}
    latest_iv_date = {}
    for origin_date, future in df.groupby("origin_date"):
        today = quotes[quotes["date"] == origin_date]
        today_by_id = today.set_index("optionid")
        exact_today = today_by_id.reindex(future["optionid"])

        today_iv = today_by_id["impl_volatility"].to_dict()
        today_iv_date = today_by_id["date"].to_dict()
        latest_iv.update(today_iv)
        latest_iv_date.update(today_iv_date)

        today_spot = today["S"].iloc[0]
        future_moneyness = future["strike"] / future["S_future"]
        tree = cKDTree(np.c_[today["strike"] / today_spot, np.sqrt(today["T"])])
        _, nearest = tree.query(np.c_[future_moneyness, np.sqrt(future["T"])])
        nearest_today = today.iloc[nearest].reset_index(drop=True)

        same_id_iv = future["optionid"].map(latest_iv)
        nearest_iv = pd.Series(nearest_today["impl_volatility"].to_numpy(), index=future.index)
        df.loc[future.index, "iv_lag"] = same_id_iv.fillna(nearest_iv)

        source_date = future["optionid"].map(latest_iv_date)
        source_date = source_date.fillna(pd.Series(origin_date, index=future.index))
        df.loc[future.index, "iv_age_days"] = (pd.Timestamp(origin_date) - pd.to_datetime(source_date)).dt.days
        df.loc[future.index, "is_new"] = exact_today["impl_volatility"].isna().astype(int).to_numpy()
        df.loc[future.index, "S_today"] = today_spot
        df.loc[future.index, "r_today"] = exact_today["r"].to_numpy()
        df.loc[future.index, "q_today"] = exact_today["q"].to_numpy()

        missing_terms = exact_today["r"].isna().to_numpy()
        df.loc[future.index[missing_terms], "r_today"] = nearest_today.loc[missing_terms, "r"].to_numpy()
        df.loc[future.index[missing_terms], "q_today"] = nearest_today.loc[missing_terms, "q"].to_numpy()

        atm = today[(today["strike"] / today_spot).between(0.98, 1.02)
                    & today["T"].between(20 / 365, 60 / 365)]
        df.loc[future.index, "atm_iv_lag"] = atm["impl_volatility"].median()

    # Future contract state, using today's rates and dividend yield.
    df["moneyness"] = df["strike"] / df["S_future"]
    forward = df["S_future"] * np.exp((df["r_today"] - df["q_today"]) * df["T"])
    df["log_mF"] = np.log(df["strike"] / forward)
    df["spot_ret"] = np.log(df["S_future"] / df["S_today"])

    d1 = (-df["log_mF"] + df["iv_lag"] ** 2 / 2 * df["T"]) / (df["iv_lag"] * np.sqrt(df["T"]))
    df["delta_lag"] = np.exp(-df["q_today"] * df["T"]) * norm.cdf(d1)

    FEATURES = [
        "S_today", "S_future", "moneyness", "T", "r_today", "q_today", "log_mF",
        "iv_lag", "iv_age_days", "delta_lag", "atm_iv_lag", "spot_ret", "is_new",
    ]

    df = df.dropna(subset=FEATURES)

    # Black-Scholes benchmark for the future date, based only on IV known by today.
    df["bs_price"] = black_scholes_call(
        df["S_future"], df["strike"], df["iv_lag"], df["r_today"], df["T"], df["q_today"]
    )
    df["bs_correction"] = (df["mid"] - df["bs_price"]) / df["S_future"]

    targets = [t for t, on in PREDICT.items() if on]

    # =============================================================================
    # 4. Walk-forward test (once for each target switched on)
    # =============================================================================
    # For each target month, train on earlier future-price examples, then predict it.
    # date is the future quote date; origin_date is the information date for its features.
    df["month"] = df["date"].dt.to_period("M")
    months = sorted(df["month"].unique())[2:]        # first two months are only used for training

    # Hyperparameters are tuned on the training-only months (Jan-Feb), so the
    # test months play no part in choosing them. TimeSeriesSplit validates on later dates.
    tune = df[df["month"] < months[0]].sort_values("date")
    param_options = {
        "n_estimators": [50, 100, 200],
        "min_samples_leaf": [1, 5, 20, 50, 200],
        "max_features": [1.0, 0.5, "sqrt"],
        "max_depth": [None, 10, 20],
    }

    monthly_rmse = pd.DataFrame(index=[str(m) for m in months])
    importances = {}
    for target in targets:
        print(f"\n---- Target: {target} ----")
        search = RandomizedSearchCV(
            RandomForestRegressor(random_state=0),
            param_options,
            n_iter=20,                               # try 20 random combinations
            cv=TimeSeriesSplit(n_splits=3),
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            random_state=0,
        )
        search.fit(tune[FEATURES], tune[target])
        print("Best hyperparameters:", search.best_params_)

        df[f"price_{target}"] = np.nan
        for month in months:
            train = df[df["month"] < month]
            test = df[df["month"] == month]

            model = RandomForestRegressor(**search.best_params_, n_jobs=-1, random_state=0)
            model.fit(train[FEATURES], train[target])
            df.loc[test.index, f"price_{target}"] = to_price(test, model.predict(test[FEATURES]), target)

            monthly_rmse.loc[str(month), target] = np.sqrt(mean_squared_error(test["mid"], df.loc[test.index, f"price_{target}"]))
            print(f"{month} done")

        importances[target] = model.feature_importances_     # from the last forest (trained on Jan-Nov)

    # =============================================================================
    # 5. How good are the predictions?
    # =============================================================================
    tested = df[df["month"].isin(months)]
    actual = tested["mid"]

    print("\nRMSE (index points) for each test month:")
    print(monthly_rmse.round(2).to_string())

    print("\nAll test months together (prices in index points):")
    summary = pd.DataFrame({
        target: {"RMSE": np.sqrt(mean_squared_error(actual, tested[f"price_{target}"])),
                 "R squared": r2_score(actual, tested[f"price_{target}"])}
        for target in targets
    }).T
    print(summary.round(4).to_string())

    print("\nFeature importance (higher = more useful):")
    print(pd.DataFrame(importances, index=FEATURES).round(3).to_string())

    # =============================================================================
    # 6. Plot predicted vs actual prices
    # =============================================================================
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 6), squeeze=False)
    max_price = actual.max()
    for ax, target in zip(axes[0], targets):
        ax.scatter(actual, tested[f"price_{target}"], s=2, alpha=0.3)
        ax.plot([0, max_price], [0, max_price], color="red", label="perfect prediction")
        ax.set_xlabel("Market price (mid)")
        ax.set_ylabel("Random forest price")
        ax.set_title(f"Target: {target}")
        ax.legend()
    fig.suptitle("SPX calls: random forest vs market (Mar-Dec 2023)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
