"""Follow one stock option through its life and plot each model's predicted price.

On DATE we know the market price, spot and implied volatility of the option.
Every model then predicts the option's price on each later trading day until
expiry, using only what was known on DATE plus that day's spot, time left and
interest rate (the same inputs the models were trained with).

Set DATE, SECID and OPTIONID below. Leave OPTIONID = None to print a list of
eligible call options on DATE (calls whose life has no dividend ex-date).

Run from the repository root:
    python source/ML_models/ml_models_optionp_wrt_t.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wrds

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


USERNAME = "kairogers"
DATE = "2023-11-13"      # the day the market price is known; predictions start the day after
SECID = 101594           # OptionMetrics security id of the stock (101594 = AAPL)
OPTIONID = 157824302          # None = print eligible call options on DATE and stop

PLOT_RANDOM_FOREST = True
PLOT_NEURAL_NET = True
PLOT_RF_BS_CORRECTION = True
PLOT_NN_BS_CORRECTION = True
PLOT_RF_IV = False
PLOT_NN_IV = False
PLOT_LAGGED_IV_BS = True          # plain lagged-IV Black-Scholes, no correction

NO_DIVIDEND_DURING_LIFE = """
    NOT EXISTS (
        SELECT 1 FROM optionm.distrd AS d
        WHERE d.secid = p.secid AND d.distr_type = '1' AND d.cancel_flag = '0'
          AND d.ex_date > p.date AND d.ex_date <= p.exdate
    )
"""


# =============================================================================
# Models
# =============================================================================

def lagged_iv_bs_price(model, features, strike):
    """Lagged-IV Black-Scholes price, in the same form as the models' predict_price."""
    from source.ML_models.random_forests.random_forest_bs_correction_indv_stocks import (
        lagged_iv_bs_over_strike,
    )
    return lagged_iv_bs_over_strike(features) * np.asarray(strike)


def load_models():
    """Return {name: (model, predict_price function, plot colour)} for the chosen models."""
    models = {}
    if PLOT_RANDOM_FOREST:
        from source.ML_models.random_forests import random_forest_indv_stocks as rf
        models["Random forest"] = (rf.load_model(), rf.predict_price, "teal")
    if PLOT_NEURAL_NET:
        from source.ML_models.neural_networks import neural_net_indv_stocks as nn
        models["Neural network"] = (nn.load_model(), nn.predict_price, "navy")
    if PLOT_RF_BS_CORRECTION:
        from source.ML_models.random_forests import random_forest_bs_correction_indv_stocks as rf_bs
        models["RF BS correction"] = (rf_bs.load_model(), rf_bs.predict_price, "crimson")
    if PLOT_NN_BS_CORRECTION:
        from source.ML_models.neural_networks import neural_net_bs_correction_indv_stocks as nn_bs
        models["NN BS correction"] = (nn_bs.load_model(), nn_bs.predict_price, "darkorange")
    if PLOT_RF_IV:
        from source.ML_models.random_forests import random_forest_iv_indv_stocks as rf_iv
        models["RF IV"] = (rf_iv.load_model(), rf_iv.predict_price, "forestgreen")
    if PLOT_NN_IV:
        from source.ML_models.neural_networks import neural_net_iv_indv_stocks as nn_iv
        models["NN IV"] = (nn_iv.load_model(), nn_iv.predict_price, "purple")
    if PLOT_LAGGED_IV_BS:
        models["Lagged IV BS"] = (None, lagged_iv_bs_price, "grey")
    if not models:
        raise ValueError("Set at least one of the PLOT_ booleans to True")
    return models


# =============================================================================
# Data
# =============================================================================

def list_eligible_options(db):
    """Print call options on DATE with a valid quote and no dividend ex-date before expiry.

    Options whose life overlaps a dividend ex-date are not shown.
    """
    year = pd.Timestamp(DATE).year
    options = db.raw_sql(f"""
        SELECT p.optionid, p.exdate AS expiry, p.exdate - p.date AS days_to_expiry,
               p.strike_price / 1000 AS strike,
               (p.best_bid + p.best_offer) / 2 AS mid, p.impl_volatility
        FROM optionm.opprcd{year} AS p
        WHERE p.secid = {SECID} AND p.date = '{DATE}' AND p.cp_flag = 'C'
          AND p.best_bid > 0 AND p.impl_volatility IS NOT NULL
          AND p.exdate > p.date
          AND {NO_DIVIDEND_DURING_LIFE}
        ORDER BY p.exdate, p.strike_price
    """, date_cols=["expiry"])

    if not options.empty:
        options["optionid"] = options["optionid"].astype("int64")
        print(f"Call options for secid {SECID} on {DATE} with no dividend ex-date before expiry:")
        print(options.to_string(index=False))
        print("\nSet OPTIONID to one of these and run again.")
        return

    # Nothing eligible: explain why.
    quotes_that_day = db.raw_sql(f"""
        SELECT COUNT(*) AS n FROM optionm.opprcd{year}
        WHERE secid = {SECID} AND date = '{DATE}'
    """)["n"].iloc[0]
    if quotes_that_day == 0:
        print(f"No option quotes for secid {SECID} on {DATE}: not a trading day "
              "(weekend or holiday), or no data for this stock.")
        return
    next_ex_date = db.raw_sql(f"""
        SELECT MIN(ex_date) AS ex_date FROM optionm.distrd
        WHERE secid = {SECID} AND distr_type = '1' AND cancel_flag = '0'
          AND ex_date > '{DATE}'
    """, date_cols=["ex_date"])["ex_date"].iloc[0]
    print(f"No eligible call options for secid {SECID} on {DATE}.")
    print(f"The next dividend ex-date is {next_ex_date:%Y-%m-%d}, and every call option "
          "trading that day expires on or after it.")
    print("Pick a DATE on or after the ex-date, or a stock that does not pay dividends.")


def load_option_life(db):
    """Return the option's quote on DATE and its quotes on every later day until expiry."""
    date = pd.Timestamp(DATE)
    start = db.raw_sql(f"""
        SELECT p.date, p.exdate, p.cp_flag, p.strike_price, p.impl_volatility,
               p.best_bid, p.best_offer, sp.close AS spot,
               {NO_DIVIDEND_DURING_LIFE} AS no_dividend
        FROM optionm.opprcd{date.year} AS p
        JOIN optionm.secprd{date.year} AS sp ON sp.secid = p.secid AND sp.date = p.date
        WHERE p.optionid = {OPTIONID} AND p.secid = {SECID} AND p.date = '{DATE}'
    """, date_cols=["date", "exdate"])
    if start.empty:
        raise ValueError(f"Option {OPTIONID} (secid {SECID}) has no quote on {DATE}")
    start = start.iloc[0]
    if start["cp_flag"] != "C":
        raise ValueError("The models were trained on calls only; pick a call option")
    if not start["no_dividend"]:
        raise ValueError("A dividend ex-date falls within this option's life; pick another option")
    if pd.isna(start["impl_volatility"]):
        raise ValueError(f"Option {OPTIONID} has no implied volatility on {DATE}")

    exdate = start["exdate"]
    later = pd.concat([
        db.raw_sql(f"""
            SELECT p.date, p.best_bid, p.best_offer, sp.close AS spot
            FROM optionm.opprcd{year} AS p
            JOIN optionm.secprd{year} AS sp ON sp.secid = p.secid AND sp.date = p.date
            WHERE p.optionid = {OPTIONID}
              AND p.date > '{DATE}' AND p.date <= '{exdate:%Y-%m-%d}'
              AND p.best_bid > 0 AND p.best_offer IS NOT NULL
        """, date_cols=["date"])
        for year in range(date.year, exdate.year + 1)
    ], ignore_index=True).sort_values("date", ignore_index=True)
    if later.empty:
        raise ValueError(f"Option {OPTIONID} has no quotes after {DATE}")

    # Risk-free rate on each later day, interpolated to the option's remaining life.
    zero_curve = db.raw_sql(f"""
        SELECT date, days, rate FROM optionm.zerocd
        WHERE date > '{DATE}' AND date <= '{exdate:%Y-%m-%d}'
        ORDER BY date, days
    """, date_cols=["date"])
    later["r"] = np.nan
    days_left = (exdate - later["date"]).dt.days
    for day, curve in zero_curve.groupby("date"):
        rows = later["date"] == day
        later.loc[rows, "r"] = np.interp(days_left[rows], curve["days"], curve["rate"]) / 100
    return start, later


def make_features(start, later):
    """Build one row of model inputs for each later day, in the same form as training."""
    strike = float(start["strike_price"]) / 1000
    exdate = start["exdate"]
    features = pd.DataFrame({
        "date": later["date"],
        "spot_to_strike_today": float(start["spot"]) / strike,
        "spot_to_strike_future": later["spot"].astype(float) / strike,
        "days_to_expiry_future": (exdate - later["date"]).dt.days.astype(float),
        "iv_today": float(start["impl_volatility"]),
        "r_future": later["r"].astype(float),
        "market_price": (later["best_bid"] + later["best_offer"]).astype(float) / 2,
    })
    return features, strike


# =============================================================================
# Plot
# =============================================================================

def main():
    db = wrds.Connection(wrds_username=USERNAME)
    try:
        if OPTIONID is None:
            list_eligible_options(db)
            return
        start, later = load_option_life(db)
    finally:
        db.close()

    features, strike = make_features(start, later)
    start_price = (float(start["best_bid"]) + float(start["best_offer"])) / 2
    expiry = start["exdate"]
    days_left = (expiry - pd.Timestamp(DATE)).days
    print(f"Option {OPTIONID}, secid {SECID}: strike {strike:g}")
    print(f"Expires {expiry:%Y-%m-%d} ({days_left} days after {DATE})")
    print(f"On {DATE}: market price ${start_price:.2f}, IV {float(start['impl_volatility']):.3f}")
    print(f"Predicting {len(features)} later trading days\n")

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(features["date"], features["market_price"], "o-", color="black", lw=2, ms=3,
            label="Market price")
    ax.plot(pd.Timestamp(DATE), start_price, "*", color="black", ms=14,
            label=f"Known price on {DATE}")

    for name, (model, predict_price, colour) in load_models().items():
        predicted = predict_price(model, features, strike)
        rmse = np.sqrt(np.mean((features["market_price"] - predicted) ** 2))
        print(f"{name:18s} RMSE along the path: ${rmse:.4f}")
        ax.plot(features["date"], predicted, "-", color=colour, lw=1.5, label=name)

    ax.set_xlabel("Date")
    ax.set_ylabel("Option price ($)")
    ax.set_title(f"Option {OPTIONID} (secid {SECID}), strike {strike:g}, "
                 f"expires {expiry:%Y-%m-%d}: predictions from {DATE}",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()

    figure_path = ROOT_DIR / "figures" / f"ml_models_optionp_wrt_t_{SECID}_{OPTIONID}_{DATE}.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved plot to {figure_path}")
    plt.show()


if __name__ == "__main__":
    main()
