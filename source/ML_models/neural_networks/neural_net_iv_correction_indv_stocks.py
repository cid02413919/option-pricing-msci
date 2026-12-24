"""Train a neural network that predicts the correction to today's implied volatility.

The network predicts how much the option's implied volatility changes
between today and the future date, adds it to today's IV, then prices the
option with Black-Scholes using that volatility:

    target          = iv_future - iv_today
    predicted IV    = iv_today + predicted correction
    predicted price = Black-Scholes(future spot, strike, predicted IV, r, time left)

Run from the repository root with:
    python source/ML_models/neural_networks/neural_net_iv_correction_indv_stocks.py

After training, load the fitted model in another script with:
    from source.ML_models.neural_networks.neural_net_iv_correction_indv_stocks import load_model, predict_price
    model = load_model()
    prices = predict_price(model, features, strike)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wrds

SOURCE_DIR = Path(__file__).resolve().parents[2]
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from classical_models.black_scholes.bs_funcs import black_scholes_call
from data_importing.data_import import return_multi_day


MODEL_PATH = Path(__file__).resolve().parents[1] / "saved" / "neural_net_iv_correction_indv_stocks.pt"
USERNAME = "kairogers"
SPX_SECID = 108105
START, END = "2023-01-01", "2023-10-31"
SAMPLE_PER_DATE = 1000
RANDOM_SEED = 42
PRINT_TRAINING_RMSE = True   # predicts on every training row after fitting, so adds some time

FEATURES = [
    "spot_to_strike_today",
    "spot_to_strike_future",
    "days_to_expiry_future",
    "iv_today",
    "vix_today",
    "log_return",
]


# =============================================================================
# Data: sample options from WRDS and pair each with a later quote
# =============================================================================

def load_quotes(sample_per_date=SAMPLE_PER_DATE):
    """Randomly sample dividend-free stock options on every trading day."""
    trading_days = return_multi_day(USERNAME, START, END, lookback=0,
                                    secid=SPX_SECID, save=False).index
    quote_dates = trading_days[
        (trading_days >= pd.Timestamp(START))
        & (trading_days <= pd.Timestamp(END))
    ]
    db = wrds.Connection(wrds_username=USERNAME)
    try:
        constituents = db.raw_sql(f"""
            SELECT DISTINCT ON (o.secid, p.start, p.ending)
                   o.secid, p.start AS member_start, p.ending AS member_end
            FROM optionm.secnmd AS o
            JOIN crsp.stocknames AS n ON o.cusip = n.ncusip
            JOIN crsp.dsp500list AS p ON p.permno = n.permno
            WHERE p.start <= '{END}' AND p.ending >= '{START}'
              AND n.namedt <= '{END}' AND n.nameenddt >= '{START}'
              AND o.effect_date <= '{END}'
            ORDER BY o.secid, p.start, p.ending, o.effect_date DESC
        """, date_cols=["member_start", "member_end"])

        sampled = []
        for date in quote_dates:
            active = constituents[
                (constituents["member_start"] <= date)
                & (constituents["member_end"] >= date)
            ].drop_duplicates("secid")
            secids = active["secid"].astype(int).tolist()
            if not secids:
                continue

            year = date.year
            rows = db.raw_sql(f"""
                SELECT p.date, p.secid, p.optionid, p.exdate,
                       p.strike_price, p.best_bid, p.best_offer,
                       p.impl_volatility, sp.close AS spot
                FROM optionm.opprcd{year} AS p
                JOIN optionm.secprd{year} AS sp
                  ON sp.secid = p.secid AND sp.date = p.date
                WHERE p.date = '{date:%Y-%m-%d}'
                  AND p.secid IN ({', '.join(map(str, secids))})
                  AND p.best_bid > 0 AND p.best_offer IS NOT NULL
                  AND p.impl_volatility IS NOT NULL
                  AND p.cp_flag = 'C'
                  AND p.exdate > p.date
                  AND NOT EXISTS (
                      SELECT 1 FROM optionm.distrd AS d
                      WHERE d.secid = p.secid AND d.distr_type = '1'
                        AND d.cancel_flag = '0'
                        AND d.ex_date > p.date AND d.ex_date <= p.exdate
                  )
                ORDER BY random()
                LIMIT {sample_per_date}
            """, date_cols=["date", "exdate"])
            if not rows.empty:
                sampled.append(rows)
            print(f"Sampled {len(rows)} options for {date:%Y-%m-%d}")

        if not sampled:
            raise ValueError("No eligible S&P 500 constituent options were sampled")
        origins = pd.concat(sampled, ignore_index=True)

        # VIX close on each day we price from (in vol points, e.g. 20 = 20%).
        vix = db.raw_sql(f"""
            SELECT date, vix FROM cboe.cboe
            WHERE date BETWEEN '{START}' AND '{END}'
        """, date_cols=["date"])
        origins = origins.merge(vix, on="date", how="left")

        future_parts = []
        dates_by_year = {}
        for date in quote_dates:
            dates_by_year.setdefault(date.year, []).append(date.strftime("%Y-%m-%d"))

        for year, year_dates in dates_by_year.items():
            year_optionids = origins.loc[
                origins["date"].dt.year.eq(year), "optionid"
            ].drop_duplicates().astype("int64").tolist()
            for start in range(0, len(year_optionids), 500):
                id_chunk = year_optionids[start:start + 500]
                future = db.raw_sql(f"""
                    SELECT p.date, p.optionid, p.exdate,
                           p.strike_price, p.best_bid, p.best_offer,
                           p.impl_volatility, sp.close AS spot
                    FROM optionm.opprcd{year} AS p
                    JOIN optionm.secprd{year} AS sp
                      ON sp.secid = p.secid AND sp.date = p.date
                    WHERE p.optionid IN ({', '.join(map(str, id_chunk))})
                      AND p.date IN ({', '.join(f"'{d}'" for d in year_dates)})
                      AND p.best_bid > 0 AND p.best_offer IS NOT NULL
                """, date_cols=["date", "exdate"])
                future_parts.append(future)
        future_quotes = pd.concat(future_parts, ignore_index=True)

        # Risk-free rate on each future date, interpolated to the option's remaining life.
        zero_curve = db.raw_sql(f"""
            SELECT date, days, rate FROM optionm.zerocd
            WHERE date BETWEEN '{START}' AND '{END}'
            ORDER BY date, days
        """, date_cols=["date"])
        future_quotes["r"] = np.nan
        days_left = (future_quotes["exdate"] - future_quotes["date"]).dt.days
        for date, curve in zero_curve.groupby("date"):
            rows = future_quotes["date"] == date
            future_quotes.loc[rows, "r"] = np.interp(
                days_left[rows], curve["days"], curve["rate"]) / 100
        return origins, future_quotes
    finally:
        db.close()


def make_training_data(origins, future_quotes):
    """Pair each sampled option with one random later quote before expiry or END."""
    origins = origins.copy()
    future_quotes = future_quotes.copy()
    # WRDS marks missing values as pd.NA; turn them into NaN so the column stays numeric.
    future_quotes["impl_volatility"] = future_quotes["impl_volatility"].astype("float64")
    origins["strike"] = origins["strike_price"] / 1000
    origins["iv_today"] = origins["impl_volatility"]

    future_quotes["strike"] = future_quotes["strike_price"] / 1000
    future_quotes["mid_future"] = (future_quotes["best_bid"] + future_quotes["best_offer"]) / 2
    future_by_option = {
        optionid: group.sort_values("date")
        for optionid, group in future_quotes.groupby("optionid", sort=False)
    }
    rng = np.random.default_rng(RANDOM_SEED)
    pairs = []

    for row in origins.itertuples(index=False):
        available = future_by_option.get(row.optionid)
        if available is None:
            continue
        available = available[
            (available["date"] > row.date)
            & (available["date"] <= min(row.exdate, pd.Timestamp(END)))
        ]
        if available.empty:
            continue
        future = available.iloc[rng.integers(len(available))]
        pairs.append({
            "strike": row.strike,
            "spot_to_strike_today": row.spot / row.strike,
            "spot_to_strike_future": future["spot"] / row.strike,
            "days_to_expiry_future": (row.exdate - future["date"]).days,
            "days_ahead": (future["date"] - row.date).days,
            "iv_today": row.iv_today,
            "vix_today": row.vix / 100,
            "log_return": np.log(future["spot"] / row.spot),
            "iv_future": future["impl_volatility"],
            "r_future": future["r"],
            "price_over_strike": future["mid_future"] / row.strike,
        })

    if not pairs:
        raise ValueError("No sampled options had a later quote before expiry or END")
    training = pd.DataFrame(pairs).dropna(subset=FEATURES)
    extra_columns = ["strike", "days_ahead", "iv_future", "r_future", "price_over_strike"]
    return training[FEATURES + extra_columns].astype("float32")


# =============================================================================
# Model: neural network predicting the correction to today's implied volatility
# =============================================================================

def bs_price_over_strike(data, iv):
    """Black-Scholes price / strike on the future date for the given implied volatility.

    Black-Scholes scales with the strike, so pricing a strike-1 option with
    spot / strike gives price / strike. No dividends: options whose life
    overlaps an ex-dividend date were removed when sampling.
    """
    years_left = np.maximum(data["days_to_expiry_future"], 1) / 365
    return np.asarray(black_scholes_call(
        data["spot_to_strike_future"], 1.0, iv, data["r_future"], years_left,
    ))


EPOCHS = 4000
BATCH_SIZE = 512
LEARNING_RATE = 1e-3


class OptionNet(nn.Module):
    """Fully connected feedforward network: 3 hidden layers of 80 sigmoid neurons, linear output."""

    def __init__(self, n_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 80),
            nn.Sigmoid(),
            nn.Linear(80, 80),
            nn.Sigmoid(),
            nn.Linear(80, 80),
            nn.Sigmoid(),
            nn.Linear(80, 1),
        )
        # Glorot (Xavier) uniform initial weights, zero initial biases.
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def train_model(training_data):
    """Fit the network to all supplied training rows; no test split is used."""
    torch.manual_seed(0)
    # Some future quotes have no implied volatility, so they cannot give a target.
    training_data = training_data.dropna(subset=["iv_future"])

    X = training_data[FEATURES].to_numpy(np.float32)
    iv_correction = training_data["iv_future"] - training_data["iv_today"]
    y = iv_correction.to_numpy(np.float32)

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
        if (epoch + 1) % 100 == 0:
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
    """Predict option prices from rows containing FEATURES, r_future and matching strikes."""
    X = features[FEATURES].to_numpy(np.float32)
    X = torch.tensor((X - model["x_mean"]) / model["x_std"])
    with torch.no_grad():
        scaled = model["net"](X).numpy()
    predicted_iv = features["iv_today"] + scaled * model["y_std"] + model["y_mean"]
    predicted_iv = np.clip(predicted_iv, 0.01, None)   # the network's output can go below 0
    return bs_price_over_strike(features, predicted_iv) * np.asarray(strike)


def main():
    origins, future_quotes = load_quotes()
    training_data = make_training_data(origins, future_quotes)
    model = train_model(training_data)

    if PRINT_TRAINING_RMSE:
        fitted = training_data.dropna(subset=["iv_future"])
        predicted = predict_price(model, fitted, fitted["strike"])
        actual = fitted["price_over_strike"] * fitted["strike"]
        print(f"Training RMSE: ${np.sqrt(np.mean((predicted - actual) ** 2)):.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model["net"].state_dict(),
        "scaling": {k: model[k] for k in ("x_mean", "x_std", "y_mean", "y_std")},
        "features": FEATURES,
    }, MODEL_PATH)
    print(f"Trained on {training_data['iv_future'].notna().sum():,} sampled rows with a future IV.")
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
