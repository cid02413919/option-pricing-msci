#%%
"""RMSE of the sticky strike and Heston models against the spot return, for S&P 500 options.

Sticky strike: price an option on a future date with Black-Scholes, using today's implied vol.
Heston: calibrate to all of today's options, then price on the future date with the same parameters.
"Today" is always a Wednesday; the future date can be any trading day.

Run from the repo root:
    python source/classical_models/comparing_models/sticky_strike_error_wrt_spot_return.py
"""
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wrds
from joblib import Parallel, delayed

sys.path.append("source")  # run from the repo root

from classical_models.black_scholes.bs_funcs import black_scholes_call, black_scholes_put
from classical_models.comparing_models.compare_funcs import SPX, COLOURS, cached
from classical_models.Heston.heston import calibrate_heston_day, heston_price_chain
from data_importing.data_import import multi_option_multi_day, return_multi_day, wednesdays

username = "kairogers"
start, end = "2021-01-01", "2023-12-31"
OPTIONS_PER_DAY = 2000
BIN_WIDTH = 0.02          # width of each spot return bucket (0.02 = 2%)
SEED = 42
SAVE_FIG = True
N_JOBS = 3                # Wednesdays run at the same time for Heston (one per CPU core)


def show_progress(done, total, start_time, what):
    minutes_left = (time.time() - start_time) / done * (total - done) / 60
    print(f"  {done}/{total} {what}, about {minutes_left:.1f} min left", flush=True)


#%%
# ---- Index level on every trading day, and every option quoted on each Wednesday ----
print("Stage 1/5: loading the Wednesday option chains", flush=True)
spot = cached(f"source/data/cache_spot_{SPX}_{start}_{end}.pkl",
              lambda: return_multi_day(username, start, end, lookback=0, secid=SPX, save=False))["close"].astype(float)
trading_days = spot.index

chains = cached(f"source/data/cache_weekly_chains_{SPX}_{start}_{end}.pkl",
                lambda: multi_option_multi_day(username, wednesdays(trading_days, start, end),
                                               secid=SPX, save=False, calc_q=True))

#%%
# ---- On each Wednesday, pick OPTIONS_PER_DAY options and a random later trading day before expiry for each ----
print("Stage 2/5: picking the options", flush=True)
rng = np.random.default_rng(SEED)

# positions in trading_days of the first and last possible future date (last is not included)
chains["first"] = trading_days.searchsorted(chains["date"], side="right")
chains["last"] = trading_days.searchsorted(chains["exdate"], side="left")
chains = chains[chains["first"] < chains["last"]]

df = chains.groupby("date").sample(OPTIONS_PER_DAY, random_state=rng)
df = df[["date", "optionid", "exdate", "cp_flag", "strike", "impl_volatility", "first", "last"]]
df = df.rename(columns={"date": "today", "impl_volatility": "iv_today"})
df["date"] = trading_days[rng.integers(df["first"], df["last"])]

#%%
# ---- Download the market price of the picked options on their future dates ----
def download_future_quotes():
    db = wrds.Connection(wrds_username=username)
    quotes = []
    days = df.groupby("date")["optionid"].unique()
    start_time = time.time()
    for i, (date, ids) in enumerate(days.items(), 1):
        quotes.append(db.raw_sql(f"""
            SELECT date, optionid, (best_bid + best_offer) / 2 AS mid
            FROM optionm.opprcd{date.year}
            WHERE secid = {SPX} AND date = '{date:%Y-%m-%d}'
              AND optionid IN ({", ".join(str(int(n)) for n in ids)})
              AND best_bid > 0 AND impl_volatility IS NOT NULL
        """, date_cols=["date"]))
        if i % 10 == 0 or i == len(days):
            show_progress(i, len(days), start_time, "days downloaded")

    dates = f"BETWEEN '{start}' AND '{end}'"
    rates = db.raw_sql(f"SELECT date, days, rate FROM optionm.zerocd WHERE date {dates} ORDER BY date, days",
                       date_cols=["date"])
    dividends = db.raw_sql(f"SELECT date, rate / 100 AS q FROM optionm.idxdvd WHERE secid = {SPX} AND date {dates}",
                           date_cols=["date"])
    db.close()
    return pd.concat(quotes), rates, dividends

print("Stage 3/5: getting the future prices (only downloaded the first time)", flush=True)
quotes, rates, dividends = cached(
    f"source/data/cache_sticky_strike_quotes_{SPX}_{start}_{end}_{OPTIONS_PER_DAY}_{SEED}.pkl", download_future_quotes)

# options with no quote on their future date are dropped
df = df.merge(quotes, on=["date", "optionid"]).merge(dividends, on="date")
df["S_today"] = df["today"].map(spot)
df["S"] = df["date"].map(spot)
days_left = (df["exdate"] - df["date"]).dt.days
df["T"] = days_left / 365
for date, curve in rates.groupby("date"):
    rows = df["date"] == date
    df.loc[rows, "r"] = np.interp(days_left[rows], curve["days"], curve["rate"]) / 100

#%%
# ---- Sticky strike price: everything is from the future date except the implied vol ----
inputs = [df[c].astype(float) for c in ["S", "strike", "iv_today", "r", "T", "q"]]
df["price_sticky"] = np.where(df["cp_flag"] == "C", black_scholes_call(*inputs), black_scholes_put(*inputs))

#%%
# ---- Heston price: everything is from the future date except the 5 parameters ----
def calibrate(chain):
    return calibrate_heston_day(chain)[0]

def price_heston(options, params):
    return heston_price_chain(options, {date: params for date in options["date"].unique()})

def run_parallel(function, jobs, what):
    """Run function on every job, N_JOBS at a time, and return the results in order."""
    start_time = time.time()
    results = []
    for result in Parallel(n_jobs=N_JOBS, return_as="generator")(delayed(function)(*job) for job in jobs):
        results.append(result)
        if len(results) % 10 == 0 or len(results) == len(jobs):
            show_progress(len(results), len(jobs), start_time, what)
    return results

print("Stage 4/5: Heston (slow, but only calculated the first time)", flush=True)
params = cached(f"source/data/cache_heston_params_wednesdays_{SPX}_{start}_{end}.pkl",
                lambda: run_parallel(calibrate, [(chain,) for _, chain in chains.groupby("date")],
                                     "Wednesdays calibrated"))

df = df.sort_values("today", kind="stable").reset_index(drop=True)
options_by_day = [options for _, options in df.groupby("today")]
prices = cached(f"source/data/cache_sticky_strike_heston_prices_{SPX}_{start}_{end}_{OPTIONS_PER_DAY}_{SEED}.pkl",
                lambda: run_parallel(price_heston, list(zip(options_by_day, params)), "Wednesdays priced"))
df["price_heston"] = np.concatenate(prices)

#%%
# ---- RMSE of each model in each spot return bucket ----
print("Stage 5/5: errors and plotting", flush=True)
df["spot_return"] = (df["S"] - df["S_today"]) / df["S_today"]
df["bucket"] = (df["spot_return"] / BIN_WIDTH).round() * BIN_WIDTH     # centre of the bucket

models = {"sticky": ("Sticky strike", COLOURS["lagged_iv"]), "heston": ("Heston", COLOURS["heston"])}
results = pd.DataFrame({"options": df.groupby("bucket").size()})
for model in models:
    df[f"sq_error_{model}"] = (df[f"price_{model}"] - df["mid"]).astype(float) ** 2
    results[model] = np.sqrt(df.groupby("bucket")[f"sq_error_{model}"].mean())

print("RMSE ($)\n", results.round(2).to_string())
print(f"\nOverall RMSE over {len(df):,} options:")
for model, (label, _) in models.items():
    print(f"  {label}: ${np.sqrt(df[f'sq_error_{model}'].mean()):.2f}")

#%%
# ---- Plot ----
fig, ax = plt.subplots(figsize=(8, 5))
for model, (label, colour) in models.items():
    ax.plot(results.index * 100, results[model], "o-", lw=2, color=colour, label=label)
ax.axvline(0, color="black", lw=0.8, ls="--")
ax.set_xlabel("Spot return (%)")
ax.set_ylabel("RMSE ($)")
ax.set_title(f"Error against spot return, S&P 500 options, {start} to {end}", loc="left", fontweight="bold")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
if SAVE_FIG:
    fig.savefig("figures/sticky_strike_heston_error_wrt_spot_return_spx.png", dpi=300, bbox_inches="tight")
plt.show()
