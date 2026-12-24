import sys

import matplotlib.pyplot as plt

sys.path.append("source")  # run from the repo root

from classical_models.comparing_models.compare_funcs import (
    ask_secid,
    exercise_style,
    load_weekly_prices,
    overall_errors,
    ticker,
)

username = "kairogers"
start, end = "2023-01-01", "2023-12-15"
lags = range(1, 15)  # calendar days

secid = ask_secid()
name = ticker(secid)
exercise = exercise_style(secid)
print(f"\n{name}, {start} to {end}, {exercise} options")

rmse_values = []
for lag_days in lags:
    df = load_weekly_prices(
        username, secid, start, end, ["lagged_iv"], exercise=exercise, lag_days=lag_days
    )
    rmse = overall_errors(df, ["lagged_iv"])["rmse"]["lagged_iv"]
    rmse_values.append(rmse)
    print(f"{lag_days:2d} calendar days: RMSE = ${rmse:.3f} ({len(df)} quotes)")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(lags), rmse_values, "o-", lw=2, color="teal")
ax.set_xlabel("Lag (calendar days)")
ax.set_ylabel("RMSE ($)")
ax.set_title(f"Lagged-IV pricing error, {name}, {start} to {end}", loc="left", fontweight="bold")

for side in ("top", "right"):
    ax.spines[side].set_visible(False)

fig.tight_layout()
fig.savefig(f"figures/lagged_iv_rmse_wrt_lag_{secid}_{start}_{end}.png", dpi=300, bbox_inches="tight")
plt.show()