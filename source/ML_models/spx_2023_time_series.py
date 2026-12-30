"""SPX 2023 Time-Series Comparison Across Classical, ML, and PINN Models.

100% offline using the existing SPX 2023 Round 2 caches and saved Pure-Physics PINN
checkpoint (zero new WRDS downloads, zero look-ahead).

Produces two thesis-ready figures + one CSV table:
  1) figures/spx_2023_weekly_rmse_timeseries.png
       - Top panel: Weekly RMSE ($) across all 44 Wednesdays (Mar–Dec 2023) for
         BS-VIX, Heston FFT, RF+, GBM+, PINN-Pure, PINN-Hyb+, and BS-Lag (dotted),
         with VIX (%) shaded behind so volatility spikes are visible immediately.
       - Bottom panel: Weekly RMSE ($) inside the Long-Dated LEAPS regime
         (180–730d, K/S in [0.80, 1.05]), showing PINN-Hyb+ consistently beating
         Heston FFT and trees across the year.
  2) figures/spx_2023_option_lifetime_timeseries.png
       - Two contrasting real SPX options tracked across every Wednesday of their
         2023 out-of-sample life (top: Option Price $; bottom: Error = Pred - Market $):
           (a) Calm near-ATM Dec-2023 Call (Heston's home turf)
           (b) Long-dated LEAPS Dec-2024 Downside Put (PINN-Hyb+ / GBM+ zone)
  3) source/data/spx_2023_weekly_rmse_timeseries.csv
       - Per-Wednesday RMSEs, spot, VIX, and quote counts across all 44 dates.

Predictions are cached to source/data/cache_spx_2023_timeseries_preds.pkl (gitignored)
so regenerating or tweaking plots afterwards takes ~2 seconds.

Run from the repo root:
    python source/ML_models/spx_2023_time_series.py --smoke-test   # ~40 s check
    python source/ML_models/spx_2023_time_series.py                # full matched-info run
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

if "source" not in sys.path:
    sys.path.append("source")  # run from repo root

from error_overall_all import QUOTE_FREE_FEATURES, build_fair_gbm, build_fair_rf, compute_vega_weights
from ML_models.neural_networks.neural_nets import decode_predictions, target_values
from ML_models.pinn import (
    HESTON_BOX_MIN, HESTON_BOX_MAX, PINNNet,
    _set_seed, load_round2_spx_data, predict_heston_pinn,
)
from ML_models.ablation_heston_features import (
    HESTON_KNOB_COLS,
    train_hybrid_pinn_mkt_month, predict_hybrid_pinn_mkt,
)

PRED_CACHE = os.path.join("source", "data", "cache_spx_2023_timeseries_preds.pkl")
PURE_PINN_CKPT = os.path.join("source", "ML_models", "saved", "pinn_heston_pure.pt")
WEEKLY_CSV = os.path.join("source", "data", "spx_2023_weekly_rmse_timeseries.csv")
FIG_WEEKLY = os.path.join("figures", "spx_2023_weekly_rmse_timeseries.png")
FIG_OPTIONS = os.path.join("figures", "spx_2023_option_lifetime_timeseries.png")

SERIES_STYLE = {
    "vix_dec":         {"label": "BS VIX",                   "color": "#7f7f7f", "ls": "--", "lw": 1.4, "alpha": 0.80},
    "heston":          {"label": "Heston FFT (Tue calib)",   "color": "#2ca02c", "ls": "-",  "lw": 2.1, "alpha": 0.95},
    "rf_heston":       {"label": "RF+ (+5 Heston knobs)",    "color": "#9467bd", "ls": "-",  "lw": 1.6, "alpha": 0.85},
    "gbm_heston":      {"label": "GBM+ (+5 Heston knobs)",   "color": "#1f77b4", "ls": "-",  "lw": 2.1, "alpha": 0.95},
    "pinn_pure":       {"label": "PINN-Pure (zero quotes)",  "color": "#17becf", "ls": "-.", "lw": 1.5, "alpha": 0.85},
    "pinn_hybrid_mkt": {"label": "PINN-Hyb+ (matched info)", "color": "#d4a017", "ls": "-",  "lw": 2.3, "alpha": 0.98},
    "lagged_iv":       {"label": "BS-Lag (needs Tue quote)", "color": "#d62728", "ls": ":",  "lw": 1.8, "alpha": 0.90},
}


def _rmse(pred, mid):
    err = np.asarray(pred, dtype=float) - np.asarray(mid, dtype=float)
    return float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan


def _load_or_build_predictions(args):
    """Return df_eval with out-of-sample predictions for every model across all 44 Wednesdays."""
    if (not args.smoke_test) and (not args.recompute) and os.path.exists(PRED_CACHE):
        print(f"Loading cached 2023 time-series predictions: {PRED_CACHE}")
        return pd.read_pickle(PRED_CACHE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_eval, feat_df, _, _, _, months, _ = load_round2_spx_data()
    matched_cols = QUOTE_FREE_FEATURES + HESTON_KNOB_COLS

    # 1) Pure-Physics PINN: load saved v2 checkpoint directly (zero retraining!)
    if not os.path.exists(PURE_PINN_CKPT):
        raise FileNotFoundError(
            f"Missing saved Pure-Physics PINN checkpoint: {PURE_PINN_CKPT}. "
            "Run python source/ML_models/pinn.py first."
        )
    pure_model = PINNNet(HESTON_BOX_MIN, HESTON_BOX_MAX).to(device)
    pure_model.load_state_dict(torch.load(PURE_PINN_CKPT, map_location=device, weights_only=True))
    pure_model.eval()
    df_eval["price_pinn_pure"] = predict_heston_pinn(pure_model, df_eval)
    print(f"Loaded Pure-Physics PINN ({PURE_PINN_CKPT}) -> RMSE=${_rmse(df_eval['price_pinn_pure'], df_eval['mid']):.3f}")

    # 2) Expanding monthly walk-forward (10 months: Mar–Dec 2023) for RF+, GBM+, PINN-Hyb+
    pinn_epochs = 2 if args.smoke_test else 35
    for col in ("price_rf_heston", "price_gbm_heston", "price_pinn_hybrid_mkt"):
        feat_df[col] = np.nan

    print("\n--- Running 10-Month Expanding Walk-Forward (RF+, GBM+, PINN-Hyb+) ---")
    for month in months:
        t_m = time.perf_counter()
        train = feat_df[feat_df["month"] < month]
        test = feat_df[feat_df["month"] == month]
        y_train = target_values(train, "iv_direct")
        w_train = compute_vega_weights(train)

        # RF+
        rf = (RandomForestRegressor(n_estimators=10, max_depth=10, min_samples_leaf=20,
                                    max_features=0.7, n_jobs=-1, random_state=0)
              if args.smoke_test else build_fair_rf(random_state=0))
        rf.fit(train[matched_cols], y_train, sample_weight=w_train)
        rf_preds = decode_predictions(test, rf.predict(test[matched_cols]), "iv_direct")
        feat_df.loc[test.index, "price_rf_heston"] = rf_preds

        # GBM+
        gbm = (HistGradientBoostingRegressor(max_iter=20, max_leaf_nodes=31, random_state=0)
               if args.smoke_test else build_fair_gbm(random_state=0))
        gbm.fit(train[matched_cols], y_train, sample_weight=w_train)
        gbm_preds = decode_predictions(test, gbm.predict(test[matched_cols]), "iv_direct")
        feat_df.loc[test.index, "price_gbm_heston"] = gbm_preds

        # PINN-Hyb+
        p_model, ep_run = train_hybrid_pinn_mkt_month(
            train, max_epochs=pinn_epochs, seed=0, device=device,
        )
        pinn_preds = predict_hybrid_pinn_mkt(p_model, test)
        feat_df.loc[test.index, "price_pinn_hybrid_mkt"] = pinn_preds

        dt_m = time.perf_counter() - t_m
        print(f"  {month} | RF+=${_rmse(rf_preds, test['mid']):6.2f} | "
              f"GBM+=${_rmse(gbm_preds, test['mid']):6.2f} | "
              f"PINN-Hyb+=${_rmse(pinn_preds, test['mid']):6.2f} (ep={ep_run:2d}) | {dt_m:5.1f}s")

    # Align predictions onto df_eval (exact 702,009 Mar–Dec quotes)
    test_rows = feat_df[feat_df["month"].isin(months)].set_index("_orig_idx")
    for col in ("price_rf_heston", "price_gbm_heston", "price_pinn_hybrid_mkt"):
        df_eval[col] = test_rows.loc[df_eval.index, col].to_numpy()

    # Keep only the columns needed for time-series plotting & CSV export
    keep_cols = [
        "date", "optionid", "exdate", "cp_flag", "strike", "S", "T", "r", "q",
        "mid", "vix_dec",
        "price_vix_dec", "price_lagged_iv", "price_heston",
        "price_rf_heston", "price_gbm_heston", "price_pinn_pure", "price_pinn_hybrid_mkt",
    ]
    out_df = df_eval[keep_cols].copy()

    if not args.smoke_test:
        os.makedirs(os.path.dirname(PRED_CACHE), exist_ok=True)
        out_df.to_pickle(PRED_CACHE)
        print(f"Saved prediction cache: {PRED_CACHE}")

    return out_df


def compute_weekly_table(df):
    """Aggregate per-Wednesday overall RMSE and long-dated LEAPS RMSE across all 44 dates."""
    keys = ["vix_dec", "heston", "rf_heston", "gbm_heston", "pinn_pure", "pinn_hybrid_mkt", "lagged_iv"]
    df = df.copy()
    df["moneyness"] = df["strike"] / df["S"]
    df["days"] = df["T"] * 365.0
    leaps_mask = df["days"].between(180.0, 730.0) & df["moneyness"].between(0.80, 1.05)

    rows = []
    for d, g in df.groupby("date", sort=True):
        g_leaps = g.loc[leaps_mask.loc[g.index]]
        row = {
            "date": pd.Timestamp(d),
            "spot": float(g["S"].iloc[0]),
            "vix_pct": float(g["vix_dec"].iloc[0] * 100.0),
            "n_quotes": int(len(g)),
            "n_leaps": int(len(g_leaps)),
        }
        for k in keys:
            row[f"rmse_{k}"] = _rmse(g[f"price_{k}"], g["mid"])
            row[f"leaps_rmse_{k}"] = _rmse(g_leaps[f"price_{k}"], g_leaps["mid"])
        rows.append(row)

    weekly = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return weekly


def plot_weekly_rmse_timeseries(weekly, save_path):
    """Plot 2-panel weekly RMSE time series across all 44 Wednesdays of 2023 + VIX shaded."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.5, 8.6), sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.14},
    )
    dates = weekly["date"]
    vix = weekly["vix_pct"]

    # --- Panel A: Overall Weekly RMSE across all 702,009 quotes ---
    ax1_vix = ax1.twinx()
    ax1_vix.fill_between(dates, 0, vix, color="#cccccc", alpha=0.35, label="VIX (%) [right axis]")
    ax1_vix.set_ylabel("VIX (%)", color="#666666", fontsize=10)
    ax1_vix.tick_params(axis="y", labelcolor="#666666")
    ax1_vix.set_ylim(0, max(32.0, float(vix.max()) * 1.25))
    ax1_vix.spines["top"].set_visible(False)

    panel_a_keys = ["vix_dec", "pinn_pure", "heston", "pinn_hybrid_mkt", "rf_heston", "gbm_heston", "lagged_iv"]
    for k in panel_a_keys:
        st = SERIES_STYLE[k]
        ax1.plot(dates, weekly[f"rmse_{k}"], label=st["label"],
                 color=st["color"], linestyle=st["ls"], linewidth=st["lw"], alpha=st["alpha"], zorder=4)

    ax1.set_ylabel("Weekly RMSE ($)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "SPX 2023 Weekly Pricing Error Over Time (44 Wednesdays, 1-Day Lag Tue → Wed, VIX Shaded)",
        loc="left", fontweight="bold", fontsize=12,
    )
    ax1.text(0.01, 0.93, "(a) All SPX calls & puts (n = 702,009 quotes)",
             transform=ax1.transAxes, fontsize=9.8, fontweight="bold", va="top",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dddddd", alpha=0.9))
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.set_zorder(ax1_vix.get_zorder() + 1)
    ax1.patch.set_visible(False)

    # Combined clean legend at the top
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_vix.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=8.5, frameon=True, framealpha=0.92)

    # --- Panel B: Long-Dated LEAPS Zone (180–730d, K/S in [0.80, 1.05]) ---
    ax2_vix = ax2.twinx()
    ax2_vix.fill_between(dates, 0, vix, color="#cccccc", alpha=0.28)
    ax2_vix.set_ylabel("VIX (%)", color="#666666", fontsize=10)
    ax2_vix.tick_params(axis="y", labelcolor="#666666")
    ax2_vix.set_ylim(0, max(32.0, float(vix.max()) * 1.25))
    ax2_vix.spines["top"].set_visible(False)

    panel_b_keys = ["heston", "rf_heston", "gbm_heston", "pinn_hybrid_mkt", "lagged_iv"]
    for k in panel_b_keys:
        st = SERIES_STYLE[k]
        ax2.plot(dates, weekly[f"leaps_rmse_{k}"], label=st["label"],
                 color=st["color"], linestyle=st["ls"], linewidth=st["lw"], alpha=st["alpha"], zorder=4)

    ax2.set_ylabel("LEAPS Weekly RMSE ($)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Pricing Date (2023 Wednesdays)", fontsize=10.5)
    ax2.text(0.01, 0.93, "(b) Long-dated LEAPS specialist zone (180–730d, K/S ∈ [0.80, 1.05]) — PINN-Hyb+ wins consistently",
             transform=ax2.transAxes, fontsize=9.8, fontweight="bold", va="top",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dddddd", alpha=0.9))
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.set_zorder(ax2_vix.get_zorder() + 1)
    ax2.patch.set_visible(False)
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Weekly RMSE Time Series: {save_path}")


def _pick_contrasting_options(df):
    """Deterministically select two rich-history SPX 2023 contracts:
      1) Calm near-ATM Dec-2023 Call (Heston's calm-middle home turf)
      2) Long-dated Dec-2024 LEAPS Downside Put (PINN-Hyb+ / GBM+ LEAPS zone)
    """
    meta = df.sort_values("date").groupby("optionid").agg(
        n_weeks=("date", "count"),
        cp_flag=("cp_flag", "first"),
        strike=("strike", "first"),
        exdate=("exdate", "first"),
        S_first=("S", "first"),
        T_first=("T", "first"),
    ).reset_index()
    meta["m_first"] = meta["strike"] / meta["S_first"]

    # Option A: Calm near-ATM Call expiring in Dec 2023
    cand_a = meta[
        (meta["cp_flag"] == "C")
        & (meta["n_weeks"] >= 30)
        & (meta["exdate"] >= pd.Timestamp("2023-12-01"))
        & (meta["exdate"] <= pd.Timestamp("2023-12-31"))
        & (meta["m_first"].between(0.98, 1.08))
    ].copy()
    if cand_a.empty:
        cand_a = meta[(meta["cp_flag"] == "C") & (meta["n_weeks"] >= 25)].copy()
    cand_a["score"] = (cand_a["m_first"] - 1.02).abs() - 0.002 * cand_a["n_weeks"]
    opt_a = int(cand_a.sort_values("score").iloc[0]["optionid"])

    # Option B: Long-dated LEAPS Downside Put expiring in late 2024 (180–730d throughout 2023)
    cand_b = meta[
        (meta["cp_flag"] == "P")
        & (meta["n_weeks"] >= 30)
        & (meta["exdate"] >= pd.Timestamp("2024-09-01"))
        & (meta["exdate"] <= pd.Timestamp("2025-01-31"))
        & (meta["m_first"].between(0.84, 0.94))
    ].copy()
    if cand_b.empty:
        cand_b = meta[(meta["cp_flag"] == "P") & (meta["n_weeks"] >= 25) & (meta["T_first"] >= 0.8)].copy()
    cand_b["score"] = (cand_b["m_first"] - 0.89).abs() - 0.002 * cand_b["n_weeks"]
    opt_b = int(cand_b.sort_values("score").iloc[0]["optionid"])

    return opt_a, opt_b


def plot_option_lifetimes(df, save_path):
    """Plot 2 contrasting SPX options over their 2023 weekly lifetimes (Price + Daily Error)."""
    opt_a_id, opt_b_id = _pick_contrasting_options(df)
    plot_keys = ["vix_dec", "heston", "gbm_heston", "pinn_hybrid_mkt", "lagged_iv"]

    fig, axes = plt.subplots(
        2, 2, figsize=(15.0, 8.2), sharex="col",
        gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.12, "wspace": 0.18},
    )

    specs = [
        (0, opt_a_id, "Regime 1: Calm Near-ATM Call (Heston Home Turf)"),
        (1, opt_b_id, "Regime 2: Long-Dated LEAPS Downside Put (PINN-Hyb+ / GBM+ Zone)"),
    ]

    for col_idx, oid, tag in specs:
        sub = df[df["optionid"] == oid].sort_values("date").copy()
        cp = "Call" if sub["cp_flag"].iloc[0] == "C" else "Put"
        K = float(sub["strike"].iloc[0])
        exd = pd.Timestamp(sub["exdate"].iloc[0]).strftime("%Y-%m-%d")
        dates = sub["date"]
        mid = sub["mid"].to_numpy(float)

        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        # Market mid price
        ax_top.plot(dates, mid, "ko", markersize=3.8, label="Market mid", zorder=6)

        rmse_bits = []
        for k in plot_keys:
            st = SERIES_STYLE[k]
            pred = sub[f"price_{k}"].to_numpy(float)
            err = pred - mid
            r_val = _rmse(pred, mid)
            short = st["label"].split(" (")[0]
            rmse_bits.append(f"{short}: ${r_val:.2f}")

            ax_top.plot(dates, pred, label=f"{st['label']} (${r_val:.2f})",
                        color=st["color"], linestyle=st["ls"], linewidth=st["lw"], alpha=st["alpha"], zorder=4)
            ax_bot.plot(dates, err,
                        color=st["color"], linestyle=st["ls"], linewidth=st["lw"], alpha=st["alpha"], zorder=4)

        ax_top.set_title(f"{tag}\nSPX {cp}, K = ${K:,.0f}, expiry {exd} (optionid {oid}, {len(sub)} wks)",
                         loc="left", fontweight="bold", fontsize=10.5)
        ax_top.set_ylabel("Option Price ($)" if col_idx == 0 else "")
        ax_top.grid(True, linestyle="--", alpha=0.3)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.92)

        ax_bot.axhline(0.0, color="black", linestyle="-", linewidth=0.9, alpha=0.6)
        ax_bot.set_ylabel("Error: Pred − Market ($)" if col_idx == 0 else "")
        ax_bot.set_xlabel("2023 Wednesday Date")
        ax_bot.grid(True, linestyle="--", alpha=0.3)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        ax_bot.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

        print(f"Selected {tag}: optionid={oid} ({cp}, K=${K:,.0f}, exp={exd}, {len(sub)} wks) | " + " | ".join(rmse_bits))

    fig.suptitle("Single-Option Price Paths & Errors Across 2023: Why Different Regimes Need Different Models",
                 fontweight="bold", fontsize=12.5, y=0.99)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Option Lifetime Time Series: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="SPX 2023 Time-Series Comparison (Classical + ML + PINN)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Fast ~40 s verification run (tiny trees / 2 epochs — NOT thesis results)")
    parser.add_argument("--recompute", action="store_true",
                        help="Ignore cached predictions and retrain RF+, GBM+, PINN-Hyb+")
    args = parser.parse_args()

    _set_seed(0)
    print("=" * 88)
    if args.smoke_test:
        print("*** SMOKE TEST MODE (tiny trees / 2 epochs) — NOT thesis results! ***")
    print("SPX 2023 TIME-SERIES COMPARISON (44 Wednesdays, 1-Day Lag, Zero New WRDS Downloads)")
    print("=" * 88)

    df = _load_or_build_predictions(args)

    # Print quick overall verification scoreboard
    print("\n--- Overall 2023 Check (702,009 quotes) ---")
    for k in ("vix_dec", "heston", "rf_heston", "gbm_heston", "pinn_pure", "pinn_hybrid_mkt", "lagged_iv"):
        print(f"  {SERIES_STYLE[k]['label']:30s} | RMSE = ${_rmse(df[f'price_{k}'], df['mid']):6.3f}")

    weekly = compute_weekly_table(df)
    if not args.smoke_test:
        os.makedirs(os.path.dirname(WEEKLY_CSV), exist_ok=True)
        weekly.to_csv(WEEKLY_CSV, index=False)
        print(f"\nSaved Weekly CSV: {WEEKLY_CSV}")

        plot_weekly_rmse_timeseries(weekly, FIG_WEEKLY)
        plot_option_lifetimes(df, FIG_OPTIONS)
    else:
        tmp_w = os.path.join("figures", "spx_2023_weekly_rmse_timeseries_smoke.png")
        tmp_o = os.path.join("figures", "spx_2023_option_lifetime_timeseries_smoke.png")
        plot_weekly_rmse_timeseries(weekly, tmp_w)
        plot_option_lifetimes(df, tmp_o)
        print("\nSmoke test passed! Remove --smoke-test to generate the real thesis figures & CSV.")


if __name__ == "__main__":
    main()
