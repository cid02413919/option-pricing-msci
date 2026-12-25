#%%
"""Unified, apples-to-apples error, speed & regime-heatmap benchmark across ALL
classical and ML option pricing models.

Fairness design:
  1. IDENTICAL INFORMATION CUTOFF (1-trading-day lag, Tuesday close -> Wednesday):
     Classical models (hist_vol_zm, vix_dec, lagged_iv, heston) AND ML models
     (RF, GBM, MLP, LSTM, GAN) all receive strictly previous-trading-day market
     information from the cached Tuesday option chains & returns.
  2. TWO ML FEATURE REGIMES (USE_LAGGED_IV = True/False or --quote-free):
     - USE_LAGGED_IV = True  : all 11 features (including 1-day-lagged option
                               iv_lag, delta_lag, is_new), predicting IV adjustment.
     - USE_LAGGED_IV = False : quote-free 8 features (contract terms + Tuesday's
                               market-wide ATM IV & 1-day spot return; NO option
                               iv_lag, delta_lag, or is_new), predicting IV directly.
  3. EVEN-GROUND ML CONVERGENCE & LOSS ALIGNMENT:
     - All 5 ML models train with the same clipped vega^2 sample weights (per
       Christoffersen & Jacobs: vega^2 * (d_sigma)^2 ~ (d_price)^2), toggleable
       via VEGA_WEIGHTED / --unweighted.
     - GBM and all 3 NNs (matched 128-128-64 SiLU backbone) use early stopping
       on a 15% validation split so every model family converges cleanly.
  4. REGIME BREAKDOWN & HEATMAPS:
     - Exports overall CSV + LaTeX table, moneyness x maturity bucket CSV, and
       publication-ready winner & RMSE-grid heatmaps in figures/.

NOTE: Do NOT mix Kai's calls-only random-horizon SPX NN RMSE ($5.26 vs $6.35
sticky-strike from source/ML_models/test_ml_models_spx.py) into this weekly
Wednesday calls+puts table -- they use different contracts, horizons, and
evaluation protocols.

Run from the repo root:
    python source/error_overall_all.py --secid 108105 --username alexmatijasevic
    python source/error_overall_all.py --secid 108105 --username alexmatijasevic --quote-free
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
from scipy.stats import norm
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

if "source" not in sys.path:
    sys.path.append("source")  # run from the repo root

from classical_models.black_scholes.bs_funcs import (
    black_scholes_call, black_scholes_put, garch_vol_series, historical_volatility_series)
from classical_models.Heston.heston import calibrate_heston_day, heston_price_chain
from classical_models.comparing_models.compare_funcs import (
    BLACK_SCHOLES_METHODS, LABELS, SPX, cached, chosen, ask_secid, exercise_style, ticker,
    overall_errors, load_ex_dividend_dates, drop_options_over_dividends,
    _load_returns, _load_weekly_chains, _add_black_scholes_vols,
    _add_black_scholes_prices, _previous_trading_day, _load_previous_day_chains)
from data_importing.data_import import get_vix
from ML_models.gbm import FEATURES
from ML_models.neural_networks.neural_nets import (
    ML_LABELS, decode_predictions, predict_nn_model, target_values, train_nn_model)

# =============================================================================
# Settings
# =============================================================================
username = "AlexMatijasevic"
start, end = "2023-01-01", "2023-12-31"
DEFAULT_SECID = None          # set to SPX (108105) or pass --secid 108105 on CLI

SHOW_ALL_ERRORS = True        # True computes RMSE, MdAE, and MAPE
USE_LAGGED_IV = True          # True = full 1-day-lagged features; False = quote-free ML
VEGA_WEIGHTED = True          # True = vega^2-weighted IV loss (aligns IV MSE with $ RMSE)
ML_TARGET = "iv"              # "iv", "residual", or "price_over_S"
NN_MAX_EPOCHS = 45            # max epochs per walk-forward month (with early stopping)
NN_BATCH_SIZE = 1024
NN_LR = 3e-3
NN_PATIENCE = 7
PLOT_HISTOGRAMS = False       # set True (or pass --plots) to show residual histograms
SAVE_HEATMAPS = True          # auto-save moneyness x maturity heatmaps to figures/

# Quote-free ML feature set: contract terms + previous trading day's market vol/return only
# (excludes option-specific iv_lag, delta_lag which depends on iv_lag, and is_new).
QUOTE_FREE_FEATURES = [
    "moneyness",    # Strike / Spot (K / S)
    "log_mF",       # ln(K / F), moneyness relative to forward price
    "T",            # Time to expiry in years
    "r",            # Risk-free rate
    "q",            # Dividend yield
    "is_call",      # 1 for Call, 0 for Put
    "atm_iv_lag",   # Previous trading day's market-wide 1-month ATM IV
    "spot_ret",     # 1-trading-day log return of the underlying index (Tue -> Wed)
]

# Bucket boundaries matching Chapter 4 (error_wrt_moneyness.py & error_wrt_maturity.py)
MONEYNESS_BINS = [0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5]
MATURITY_BINS = [0, 7, 15, 30, 60, 90, 180, 365, 730]

SHORT_NAMES = {
    "implied":     "BS-IV",
    "hist_vol_zm": "BS-HV",
    "hist_vol_dm": "BS-HVd",
    "garch_vol":   "GARCH",
    "vix_dec":     "BS-VIX",
    "lagged_iv":   "BS-Lag",
    "heston":      "Heston",
    "rf":          "RF",
    "gbm":         "GBM",
    "nn":          "MLP",
    "lstm":        "LSTM",
    "gan":         "GAN",
}

HEATMAP_COLOURS = {
    "hist_vol_zm": "#ff7f0e",
    "vix_dec":     "#2ca02c",
    "lagged_iv":   "#17becf",
    "heston":      "#8c564b",
    "rf":          "#bcbd22",
    "gbm":         "#1f77b4",
    "nn":          "#9467bd",
    "lstm":        "#d62728",
    "gan":         "#e377c2",
}

# ---- Switch any model on (True) or off (False) ----
METHODS = {
    "implied":     False,   # Black-Scholes, same-day implied vol (not a forecast)
    "hist_vol_zm": True,    # Black-Scholes, zero-mean 60-day historical vol
    "hist_vol_dm": False,   # Black-Scholes, demeaned 60-day historical vol
    "garch_vol":   False,   # Black-Scholes, GJR-GARCH vol forecast
    "vix_dec":     True,    # Black-Scholes, lagged VIX
    "lagged_iv":   True,    # Black-Scholes, previous trading day's implied vol
    "heston":      True,    # Heston, calibrated on previous trading day
    "rf":          True,    # Random Forest (walk-forward)
    "gbm":         True,    # Gradient Boosted Trees (walk-forward)
    "nn":          True,    # Standard MLP Neural Network (walk-forward)
    "lstm":        True,    # LSTM Neural Network (walk-forward)
    "gan":         True,    # GAN Generator-Assessor NN (walk-forward)
}


# =============================================================================
# Helpers: 1-day-lagged ML features, vega weights, pricing, exports, heatmaps
# =============================================================================

def _sync_if_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _bs_price_vectorized(df, vol_col):
    is_call = (df["cp_flag"] == "C").to_numpy()
    S = df["S"].to_numpy(float)
    K = df["strike"].to_numpy(float)
    sig = df[vol_col].to_numpy(float)
    r = df["r"].to_numpy(float)
    T = df["T"].to_numpy(float)
    q = df["q"].to_numpy(float)
    call = black_scholes_call(S, K, sig, r, T, q)
    put = black_scholes_put(S, K, sig, r, T, q)
    return np.where(is_call, call, put)


def compute_vega_weights(df, clip_low=0.05, clip_high=20.0):
    """Clipped normalized BS vega^2 weights for training rows only.

    Because d(Price) ~ Vega * d(sigma), minimizing sum(Vega^2 * (sigma_hat - sigma)^2)
    aligns IV-space training directly with dollar-price RMSE (Christoffersen & Jacobs).
    Floor `clip_low` preserves signal on low-vega OTM contracts (preventing MAPE blow-ups);
    cap `clip_high` prevents a few ultra-long-dated ATM contracts from dominating gradients.
    """
    S = df["S"].to_numpy(float)
    K = df["strike"].to_numpy(float)
    sig = np.clip(df["target_iv"].to_numpy(float), 0.01, 3.0)
    r = df["r"].to_numpy(float)
    T = df["T"].to_numpy(float)
    q = df["q"].to_numpy(float)

    sqrt_T = np.sqrt(np.maximum(T, 1e-8))
    d1 = (np.log(S / K) + (r - q + 0.5 * sig ** 2) * T) / (sig * sqrt_T)
    vega = S * np.exp(-q * T) * sqrt_T * norm.pdf(d1)

    pos = vega[vega > 1e-8]
    scale = float(np.median(pos)) if len(pos) > 0 else 1.0
    w = np.clip((vega / scale) ** 2, clip_low, clip_high)
    return (w / np.mean(w)).astype(np.float32)


def engineer_features_prev_day(raw_df, prev_chains, prev_day):
    """Construct the 11 ML features strictly from the PREVIOUS TRADING DAY's chain
    (Tuesday close -> Wednesday pricing), aligning ML to the exact same 1-trading-day
    information cutoff used by classical `lagged_iv` and `heston`.
    """
    df = raw_df.copy()
    df = df[df["best_bid"] > 0]
    df = df[df["T"] > 0]
    df = df.dropna(subset=["S", "strike", "T", "r", "q", "mid", "impl_volatility", "cp_flag"])
    for col in ("S", "strike", "T", "r", "q", "mid", "impl_volatility", "optionid"):
        df[col] = df[col].astype(float)
    df = df.reset_index(drop=True)

    df["is_call"] = (df["cp_flag"] == "C").astype(int)
    df["moneyness"] = df["strike"] / df["S"]
    F = df["S"] * np.exp((df["r"] - df["q"]) * df["T"])
    df["log_mF"] = np.log(df["strike"] / F)
    df["target_price_over_S"] = df["mid"] / df["S"]
    df["target_iv"] = df["impl_volatility"]

    # Prepare previous-trading-day chains (Tuesday snapshots)
    prev = prev_chains.copy()
    prev = prev[(prev["best_bid"] > 0) & (prev["T"] > 0)]
    prev = prev.dropna(subset=["S", "strike", "T", "r", "impl_volatility", "cp_flag", "optionid"])
    for col in ("S", "strike", "T", "r", "impl_volatility", "optionid"):
        prev[col] = prev[col].astype(float)
    prev_q = prev["q"].astype(float).fillna(0.0) if "q" in prev else 0.0
    prev_F = prev["S"] * np.exp((prev["r"] - prev_q) * prev["T"])
    prev["log_mF"] = np.log(prev["strike"] / prev_F)
    prev_by_date = {d: g for d, g in prev.groupby("date")}

    df["iv_lag"] = np.nan
    df["is_new"] = 0
    df["atm_iv_lag"] = np.nan
    df["spot_ret"] = np.nan

    for date, today in df.groupby("date"):
        t_prev = prev_day.get(date)
        if t_prev is None or t_prev not in prev_by_date:
            continue
        last = prev_by_date[t_prev]

        # 1) Exact optionid match from yesterday; fallback to k-d tree on yesterday's surface
        last_unique = last.drop_duplicates("optionid").set_index("optionid")["impl_volatility"]
        same_id_iv = today["optionid"].map(last_unique)

        if same_id_iv.isna().any():
            imputed_iv = pd.Series(index=today.index, dtype=float)
            for cp in today["cp_flag"].unique():
                sub_today = today[today["cp_flag"] == cp]
                last_cp = last[last["cp_flag"] == cp]
                if not last_cp.empty:
                    tree = cKDTree(np.c_[last_cp["log_mF"], np.sqrt(last_cp["T"])])
                    _, nearest_idx = tree.query(np.c_[sub_today["log_mF"], np.sqrt(sub_today["T"])])
                    imputed_iv.loc[sub_today.index] = last_cp["impl_volatility"].to_numpy()[nearest_idx]
            iv_lag_vals = same_id_iv.fillna(imputed_iv)
        else:
            iv_lag_vals = same_id_iv

        df.loc[today.index, "iv_lag"] = iv_lag_vals
        df.loc[today.index, "is_new"] = same_id_iv.isna().astype(int)

        # 2) Yesterday's market-wide ~1-month ATM IV (not option-specific)
        atm = last[(last["log_mF"].abs() < 0.02) & last["T"].between(20.0 / 365.0, 60.0 / 365.0)]
        if atm.empty:
            atm = last[(last["log_mF"].abs() < 0.05) & last["T"].between(14.0 / 365.0, 90.0 / 365.0)]
        atm_iv = float(atm["impl_volatility"].median()) if not atm.empty else float(last["impl_volatility"].median())
        df.loc[today.index, "atm_iv_lag"] = atm_iv

        # 3) 1-trading-day log return of underlying spot (Tuesday close -> Wednesday close)
        prev_spot = float(last["S"].iloc[0])
        df.loc[today.index, "spot_ret"] = np.log(today["S"] / prev_spot)

    # Signed lagged BS delta (computed from yesterday's IV)
    d1 = (-df["log_mF"] + (df["iv_lag"] ** 2 / 2.0) * df["T"]) / (df["iv_lag"] * np.sqrt(df["T"]))
    call_delta = np.exp(-df["q"] * df["T"]) * norm.cdf(d1)
    put_delta = -np.exp(-df["q"] * df["T"]) * norm.cdf(-d1)
    df["delta_lag"] = np.where(df["is_call"] == 1, call_delta, put_delta)

    # 1-day-lagged BS benchmark price
    bench_call = black_scholes_call(df["S"], df["strike"], df["iv_lag"], df["r"], df["T"], df["q"])
    bench_put = black_scholes_put(df["S"], df["strike"], df["iv_lag"], df["r"], df["T"], df["q"])
    df["benchmark_price"] = np.where(df["is_call"] == 1, bench_call, bench_put)
    df["target_residual"] = df["mid"] - df["benchmark_price"]

    df = df.dropna(
        subset=FEATURES + ["benchmark_price", "target_price_over_S", "target_residual", "target_iv"]
    ).reset_index(drop=True)
    return df


def build_fair_gbm(random_state=0):
    """HistGradientBoostingRegressor with validation early stopping (aligned with NN protocol)."""
    return HistGradientBoostingRegressor(
        max_iter=300,
        max_leaf_nodes=63,
        min_samples_leaf=10,
        learning_rate=0.08,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=random_state,
    )


def build_fair_rf(random_state=0):
    """Regularized Random Forest (matched min_samples_leaf=10 with GBM, capped depth=20)."""
    return RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=10,
        max_features=0.7,
        n_jobs=-1,
        random_state=random_state,
    )


def _format_latex_table(results, name, start_date, end_date, mode_tag, mode_desc, n_quotes, n_days):
    """Build a standalone LaTeX booktabs table snippet from the summary DataFrame."""
    def esc(text):
        return (str(text)
                .replace("\\", r"\textbackslash{}")
                .replace("&", r"\&")
                .replace("%", r"\%")
                .replace("$", r"\$")
                .replace("_", r"\_")
                .replace("–", "--"))

    def fmt(val, ndigits):
        return "--" if pd.isna(val) else f"{val:.{ndigits}f}"

    caption = (
        f"Overall pricing accuracy and runtime on {esc(name)} weekly Wednesday "
        f"calls and puts ({start_date} to {end_date}; {n_quotes:,} quotes across "
        f"{n_days} trading days; 1-day-lagged cutoff; {esc(mode_desc)})."
    )
    label = f"tab:benchmark_{name.lower()}_{start_date[:4]}_1day_{mode_tag}"

    lines = [
        "% Auto-generated by source/error_overall_all.py",
        "% NOTE: Do NOT mix Kai's calls-only random-horizon SPX NN RMSE ($5.26 vs $6.35",
        "% sticky-strike from test_ml_models_spx.py) into this weekly calls+puts table.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & RMSE (\$) & MdAE (\$) & MAPE (\%) & Train (s) & Pred (s) \\",
        r"\midrule",
    ]
    for model_name, row in results.iterrows():
        lines.append(
            f"{esc(model_name)} & "
            f"{fmt(row['RMSE ($)'], 3)} & "
            f"{fmt(row['MdAE ($)'], 3)} & "
            f"{fmt(row['MAPE (%)'], 2)} & "
            f"{fmt(row['Train s'], 2)} & "
            f"{fmt(row['Pred s'], 3)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _bucket_label(interval):
    return f"{interval.left:g}–{interval.right:g}"


def export_bucket_table_and_heatmaps(df, methods, all_labels, name, start_date, mode_tag, mode_desc, save_figs=True):
    """Compute moneyness x maturity RMSE breakdown, save CSV, and generate winner + RMSE heatmaps."""
    work = df.copy()
    work["moneyness"] = work["strike"] / work["S"]
    work["moneyness_bin"] = pd.cut(work["moneyness"], MONEYNESS_BINS)
    work["maturity_bin"] = pd.cut(work["days"], MATURITY_BINS)

    rows = []
    for (m_bin, t_bin), g in work.groupby(["moneyness_bin", "maturity_bin"], observed=False):
        n_opt = len(g)
        rec = {
            "moneyness_bin": _bucket_label(m_bin),
            "maturity_bin": _bucket_label(t_bin),
            "n_options": n_opt,
        }
        rmses = {}
        for m in methods:
            if n_opt > 0:
                err = g[f"price_{m}"] - g["mid"]
                val = float(np.sqrt(np.mean(err ** 2)))
            else:
                val = np.nan
            rec[f"rmse_{m}"] = val
            rmses[m] = val

        valid_all = {m: v for m, v in rmses.items() if np.isfinite(v)}
        rec["best_model"] = min(valid_all, key=valid_all.get) if valid_all else ""
        rec["best_rmse"] = valid_all[rec["best_model"]] if valid_all else np.nan

        valid_no_lag = {m: v for m, v in valid_all.items() if m != "lagged_iv"}
        rec["best_no_lagged_iv"] = min(valid_no_lag, key=valid_no_lag.get) if valid_no_lag else ""
        rec["best_rmse_no_lagged_iv"] = valid_no_lag[rec["best_no_lagged_iv"]] if valid_no_lag else np.nan
        rows.append(rec)

    bucket_df = pd.DataFrame(rows)
    os.makedirs("source/data", exist_ok=True)
    bucket_csv = os.path.join("source", "data", f"benchmark_{name.lower()}_{start_date[:4]}_1day_{mode_tag}_buckets.csv")
    bucket_df.to_csv(bucket_csv, index=False, float_format="%.6f")
    print(f"Saved Buckets: {bucket_csv}")

    if not save_figs:
        return bucket_csv, None, None

    os.makedirs("figures", exist_ok=True)
    m_labels = [f"{a:g}–{b:g}" for a, b in zip(MONEYNESS_BINS[:-1], MONEYNESS_BINS[1:])]
    t_labels = [f"{a:g}–{b:g}" for a, b in zip(MATURITY_BINS[:-1], MATURITY_BINS[1:])]

    # --- Figure 1: Winning-model heatmap (All models vs. Excluding lagged_iv) ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=True)
    min_cell_n = 20

    panel_specs = [
        ("best_model", "best_rmse", "Winning Model (All Models)"),
        ("best_no_lagged_iv", "best_rmse_no_lagged_iv", "Winning Model (Excluding 1-Day Lagged IV)"),
    ]
    model_to_idx = {m: i for i, m in enumerate(methods)}
    cmap_colors = [HEATMAP_COLOURS.get(m, "#7f7f7f") for m in methods]
    cmap = ListedColormap(cmap_colors)

    n_grid = bucket_df.pivot(index="maturity_bin", columns="moneyness_bin", values="n_options").reindex(
        index=t_labels, columns=m_labels
    )

    for ax, (win_col, rmse_col, title) in zip(axes, panel_specs):
        win_grid = bucket_df.pivot(index="maturity_bin", columns="moneyness_bin", values=win_col).reindex(
            index=t_labels, columns=m_labels
        )
        rmse_grid = bucket_df.pivot(index="maturity_bin", columns="moneyness_bin", values=rmse_col).reindex(
            index=t_labels, columns=m_labels
        )

        idx_mat = np.full((len(t_labels), len(m_labels)), np.nan)
        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                n_val = n_grid.iloc[i, j]
                w_m = win_grid.iloc[i, j]
                if pd.notna(n_val) and n_val >= min_cell_n and w_m in model_to_idx:
                    idx_mat[i, j] = model_to_idx[w_m]

        masked = np.ma.masked_invalid(idx_mat)
        cmap_copy = cmap.copy()
        cmap_copy.set_bad(color="#eeeeee")
        ax.imshow(masked, cmap=cmap_copy, vmin=-0.5, vmax=len(methods) - 0.5, aspect="auto")

        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                n_val = n_grid.iloc[i, j]
                w_m = win_grid.iloc[i, j]
                r_val = rmse_grid.iloc[i, j]
                if pd.notna(n_val) and n_val >= min_cell_n and w_m in SHORT_NAMES:
                    txt = f"{SHORT_NAMES[w_m]}\n${r_val:.2f}\n(n={int(n_val):,})"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                            color="white", fontweight="bold")
                else:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="#888888")

        ax.set_xticks(range(len(m_labels)))
        ax.set_xticklabels(m_labels, rotation=30, ha="right")
        ax.set_yticks(range(len(t_labels)))
        ax.set_yticklabels(t_labels)
        ax.set_xlabel("Moneyness (K / S)")
        ax.set_ylabel("Days to Expiry")
        ax.set_title(title, fontweight="bold")

    # Legend bar along bottom
    handles = [
        Patch(color=HEATMAP_COLOURS.get(m, "#7f7f7f"), label=f"{SHORT_NAMES[m]} = {all_labels[m]}")
        for m in methods
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"{name} 2023 Regime Map (1-Day Cutoff) — {mode_desc}", fontweight="bold", fontsize=12)

    winner_fig = os.path.join("figures", f"heatmap_winner_{name.lower()}_{start_date[:4]}_1day_{mode_tag}.png")
    fig.savefig(winner_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Per-model RMSE heatmap grid (shared log colour scale) ---
    ncols = 3
    nrows = int(np.ceil(len(methods) / ncols))
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.2 * nrows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes2).ravel()

    all_vals = []
    grids = {}
    for m in methods:
        g = bucket_df.pivot(index="maturity_bin", columns="moneyness_bin", values=f"rmse_{m}").reindex(
            index=t_labels, columns=m_labels
        ).to_numpy(float)
        g[n_grid.to_numpy(float) < min_cell_n] = np.nan
        grids[m] = g
        valid = g[np.isfinite(g) & (g > 0)]
        if len(valid):
            all_vals.append(valid)

    flat_vals = np.concatenate(all_vals) if all_vals else np.array([1.0, 50.0])
    vmin = max(0.5, float(np.percentile(flat_vals, 2)))
    vmax = float(np.percentile(flat_vals, 98))
    norm_scale = LogNorm(vmin=vmin, vmax=max(vmax, vmin * 2))

    im = None
    for ax, m in zip(axes_flat, methods):
        g = grids[m]
        im = ax.imshow(np.ma.masked_invalid(g), cmap="viridis_r", norm=norm_scale, aspect="auto")
        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                if np.isfinite(g[i, j]):
                    txt_col = "white" if norm_scale(g[i, j]) > 0.55 else "black"
                    ax.text(j, i, f"{g[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color=txt_col)
        ax.set_xticks(range(len(m_labels)))
        ax.set_xticklabels(m_labels, rotation=35, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(t_labels)))
        ax.set_yticklabels(t_labels, fontsize=7.5)
        ax.set_title(SHORT_NAMES.get(m, m), fontweight="bold")
        ax.set_xlabel("K / S", fontsize=8)
        ax.set_ylabel("Days", fontsize=8)

    for ax in axes_flat[len(methods):]:
        ax.axis("off")

    if im is not None:
        cbar = fig2.colorbar(im, ax=axes_flat.tolist(), shrink=0.85, pad=0.02)
        cbar.set_label("RMSE ($ per option, log scale)")
    fig2.suptitle(f"{name} 2023 RMSE ($) by Moneyness × Maturity — {mode_desc}", fontweight="bold", fontsize=12)

    grid_fig = os.path.join("figures", f"heatmap_rmse_grid_{name.lower()}_{start_date[:4]}_1day_{mode_tag}.png")
    fig2.savefig(grid_fig, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print(f"Saved Winner Heatmap: {winner_fig}")
    print(f"Saved RMSE Grid     : {grid_fig}")
    return bucket_csv, winner_fig, grid_fig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified 1-day-aligned classical + ML option pricing accuracy, speed & heatmap benchmark."
    )
    parser.add_argument("--secid", type=int, default=DEFAULT_SECID,
                        help="OptionMetrics SECID (e.g. 108105 for SPX). Prompts if omitted.")
    parser.add_argument("--username", type=str, default=username,
                        help="WRDS username (only needed on first run before returns/VIX are cached).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quote-free", action="store_true",
                       help="Disable option-specific lagged IV features (USE_LAGGED_IV=False).")
    group.add_argument("--with-lagged-iv", action="store_true",
                       help="Enable option-specific lagged IV features (USE_LAGGED_IV=True).")
    parser.add_argument("--unweighted", action="store_true",
                        help="Disable vega^2 sample weighting (use unweighted IV MSE).")
    parser.add_argument("--epochs", type=int, default=NN_MAX_EPOCHS,
                        help="Max epochs per walk-forward month for NN / LSTM / GAN.")
    parser.add_argument("--no-heatmaps", action="store_true",
                        help="Skip saving moneyness x maturity heatmap PNGs.")
    parser.add_argument("--plots", action="store_true",
                        help="Display interactive residual histograms after printing results.")
    return parser.parse_args()


def main():
    args = parse_args()
    wrds_user = args.username
    nn_epochs = args.epochs
    vega_weighted = VEGA_WEIGHTED and (not args.unweighted)
    save_heatmaps = SAVE_HEATMAPS and (not args.no_heatmaps)
    plot_histograms = PLOT_HISTOGRAMS or args.plots

    if args.quote_free:
        use_lagged_iv = False
    elif args.with_lagged_iv:
        use_lagged_iv = True
    else:
        use_lagged_iv = USE_LAGGED_IV

    methods = chosen(METHODS)
    classical = [m for m in methods if m in LABELS]
    ml = [m for m in methods if m in ML_LABELS]
    ALL_LABELS = {**LABELS, **ML_LABELS}

    loss_desc = "vega^2-weighted IV loss" if vega_weighted else "unweighted IV loss"
    if use_lagged_iv:
        ml_features = list(FEATURES)
        ml_target = ML_TARGET
        mode_tag = "with_iv_lag" if vega_weighted else "with_iv_lag_unweighted"
        mode_desc = f"ML with 1-day lagged option IV (11 features, IV-adjustment, {loss_desc})"
    else:
        ml_features = list(QUOTE_FREE_FEATURES)
        if ML_TARGET == "iv":
            ml_target = "iv_direct"
        elif ML_TARGET == "price_over_S":
            ml_target = "price_over_S"
        else:
            raise ValueError(
                "ML_TARGET='residual' depends on benchmark_price (which uses iv_lag). "
                "Use ML_TARGET='iv' or 'price_over_S' when USE_LAGGED_IV=False."
            )
        mode_tag = "quote_free" if vega_weighted else "quote_free_unweighted"
        mode_desc = f"Quote-free ML (8 features, no iv_lag/delta_lag/is_new, direct IV, {loss_desc})"

    secid = args.secid if args.secid is not None else ask_secid()
    name = ticker(secid)
    exercise = exercise_style(secid)

    print("=" * 88)
    print(f"BENCHMARK: {name} (secid={secid}), {start} to {end}, {exercise} options (calls + puts)")
    print(f"Cutoff   : 1-trading-day lag (Tuesday close -> Wednesday) for ALL classical & ML models")
    print(f"ML mode  : {mode_desc}")
    print(f"ML cols  : {ml_features}")
    print(f"Device   : {'cuda' if torch.cuda.is_available() else 'cpu'} | "
          f"NN max epochs/mo: {nn_epochs} (early-stop patience={NN_PATIENCE}, batch={NN_BATCH_SIZE})")
    print("=" * 88)
    if "vix_dec" in methods and secid != SPX:
        print("Note: VIX is S&P 500 vol, so the VIX method is only a rough guide here")

    # =========================================================================
    # 1. Load data (cached locally after first run so Run 2 is 100% offline)
    #    and price classical models
    # =========================================================================
    os.makedirs("source/data", exist_ok=True)
    train_times = {m: 0.0 for m in methods}
    pred_times = {m: 0.0 for m in methods}

    american = exercise == "american"
    rtn = cached(
        f"source/data/cache_returns_{secid}_{start}_{end}.pkl",
        lambda: _load_returns(wrds_user, secid, start, end),
    )
    ex_dates = load_ex_dividend_dates(wrds_user, secid, start, end) if american else None
    df = _load_weekly_chains(wrds_user, secid, start, end, rtn.index, use_dividends=not american)
    if american:
        df = drop_options_over_dividends(df, ex_dates)

    if "vix_dec" in classical:
        vix_df = cached(
            f"source/data/cache_vix_{start}_{end}.pkl",
            lambda: get_vix(wrds_user, start, end, save=False),
        )
        df["vix_dec"] = df["date"].map(vix_df["vix_dec"])

    other_classical = [m for m in classical if m != "vix_dec"]
    df = _add_black_scholes_vols(df, rtn, wrds_user, secid, start, end, other_classical)
    df = _add_black_scholes_prices(df, classical)

    prev_day = _previous_trading_day(rtn)
    prev_chains = _load_previous_day_chains(df, rtn, wrds_user, secid, start, end)

    heston_params = None
    heston_calib_times = None
    heston_time_note = ""

    if "heston" in classical:
        suffix = "" if ex_dates is None else "_american"
        heston_cache = f"source/data/cache_heston_params_{secid}_{start}_{end}{suffix}.pkl"
        heston_time_cache = f"source/data/cache_heston_calib_times_{secid}_{start}_{end}{suffix}.json"

        if os.path.exists(heston_cache):
            print(f"Loading cached Heston parameters from {heston_cache}")
            heston_params = pd.read_pickle(heston_cache)
            if os.path.exists(heston_time_cache):
                with open(heston_time_cache, "r", encoding="utf-8") as f:
                    heston_calib_times = json.load(f)
                heston_time_note = " (from cached per-day calibration log)"
            else:
                heston_time_note = " (cached params had no timing log; delete cache to re-time)"
        else:
            calib_chains = prev_chains
            if ex_dates is not None:
                calib_chains = calib_chains.assign(q=0.0)
                calib_chains = drop_options_over_dividends(calib_chains, ex_dates)
            heston_params = {}
            heston_calib_times = {}
            groups = calib_chains.groupby("date")
            for i, (date, day_chain) in enumerate(groups, 1):
                t0 = time.perf_counter()
                try:
                    heston_params[date] = calibrate_heston_day(day_chain)[0]
                except Exception as e:
                    print(f"\nWarning: Heston calibration failed on {date.date()} ({e})")
                heston_calib_times[pd.Timestamp(date).strftime("%Y-%m-%d")] = time.perf_counter() - t0
                print(f"Heston: calibrated {i}/{len(groups)} days", end="\r")
            print()
            pd.to_pickle(heston_params, heston_cache)
            with open(heston_time_cache, "w", encoding="utf-8") as f:
                json.dump(heston_calib_times, f, indent=2)

        pricing_dates = df["date"].unique()
        params_by_date = {d: heston_params[prev_day[d]] for d in pricing_dates if prev_day[d] in heston_params}
        df["price_heston"] = heston_price_chain(df, params_by_date)

    n_before = len(df)
    df = df.dropna(subset=[f"price_{m}" for m in classical])
    if len(df) < n_before:
        print(f"{n_before - len(df)} of {n_before} options dropped (a classical method had no price for them)")

    # =========================================================================
    # 2. ML models via expanding-window monthly walk-forward (1-day lag cutoff)
    # =========================================================================
    nn_epochs_log = {m: [] for m in ml if m not in ("rf", "gbm")}

    if ml:
        # Build 1-day-lagged features strictly from Tuesday's cached chains
        feat_df = engineer_features_prev_day(df.assign(_orig_idx=df.index), prev_chains, prev_day)
        feat_df["month"] = feat_df["date"].dt.to_period("M")
        all_months = sorted(feat_df["month"].unique())
        if len(all_months) < 3:
            raise ValueError("ML walk-forward needs at least 3 months (2 warm-up months + >=1 test month).")
        months = all_months[2:]   # Jan-Feb initial pool, Mar-Dec evaluated

        for m in ml:
            df[f"price_{m}"] = np.nan

        for month in months:
            train = feat_df[feat_df["month"] < month]
            test = feat_df[feat_df["month"] == month]

            X_train = train[ml_features]
            y_train = target_values(train, ml_target)
            X_test = test[ml_features]
            w_train = compute_vega_weights(train) if vega_weighted else None

            ep_notes = []
            for m in ml:
                if m == "rf":
                    t0 = time.perf_counter()
                    model = build_fair_rf(random_state=0)
                    model.fit(X_train, y_train, sample_weight=w_train)
                    train_times[m] += time.perf_counter() - t0

                    t0 = time.perf_counter()
                    raw_pred = model.predict(X_test)
                    preds = decode_predictions(test, raw_pred, ml_target)
                    pred_times[m] += time.perf_counter() - t0

                elif m == "gbm":
                    t0 = time.perf_counter()
                    model = build_fair_gbm(random_state=0)
                    model.fit(X_train, y_train, sample_weight=w_train)
                    train_times[m] += time.perf_counter() - t0

                    t0 = time.perf_counter()
                    raw_pred = model.predict(X_test)
                    preds = decode_predictions(test, raw_pred, ml_target)
                    pred_times[m] += time.perf_counter() - t0

                else:
                    _sync_if_cuda()
                    t0 = time.perf_counter()
                    bundle = train_nn_model(
                        m, train,
                        target_method=ml_target,
                        epochs=nn_epochs,
                        batch_size=NN_BATCH_SIZE,
                        lr=NN_LR,
                        patience=NN_PATIENCE,
                        features=ml_features,
                        sample_weight=w_train,
                    )
                    _sync_if_cuda()
                    train_times[m] += time.perf_counter() - t0
                    nn_epochs_log[m].append(bundle["epochs_run"])
                    ep_notes.append(f"{m}:{bundle['epochs_run']}ep")

                    _sync_if_cuda()
                    t0 = time.perf_counter()
                    preds = predict_nn_model(bundle, test, history_df=train)
                    _sync_if_cuda()
                    pred_times[m] += time.perf_counter() - t0

                df.loc[test["_orig_idx"].to_numpy(), f"price_{m}"] = preds

            ep_str = (" | " + ", ".join(ep_notes)) if ep_notes else ""
            print(f"ML walk-forward: {month} done (train={len(train):,}, test={len(test):,}{ep_str})")

        # Compare all classical and ML models on the exact same evaluated test options
        df = df.dropna(subset=[f"price_{m}" for m in methods])

    # =========================================================================
    # 3. Fair wall-clock timing for classical models on the exact evaluated set
    # =========================================================================
    for m in classical:
        if m == "hist_vol_zm":
            t0 = time.perf_counter()
            _ = historical_volatility_series(rtn["log_return"], window=60, method="zero_mean").shift(1)
            train_times[m] = time.perf_counter() - t0
        elif m == "hist_vol_dm":
            t0 = time.perf_counter()
            _ = historical_volatility_series(rtn["log_return"], window=60, method="demeaned").shift(1)
            train_times[m] = time.perf_counter() - t0
        elif m == "garch_vol":
            t0 = time.perf_counter()
            _ = garch_vol_series(df["date"], df["days"], rtn["log_return"])
            train_times[m] = time.perf_counter() - t0
        elif m in ("vix_dec", "lagged_iv", "implied"):
            train_times[m] = 0.0
        elif m == "heston":
            eval_dates = df["date"].unique()
            if heston_calib_times is not None:
                train_times[m] = sum(
                    heston_calib_times.get(pd.Timestamp(prev_day[d]).strftime("%Y-%m-%d"), 0.0)
                    for d in eval_dates
                )
            else:
                train_times[m] = np.nan

        if m in BLACK_SCHOLES_METHODS:
            t0 = time.perf_counter()
            _ = _bs_price_vectorized(df, m)
            pred_times[m] = time.perf_counter() - t0
        elif m == "heston":
            eval_params = {d: heston_params[prev_day[d]] for d in df["date"].unique() if prev_day[d] in heston_params}
            t0 = time.perf_counter()
            _ = heston_price_chain(df, eval_params)
            pred_times[m] = time.perf_counter() - t0

    # =========================================================================
    # 4. Results table, CSV + LaTeX export, and moneyness x maturity heatmaps
    # =========================================================================
    errors = overall_errors(df, methods, SHOW_ALL_ERRORS)
    table_data = {
        "RMSE ($)": errors["rmse"],
        "MdAE ($)": errors.get("mdae", {m: np.nan for m in methods}),
        "MAPE (%)": errors.get("mape", {m: np.nan for m in methods}),
        "Train s":  {m: train_times[m] for m in methods},
        "Pred s":   {m: pred_times[m] for m in methods},
    }
    results = pd.DataFrame(table_data).loc[methods].rename(index=ALL_LABELS)
    results.index.name = "Model"

    n_quotes = len(df)
    n_days = df["date"].nunique()
    div_note = ", no dividend before expiry, q = 0" if exercise == "american" else ""

    print(f"\nOverall pricing error & runtime -- {name}, {start} to {end} "
          f"(weekly Wednesdays, 1-day-lagged cutoff, calls + puts{div_note})")
    print(f"ML regime: {mode_desc}")
    print(f"Evaluated on {n_quotes:,} option quotes across {n_days} days "
          f"({df['date'].min().date()} to {df['date'].max().date()})\n")
    print(results.to_string(formatters={
        "RMSE ($)": "{:8.3f}".format,
        "MdAE ($)": "{:8.3f}".format,
        "MAPE (%)": "{:8.2f}".format,
        "Train s":  lambda x: "     n/a" if pd.isna(x) else f"{x:8.2f}",
        "Pred s":   "{:8.3f}".format,
    }))

    if nn_epochs_log:
        ep_summary = ", ".join(
            f"{m}: mean {np.mean(v):.1f} ep (range {min(v)}-{max(v)})"
            for m, v in nn_epochs_log.items() if v
        )
        print(f"\nNN early-stopping convergence: {ep_summary}")

    stem = f"benchmark_{name.lower()}_{start[:4]}_1day_{mode_tag}"
    csv_path = os.path.join("source", "data", f"{stem}.csv")
    tex_path = os.path.join("source", "data", f"{stem}.tex")

    results.to_csv(csv_path, float_format="%.6f")
    latex_snippet = _format_latex_table(
        results, name, start, end, mode_tag, mode_desc, n_quotes, n_days
    )
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(latex_snippet)

    print(f"\nSaved CSV    : {csv_path}")
    print(f"Saved LaTeX  : {tex_path}")
    export_bucket_table_and_heatmaps(
        df, methods, ALL_LABELS, name, start, mode_tag, mode_desc, save_figs=save_heatmaps
    )

    if "heston" in classical and heston_time_note:
        print(f"Heston Train s note: summed over the {n_days} evaluated test dates{heston_time_note}.")
    print("\n--- Methodological Reminders ---")
    print("* DO NOT mix Kai's calls-only random-horizon SPX NN RMSE ($5.26 vs $6.35 sticky-strike")
    print("  from source/ML_models/test_ml_models_spx.py) into this weekly Wednesday calls+puts table.")
    print("* ALL classical and ML models now share the EXACT same 1-trading-day cutoff (Tuesday close ->")
    print("  Wednesday pricing), evaluated on identical Mar-Dec 2023 option quotes.")
    print("* Timing excludes WRDS downloads and disk cache I/O. Train s is cumulative across the")
    print("  evaluated test window (10 monthly fits for ML; per-test-date calibrations for Heston).")

    # =========================================================================
    # 5. Optional residual histograms
    # =========================================================================
    if plot_histograms:
        for m in methods:
            residuals = (df[f"price_{m}"] - df["mid"]).dropna()
            limit = residuals.abs().max()
            bins = np.linspace(-limit, limit, 51)

            plt.figure()
            plt.hist(residuals, bins=bins)
            plt.axvline(0, color="black", linewidth=1)
            plt.xlabel("Residual: model price - market price ($)")
            plt.ylabel("Frequency")
            plt.title(f"{ALL_LABELS[m]}, {name} (1-day, {mode_tag})")
            plt.show()


if __name__ == "__main__":
    main()
