"""
compare_rough_vs_heston.py
==========================
Standalone, 100%-offline benchmark comparing Standard Heston (H = 0.5) against
Rough Heston (H < 0.5, Gatheral-Jaisson-Rosenbaum 2018 / El Euch-Rosenbaum 2019)
on short-dated SPX 2023 options (7-30 days) plus a medium-maturity control
(60-90 days).

Key fairness design:
  1. ZERO LOOK-AHEAD FOR H: Estimates the Hurst exponent H via
     estimate_hurst_gjr strictly from pre-2023 SPX daily returns (2022 lookback
     rows cached locally), alongside a q=2 scaling check and a GJR-GARCH
     conditional-vol comparison.
  2. IDENTICAL 1-TRADING-DAY LAG: On each selected 2023 Wednesday, BOTH models
     calibrate to the exact same Tuesday option subset (5 representative
     expiries spanning 7-95 days, moneyness [0.85, 1.15]) and price the exact
     same Wednesday out-of-sample quotes.
  3. FULL DIAGNOSTICS: Reports Price RMSE ($), MdAE ($), MAPE (%), OTM implied
     volatility RMSE (vol pts), calibration & pricing wall-clock runtime, saves
     CSVs to source/data/, and saves a 2x2 publication figure to figures/.

Run from the repo root:
    python source/classical_models/Heston/compare_rough_vs_heston.py
Optional flags:
    --n-dates 6
    --H 0.10
    --n-riccati-calib 60
    --n-riccati-price 100
    --moneyness-lo 0.85 --moneyness-hi 1.15
"""
import argparse
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

# Resolve repo root cleanly regardless of current working directory
REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = REPO_ROOT / "source"
DATA_DIR = SOURCE_DIR / "data"
FIG_DIR = REPO_ROOT / "figures"

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from classical_models.black_scholes.bs_funcs import (
    black_scholes_call,
    black_scholes_put,
    fit_garch,
)
from classical_models.Heston.heston import (
    calibrate_heston,
    heston_fft_call_grid,
    prepare_wrds_chain,
)
from classical_models.Heston.rough_heston import (
    calibrate_rough_heston,
    estimate_hurst_gjr,
    rough_heston_fft_call_grid,
)


# =============================================================================
# Helpers
# =============================================================================

def _require_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required cache file not found:\n  {path}\n"
            "Please run source/error_overall_all.py once first to generate the "
            "cached SPX 2023 pickles in source/data/."
        )
    return pd.read_pickle(path)


def bs_implied_vol(price, S, K, r, T, q, cp_flag):
    """Invert a European option price to Black-Scholes-Merton implied vol."""
    if not np.isfinite(price) or T <= 0 or S <= 0 or K <= 0:
        return np.nan
    disc_S = S * np.exp(-q * T)
    disc_K = K * np.exp(-r * T)
    is_call = str(cp_flag).upper() == "C"
    if is_call:
        lower = max(disc_S - disc_K, 0.0)
        upper = disc_S
        pricer = black_scholes_call
    else:
        lower = max(disc_K - disc_S, 0.0)
        upper = disc_K
        pricer = black_scholes_put

    if price <= lower + 1e-10 or price >= upper - 1e-10:
        return np.nan

    def obj(sigma):
        return float(pricer(S, K, sigma, r, T, q)) - price

    try:
        return float(brentq(obj, 1e-4, 4.0, xtol=1e-6, maxiter=100))
    except ValueError:
        return np.nan


def estimate_pre_2023_hurst(rtn: pd.DataFrame):
    """Estimate H strictly from pre-2023 SPX daily returns (no look-ahead)."""
    pre_rtn = (
        rtn.loc[rtn.index < pd.Timestamp("2023-01-01"), "log_return"]
        .dropna()
        .astype(float)
    )
    if len(pre_rtn) < 60:
        raise ValueError(
            f"Expected >= 60 pre-2023 daily returns, found {len(pre_rtn)}."
        )

    # 5-day rolling realised volatility (annualised)
    rv5 = np.sqrt((252.0 / 5.0) * (pre_rtn ** 2).rolling(5).sum()).dropna()
    log_rv5 = np.log(np.maximum(rv5.to_numpy(dtype=float), 1e-6))

    # Start lags at 5 trading days (non-overlapping window) to avoid boxcar-smoothing bias
    lags_rv = range(5, 31)
    H_rv_q1 = float(estimate_hurst_gjr(log_rv5, lags=lags_rv, q=1))
    H_rv_q2 = float(estimate_hurst_gjr(log_rv5, lags=lags_rv, q=2))

    # Compare against GJR-GARCH(1,1) conditional vol (smoother Markovian proxy)
    r_arr = pre_rtn.to_numpy(dtype=float)
    garch_params = fit_garch(r_arr, model="gjr-garch", dist="normal")
    r_dm = r_arr - float(np.mean(r_arr))
    sig2 = np.empty(len(r_dm), dtype=float)
    sig2[0] = np.var(r_dm)
    om = garch_params["omega"]
    al = garch_params["alpha"]
    be = garch_params["beta"]
    ga = garch_params["gamma"]
    for t in range(1, len(r_dm)):
        sig2[t] = (
            om
            + al * r_dm[t - 1] ** 2
            + be * sig2[t - 1]
            + ga * r_dm[t - 1] ** 2 * (r_dm[t - 1] < 0)
        )
    log_garch = np.log(np.sqrt(np.maximum(sig2 * 252.0, 1e-12)))
    H_garch_q1 = float(estimate_hurst_gjr(log_garch, lags=range(1, 31), q=1))

    return {
        "n_days": len(pre_rtn),
        "start": str(pre_rtn.index.min().date()),
        "end": str(pre_rtn.index.max().date()),
        "H_rv_q1": H_rv_q1,
        "H_rv_q2": H_rv_q2,
        "H_garch_q1": H_garch_q1,
    }


def build_calib_subset(tue_chain: pd.DataFrame, moneyness_lo: float, moneyness_hi: float):
    """Build identical Tuesday calibration subset (5 expiries, 7-95d)."""
    S0 = float(tue_chain["S"].iloc[0])
    r = float(tue_chain["r"].median())
    q = float(np.nan_to_num(tue_chain["q"].iloc[0])) if "q" in tue_chain.columns else 0.0

    calib_all = prepare_wrds_chain(tue_chain, min_days=7)
    num_cols = ["K", "T", "mid", "forward", "impl_volatility", "days"]
    calib_all[num_cols] = calib_all[num_cols].astype(float)
    calib_all = calib_all[
        calib_all["K"].between(moneyness_lo * S0, moneyness_hi * S0)
        & calib_all["days"].between(7, 95)
    ].copy()
    if calib_all.empty:
        raise ValueError("Calibration subset is empty after filtering.")
    calib_all["forward"] = S0 * np.exp((r - q) * calib_all["T"])

    avail_days = np.sort(calib_all["days"].unique())
    chosen_days = []
    for target in (8, 14, 21, 28, 75):
        closest = float(avail_days[np.argmin(np.abs(avail_days - target))])
        if closest not in chosen_days:
            chosen_days.append(closest)

    calib_df = calib_all[calib_all["days"].isin(chosen_days)].reset_index(drop=True)
    return calib_df, S0, r, q, chosen_days


def build_eval_subset(wed_chain: pd.DataFrame, moneyness_lo: float, moneyness_hi: float):
    """Filter Wednesday out-of-sample options to short (7-30d) + control (60-90d)."""
    df = wed_chain.copy()
    num_cols = ["S", "strike", "T", "r", "mid", "best_bid", "best_offer", "impl_volatility", "days"]
    for col in num_cols:
        df[col] = df[col].astype(float)
    if "q" in df.columns:
        df["q"] = df["q"].astype(float).fillna(0.0)
    else:
        df["q"] = 0.0

    S_wed = float(df["S"].iloc[0])
    keep = (
        (df["best_bid"] > 0)
        & (df["best_offer"] > df["best_bid"])
        & df["impl_volatility"].notna()
        & df["strike"].between(moneyness_lo * S_wed, moneyness_hi * S_wed)
        & (((df["days"] >= 7) & (df["days"] <= 30)) | ((df["days"] >= 60) & (df["days"] <= 90)))
    )
    df = df.loc[keep].reset_index(drop=True)
    if df.empty:
        return df

    df["moneyness"] = df["strike"] / df["S"]
    df["forward"] = df["S"] * np.exp((df["r"] - df["q"]) * df["T"])
    df["is_otm"] = (
        ((df["cp_flag"] == "P") & (df["strike"] < df["forward"]))
        | ((df["cp_flag"] == "C") & (df["strike"] >= df["forward"]))
    )
    df["bucket"] = np.where(
        df["days"] <= 15,
        "7-15d",
        np.where(df["days"] <= 30, "15-30d", "60-90d"),
    )
    return df


def price_eval_chain(eval_df: pd.DataFrame, params: dict, rough: bool, N_riccati: int):
    """Price Wednesday chain via one FFT per unique expiry; return (prices, elapsed_s, n_expiries)."""
    prices = np.full(len(eval_df), np.nan, dtype=float)
    unique_Ts = np.sort(eval_df["T"].unique())
    t0 = time.perf_counter()
    for T in unique_Ts:
        mask = (eval_df["T"].values == T)
        sub = eval_df.loc[mask]
        S = float(sub["S"].iloc[0])
        r = float(sub["r"].iloc[0])
        q = float(sub["q"].iloc[0])
        K = sub["strike"].to_numpy(dtype=float)
        is_put = (sub["cp_flag"].to_numpy() == "P")

        if rough:
            strikes_g, calls_g = rough_heston_fft_call_grid(
                S, T, r,
                params["kappa"], params["theta"], params["sigma_v"],
                params["rho"], params["v0"], params["H"],
                q=q, N_riccati=N_riccati,
            )
        else:
            strikes_g, calls_g = heston_fft_call_grid(
                S, T, r,
                params["kappa"], params["theta"], params["sigma_v"],
                params["rho"], params["v0"],
                q=q,
            )
        c = np.interp(K, strikes_g, calls_g)
        prices[mask] = np.where(is_put, c - S * np.exp(-q * T) + K * np.exp(-r * T), c)
    elapsed = time.perf_counter() - t0
    return prices, elapsed, len(unique_Ts)


def compute_bucket_metrics(df: pd.DataFrame, label: str) -> dict:
    """Compute Price RMSE/MdAE/MAPE and OTM IV RMSE (vol pts) for both models."""
    valid = df.dropna(subset=["price_heston", "price_rough", "mid"]).copy()
    err_h = valid["price_heston"] - valid["mid"]
    err_r = valid["price_rough"] - valid["mid"]

    rmse_h = float(np.sqrt(np.mean(err_h ** 2)))
    rmse_r = float(np.sqrt(np.mean(err_r ** 2)))
    mdae_h = float(np.median(np.abs(err_h)))
    mdae_r = float(np.median(np.abs(err_r)))
    mape_h = float(np.mean(np.abs(err_h) / valid["mid"]) * 100.0)
    mape_r = float(np.mean(np.abs(err_r) / valid["mid"]) * 100.0)

    otm = valid[valid["is_otm"]].dropna(subset=["iv_heston", "iv_rough", "impl_volatility"])
    if len(otm) > 0:
        iv_rmse_h = float(np.sqrt(np.mean((otm["iv_heston"] - otm["impl_volatility"]) ** 2)) * 100.0)
        iv_rmse_r = float(np.sqrt(np.mean((otm["iv_rough"] - otm["impl_volatility"]) ** 2)) * 100.0)
    else:
        iv_rmse_h, iv_rmse_r = np.nan, np.nan

    pct_chg = (rmse_r - rmse_h) / rmse_h * 100.0 if rmse_h > 0 else np.nan
    return {
        "bucket": label,
        "n_options": int(len(valid)),
        "n_otm_iv": int(len(otm)),
        "heston_rmse": rmse_h,
        "rough_rmse": rmse_r,
        "rmse_change_pct": pct_chg,
        "heston_mdae": mdae_h,
        "rough_mdae": mdae_r,
        "heston_mape": mape_h,
        "rough_mape": mape_r,
        "heston_iv_rmse_pts": iv_rmse_h,
        "rough_iv_rmse_pts": iv_rmse_r,
    }


def make_summary_figure(
    all_eval: pd.DataFrame,
    summary_df: pd.DataFrame,
    rep_date: pd.Timestamp,
    H_use: float,
    n_dates: int,
    mean_calib_h: float,
    mean_calib_r: float,
    mean_price_h: float,
    mean_price_r: float,
    out_path: Path,
):
    """Create 2x2 side-by-side comparison plot and save to figures/."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    c_std = "#1f77b4"   # blue: Standard Heston
    c_rgh = "#c0392b"   # crimson: Rough Heston

    # --- Helper for OTM smile panels ---
    def plot_smile(ax, target_days, d_lo, d_hi, m_lo, m_hi, panel_title):
        sub_d = all_eval[
            (pd.to_datetime(all_eval["date"]) == pd.Timestamp(rep_date))
            & all_eval["days"].between(d_lo, d_hi)
        ]
        if sub_d.empty:
            ax.text(0.5, 0.5, "No options in maturity range", ha="center", va="center")
            ax.set_title(panel_title, fontweight="bold")
            return
        avail = sub_d["days"].unique()
        chosen_d = float(avail[np.argmin(np.abs(avail - target_days))])
        smile = sub_d[
            (sub_d["days"] == chosen_d)
            & sub_d["is_otm"]
            & sub_d["moneyness"].between(m_lo, m_hi)
        ].sort_values("moneyness")

        ax.scatter(
            smile["moneyness"], smile["impl_volatility"] * 100.0,
            color="black", s=22, alpha=0.8, label="Market OTM IV", zorder=3
        )
        m_h = smile.dropna(subset=["iv_heston"])
        m_r = smile.dropna(subset=["iv_rough"])
        ax.plot(
            m_h["moneyness"], m_h["iv_heston"] * 100.0,
            color=c_std, linestyle="--", linewidth=2.1, label="Standard Heston (H = 0.5)", zorder=4
        )
        ax.plot(
            m_r["moneyness"], m_r["iv_rough"] * 100.0,
            color=c_rgh, linestyle="-", linewidth=2.1, label=f"Rough Heston (H = {H_use:.3f})", zorder=5
        )
        iv_h = np.sqrt(np.mean((m_h["iv_heston"] - m_h["impl_volatility"]) ** 2)) * 100.0 if len(m_h) else np.nan
        iv_r = np.sqrt(np.mean((m_r["iv_rough"] - m_r["impl_volatility"]) ** 2)) * 100.0 if len(m_r) else np.nan
        ax.set_title(
            f"{panel_title} ({rep_date.date()}, {int(round(chosen_d))}d)\n"
            f"OTM IV RMSE: Std {iv_h:.2f} vs Rough {iv_r:.2f} vol pts",
            fontweight="bold", fontsize=10.5
        )
        ax.set_xlabel("Moneyness (K / S)")
        ax.set_ylabel("Implied Volatility (%)")
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=9)

    plot_smile(
        axes[0, 0], target_days=14, d_lo=7, d_hi=30, m_lo=0.88, m_hi=1.12,
        panel_title="(a) Short-Dated OTM Smile"
    )
    plot_smile(
        axes[0, 1], target_days=75, d_lo=60, d_hi=90, m_lo=0.85, m_hi=1.15,
        panel_title="(b) Medium-Dated Control OTM Smile"
    )

    # --- Panel (c): Out-of-sample Price RMSE ($) across buckets ---
    ax_c = axes[1, 0]
    plot_buckets = ["7-15d", "15-30d", "Control (60-90d)"]
    b_sub = summary_df.set_index("bucket").loc[plot_buckets]
    x = np.arange(len(plot_buckets))
    width = 0.36
    bars_h = ax_c.bar(x - width / 2, b_sub["heston_rmse"], width, color=c_std, label="Standard Heston (H = 0.5)")
    bars_r = ax_c.bar(x + width / 2, b_sub["rough_rmse"], width, color=c_rgh, label=f"Rough Heston (H = {H_use:.3f})")

    ymax = max(float(b_sub["heston_rmse"].max()), float(b_sub["rough_rmse"].max())) * 1.28
    ax_c.set_ylim(0, ymax)
    for bar, iv_val in zip(bars_h, b_sub["heston_iv_rmse_pts"]):
        h = bar.get_height()
        ax_c.text(
            bar.get_x() + bar.get_width() / 2, h + ymax * 0.02,
            f"${h:.2f}\n({iv_val:.2f}% IV)", ha="center", va="bottom", fontsize=8
        )
    for bar, iv_val in zip(bars_r, b_sub["rough_iv_rmse_pts"]):
        h = bar.get_height()
        ax_c.text(
            bar.get_x() + bar.get_width() / 2, h + ymax * 0.02,
            f"${h:.2f}\n({iv_val:.2f}% IV)", ha="center", va="bottom", fontsize=8
        )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(["7–15 days\n(short)", "15–30 days\n(short)", "60–90 days\n(control)"])
    ax_c.set_ylabel("Out-of-Sample Price RMSE ($)")
    ax_c.set_title("(c) Out-of-Sample Pricing Error by Maturity", fontweight="bold", fontsize=10.5)
    ax_c.grid(axis="y", alpha=0.25)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(frameon=False, fontsize=9)

    # --- Panel (d): Wall-clock runtime per day (s) ---
    ax_d = axes[1, 1]
    labels = ["Standard Heston\n(closed-form CF)", f"Rough Heston\n(fractional Riccati, H={H_use:.3f})"]
    calib_vals = [mean_calib_h, mean_calib_r]
    price_vals = [mean_price_h, mean_price_r]
    xd = np.arange(2)
    ax_d.bar(xd, calib_vals, 0.5, color=[c_std, c_rgh], label="Calibration (5 expiries, Tue)")
    ax_d.bar(xd, price_vals, 0.5, bottom=calib_vals, color=["#7fb3d5", "#f1948a"], label="Pricing (Wed eval chain)")

    totals = [c + p for c, p in zip(calib_vals, price_vals)]
    dmax = max(totals) * 1.28 if max(totals) > 0 else 1.0
    ax_d.set_ylim(0, dmax)
    for xi, tot, cv, pv in zip(xd, totals, calib_vals, price_vals):
        ax_d.text(
            xi, tot + dmax * 0.025,
            f"{tot:.2f} s/day\n(cal {cv:.2f}s | pr {pv:.2f}s)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )
    if totals[0] > 0:
        ratio = totals[1] / totals[0]
        ax_d.text(
            0.5, 0.88,
            f"Rough / Standard runtime: {ratio:.1f}×",
            ha="center", va="center", transform=ax_d.transAxes,
            fontsize=9.5, bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9f9", edgecolor="#bbbbbb")
        )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(labels)
    ax_d.set_ylabel("Mean Wall-Clock Time per Date (s)")
    ax_d.set_title("(d) Computational Cost per Evaluation Day", fontweight="bold", fontsize=10.5)
    ax_d.grid(axis="y", alpha=0.25)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(frameon=False, fontsize=9)

    fig.suptitle(
        f"SPX 2023: Rough Heston (H = {H_use:.3f}) vs Standard Heston (H = 0.5) — "
        f"{n_dates} Wednesdays, 1-Day Lag (Zero Look-Ahead)",
        fontweight="bold", fontsize=12.5
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare Rough Heston vs Standard Heston on short-dated SPX 2023 options."
    )
    parser.add_argument("--n-dates", type=int, default=6,
                        help="Number of evenly spaced 2023 Wednesdays to evaluate (default: 6).")
    parser.add_argument("--H", type=float, default=None,
                        help="Optional Hurst exponent override (0 < H < 0.5). Default: estimate from pre-2023 data.")
    parser.add_argument("--n-riccati-calib", type=int, default=60,
                        help="Fractional Riccati steps during calibration (default: 60).")
    parser.add_argument("--n-riccati-price", type=int, default=100,
                        help="Fractional Riccati steps during out-of-sample pricing (default: 100).")
    parser.add_argument("--moneyness-lo", type=float, default=0.85,
                        help="Lower strike/spot filter (default: 0.85).")
    parser.add_argument("--moneyness-hi", type=float, default=1.15,
                        help="Upper strike/spot filter (default: 1.15).")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.H is not None and not (0.0 < args.H < 0.5):
        raise ValueError(f"--H must satisfy 0 < H < 0.5 (got {args.H}).")

    print("=" * 82)
    print("ROUGH HESTON vs STANDARD HESTON — SPX 2023 SHORT-DATED BENCHMARK")
    print("=" * 82)

    # 1. Load cached SPX 2023 data (100% offline)
    rtn = _require_cache(DATA_DIR / "cache_returns_108105_2023-01-01_2023-12-31.pkl")
    weekly = _require_cache(DATA_DIR / "cache_weekly_chains_108105_2023-01-01_2023-12-31.pkl")
    prev_chains = _require_cache(DATA_DIR / "cache_prev_day_chains_108105_2023-01-01_2023-12-31.pkl")
    prev_day = dict(zip(rtn.index[1:], rtn.index[:-1]))

    # 2. Estimate H strictly prior to 2023 (zero look-ahead)
    h_info = estimate_pre_2023_hurst(rtn)
    print("\n1. Pre-2023 Hurst Exponent Estimation (Zero Look-Ahead)")
    print(f"   Sample : {h_info['start']} to {h_info['end']} ({h_info['n_days']} daily SPX returns)")
    print(f"   GJR estimator on 5-day log realised vol (lags 5..30, q=1): H = {h_info['H_rv_q1']:.4f}")
    print(f"   Scaling check (lags 5..30, q=2)                          : H = {h_info['H_rv_q2']:.4f}")
    print(f"   GJR estimator on GJR-GARCH(1,1) log vol (lags 1..30, q=1): H = {h_info['H_garch_q1']:.4f}")
    print("   Note: Markovian GARCH conditional vol smooths shocks exponentially, so it")
    print("         typically looks much smoother (higher H) than raw realised volatility.")
    print("   Sanity check vs Gatheral, Jaisson & Rosenbaum (2018): canonical SPX H ~ 0.10")
    print("         (intraday RV typically 0.07-0.14; daily-return 5d RV is noisier).")

    if args.H is not None:
        H_use = float(args.H)
        print(f"   -> Using user override H = {H_use:.4f}")
    else:
        H_raw = h_info["H_rv_q1"]
        if H_raw <= 0.02 or H_raw >= 0.48:
            H_use = float(np.clip(H_raw, 0.04, 0.45))
            print(f"   -> Raw estimate {H_raw:.4f} outside (0.02, 0.48); clipped to H = {H_use:.4f}")
        else:
            H_use = H_raw
            print(f"   -> Using estimated H = {H_use:.4f} (fixed for all 2023 test dates)")

    # 3. Pick evenly spaced 2023 Wednesdays
    all_dates = sorted(pd.DatetimeIndex(weekly["date"].unique()))
    n_dates = min(max(args.n_dates, 1), len(all_dates))
    if len(all_dates) >= 5 and n_dates <= len(all_dates) - 4:
        idx = np.linspace(2, len(all_dates) - 3, n_dates, dtype=int)
    else:
        idx = np.linspace(0, len(all_dates) - 1, n_dates, dtype=int)
    selected_dates = [all_dates[i] for i in idx]

    print(f"\n2. Evaluating {len(selected_dates)} Wednesdays (1-day lag, moneyness [{args.moneyness_lo:.2f}, {args.moneyness_hi:.2f}])")
    print("   Dates:", ", ".join(str(d.date()) for d in selected_dates))
    print(f"   Fractional Riccati grid: N_calib={args.n_riccati_calib}, N_price={args.n_riccati_price}")

    eval_frames = []
    by_date_rows = []
    total_calib_h = 0.0
    total_calib_r = 0.0
    total_price_h = 0.0
    total_price_r = 0.0
    total_expiries = 0

    for i, d in enumerate(selected_dates, 1):
        t_prev = prev_day.get(d)
        if t_prev is None:
            print(f"   [{i}/{len(selected_dates)}] Skipping {d.date()} (no previous trading day)")
            continue

        tue_chain = prev_chains[prev_chains["date"] == t_prev]
        wed_chain = weekly[weekly["date"] == d]
        if tue_chain.empty or wed_chain.empty:
            print(f"   [{i}/{len(selected_dates)}] Skipping {d.date()} (missing chain data)")
            continue

        calib_df, S0, r, q, chosen_days = build_calib_subset(
            tue_chain, args.moneyness_lo, args.moneyness_hi
        )
        eval_df = build_eval_subset(wed_chain, args.moneyness_lo, args.moneyness_hi)
        if eval_df.empty:
            print(f"   [{i}/{len(selected_dates)}] Skipping {d.date()} (empty eval chain)")
            continue

        print(f"\n   [{i}/{len(selected_dates)}] Eval {d.date()} (calib Tue {t_prev.date()}, "
              f"S0={S0:.2f}, {len(calib_df)} calib quotes across DTE {[int(x) for x in chosen_days]})")

        # Calibrate Standard Heston
        t0 = time.perf_counter()
        p_h, res_h = calibrate_heston(calib_df, r=r, q=q, n_starts=1)
        t_cal_h = time.perf_counter() - t0
        feller_h = 2.0 * p_h["kappa"] * p_h["theta"] - p_h["sigma_v"] ** 2
        print(f"      Std Heston   ({t_cal_h:5.2f}s, nfev={res_h.nfev:3d}): "
              f"kappa={p_h['kappa']:.3f} theta={p_h['theta']:.4f} "
              f"sig_v={p_h['sigma_v']:.3f} rho={p_h['rho']:.3f} v0={p_h['v0']:.4f} "
              f"| Feller={feller_h:+.3f}")

        # Calibrate Rough Heston (same calib_df, same r, q, fixed H)
        t0 = time.perf_counter()
        p_r, res_r = calibrate_rough_heston(
            calib_df, r=r, H=H_use, q=q, n_starts=1, N_riccati=args.n_riccati_calib
        )
        t_cal_r = time.perf_counter() - t0
        feller_r = 2.0 * p_r["kappa"] * p_r["theta"] - p_r["sigma_v"] ** 2
        print(f"      Rough Heston ({t_cal_r:5.2f}s, nfev={res_r.nfev:3d}): "
              f"kappa={p_r['kappa']:.3f} theta={p_r['theta']:.4f} "
              f"sig_v={p_r['sigma_v']:.3f} rho={p_r['rho']:.3f} v0={p_r['v0']:.4f} "
              f"H={H_use:.3f} | Feller={feller_r:+.3f}")

        # Out-of-sample pricing on Wednesday
        prices_h, t_pr_h, n_exp = price_eval_chain(eval_df, p_h, rough=False, N_riccati=0)
        prices_r, t_pr_r, _ = price_eval_chain(eval_df, p_r, rough=True, N_riccati=args.n_riccati_price)
        eval_df["price_heston"] = prices_h
        eval_df["price_rough"] = prices_r

        # Invert OTM model prices to implied volatilities (for smile plots & IV RMSE)
        iv_h = np.full(len(eval_df), np.nan, dtype=float)
        iv_r = np.full(len(eval_df), np.nan, dtype=float)
        for row_idx in np.flatnonzero(eval_df["is_otm"].to_numpy()):
            row = eval_df.iloc[row_idx]
            iv_h[row_idx] = bs_implied_vol(
                row["price_heston"], row["S"], row["strike"], row["r"], row["T"], row["q"], row["cp_flag"]
            )
            iv_r[row_idx] = bs_implied_vol(
                row["price_rough"], row["S"], row["strike"], row["r"], row["T"], row["q"], row["cp_flag"]
            )
        eval_df["iv_heston"] = iv_h
        eval_df["iv_rough"] = iv_r

        total_calib_h += t_cal_h
        total_calib_r += t_cal_r
        total_price_h += t_pr_h
        total_price_r += t_pr_r
        total_expiries += n_exp

        m_short = compute_bucket_metrics(eval_df[eval_df["days"] <= 30], "Short (7-30d)")
        m_ctrl = compute_bucket_metrics(eval_df[eval_df["days"] >= 60], "Control (60-90d)")
        print(f"      OOS Price RMSE ($) — Short 7-30d: Std {m_short['heston_rmse']:.2f} vs "
              f"Rough {m_short['rough_rmse']:.2f} ({m_short['rmse_change_pct']:+.1f}%) | "
              f"Control 60-90d: Std {m_ctrl['heston_rmse']:.2f} vs "
              f"Rough {m_ctrl['rough_rmse']:.2f} ({m_ctrl['rmse_change_pct']:+.1f}%)")

        by_date_rows.append({
            "date": str(d.date()),
            "calib_date": str(t_prev.date()),
            "n_calib": len(calib_df),
            "n_eval": len(eval_df),
            "n_expiries": n_exp,
            "H_used": H_use,
            "short_heston_rmse": m_short["heston_rmse"],
            "short_rough_rmse": m_short["rough_rmse"],
            "short_rmse_chg_pct": m_short["rmse_change_pct"],
            "short_heston_iv_rmse_pts": m_short["heston_iv_rmse_pts"],
            "short_rough_iv_rmse_pts": m_short["rough_iv_rmse_pts"],
            "ctrl_heston_rmse": m_ctrl["heston_rmse"],
            "ctrl_rough_rmse": m_ctrl["rough_rmse"],
            "ctrl_rmse_chg_pct": m_ctrl["rmse_change_pct"],
            "ctrl_heston_iv_rmse_pts": m_ctrl["heston_iv_rmse_pts"],
            "ctrl_rough_iv_rmse_pts": m_ctrl["rough_iv_rmse_pts"],
            "heston_calib_s": t_cal_h,
            "rough_calib_s": t_cal_r,
            "heston_price_s": t_pr_h,
            "rough_price_s": t_pr_r,
            "heston_kappa": p_h["kappa"],
            "heston_theta": p_h["theta"],
            "heston_sigma_v": p_h["sigma_v"],
            "heston_rho": p_h["rho"],
            "heston_v0": p_h["v0"],
            "rough_kappa": p_r["kappa"],
            "rough_theta": p_r["theta"],
            "rough_sigma_v": p_r["sigma_v"],
            "rough_rho": p_r["rho"],
            "rough_v0": p_r["v0"],
        })
        eval_frames.append(eval_df)

    if not eval_frames:
        raise RuntimeError("No dates were successfully evaluated.")

    all_eval = pd.concat(eval_frames, ignore_index=True)
    by_date_df = pd.DataFrame(by_date_rows)
    n_done = len(by_date_df)

    # 4. Aggregate summary table
    summary_rows = [
        compute_bucket_metrics(all_eval[all_eval["bucket"] == "7-15d"], "7-15d"),
        compute_bucket_metrics(all_eval[all_eval["bucket"] == "15-30d"], "15-30d"),
        compute_bucket_metrics(all_eval[all_eval["days"] <= 30], "Short (7-30d)"),
        compute_bucket_metrics(all_eval[all_eval["days"] >= 60], "Control (60-90d)"),
        compute_bucket_metrics(all_eval, "All evaluated"),
    ]
    summary_df = pd.DataFrame(summary_rows)

    print("\n" + "=" * 82)
    print(f"3. AGGREGATE OUT-OF-SAMPLE RESULTS ({n_done} Wednesdays, H = {H_use:.4f})")
    print("=" * 82)
    header = (
        f"{'Bucket':<18} {'N':>6} | {'Std RMSE':>8} {'Rgh RMSE':>8} {'Chg %':>7} | "
        f"{'Std IVpt':>8} {'Rgh IVpt':>8} | {'Std MdAE':>8} {'Rgh MdAE':>8}"
    )
    print(header)
    print("-" * len(header))
    for _, row in summary_df.iterrows():
        print(
            f"{row['bucket']:<18} {int(row['n_options']):>6d} | "
            f"${row['heston_rmse']:>7.2f} ${row['rough_rmse']:>7.2f} {row['rmse_change_pct']:>+6.1f}% | "
            f"{row['heston_iv_rmse_pts']:>8.2f} {row['rough_iv_rmse_pts']:>8.2f} | "
            f"${row['heston_mdae']:>7.2f} ${row['rough_mdae']:>7.2f}"
        )

    mean_cal_h = total_calib_h / n_done
    mean_cal_r = total_calib_r / n_done
    mean_pr_h = total_price_h / n_done
    mean_pr_r = total_price_r / n_done
    ms_exp_h = (total_price_h / total_expiries) * 1000.0 if total_expiries else np.nan
    ms_exp_r = (total_price_r / total_expiries) * 1000.0 if total_expiries else np.nan
    tot_h = total_calib_h + total_price_h
    tot_r = total_calib_r + total_price_r

    print("\n4. WALL-CLOCK RUNTIME BREAKDOWN")
    print(f"   Standard Heston : calib {total_calib_h:6.2f}s ({mean_cal_h:5.2f}s/day) | "
          f"price {total_price_h:5.2f}s ({ms_exp_h:6.2f} ms/expiry) | total {tot_h:6.2f}s")
    print(f"   Rough Heston    : calib {total_calib_r:6.2f}s ({mean_cal_r:5.2f}s/day) | "
          f"price {total_price_r:5.2f}s ({ms_exp_r:6.2f} ms/expiry) | total {tot_r:6.2f}s")
    if tot_h > 0:
        print(f"   Runtime ratio   : Rough is {tot_r / tot_h:.1f}x slower overall "
              f"(calib {mean_cal_r / mean_cal_h:.1f}x | price {mean_pr_r / mean_pr_h:.1f}x)")

    # 5. Save CSVs and figure
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary_csv = DATA_DIR / "rough_vs_heston_spx_2023_summary.csv"
    by_date_csv = DATA_DIR / "rough_vs_heston_spx_2023_by_date.csv"
    summary_df.to_csv(summary_csv, index=False)
    by_date_df.to_csv(by_date_csv, index=False)

    rep_date = pd.Timestamp(by_date_df.iloc[len(by_date_df) // 2]["date"])
    fig_path = FIG_DIR / "rough_vs_heston_spx_2023.png"
    make_summary_figure(
        all_eval=all_eval,
        summary_df=summary_df,
        rep_date=rep_date,
        H_use=H_use,
        n_dates=n_done,
        mean_calib_h=mean_cal_h,
        mean_calib_r=mean_cal_r,
        mean_price_h=mean_pr_h,
        mean_price_r=mean_pr_r,
        out_path=fig_path,
    )

    print("\n5. SAVED OUTPUTS")
    print(f"   Summary CSV : {summary_csv}")
    print(f"   By-date CSV : {by_date_csv}")
    print(f"   Figure PNG  : {fig_path}")
    print("=" * 82)


if __name__ == "__main__":
    main()
