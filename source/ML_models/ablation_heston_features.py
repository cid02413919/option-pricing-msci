"""Matched-Information Quote-Free Benchmark: Strict Level Playing Field (All Models).

Motivation (plain English):
  In our baseline Round 2 + Ch. 6 quote-free benchmark:
    - Heston FFT & Heston PINNs got Tuesday's 5 Heston knobs (v0, kappa, theta, xi, rho),
      but did NOT get Tuesday's 1-month ATM IV or Wednesday's 1-day index return (spot_ret).
    - Quote-free ML (RF, GBM, MLP, LSTM, GAN) got atm_iv_lag and spot_ret, but did NOT get
      Tuesday's 5 Heston knobs (so they couldn't see yesterday's long-term vol or skew).

This script puts EVERY quote-free model on the EXACT same Tuesday-close information set
(still ZERO option-specific iv_lag, delta_lag, or is_new — still works on brand-new options!)
on the exact same 702,009 SPX 2023 quotes (44 Wednesdays, 10 expanding walk-forward months):
  - RF, GBM, MLP, LSTM, GAN (+ 5 Tuesday Heston knobs -> 13 features, vega^2-weighted IV loss)
  - Hybrid Heston PINN (+ atm_iv_lag & spot_ret -> 11 inputs, trained from scratch + PDE)
  - Bonus check: GBM + 2 free Tuesday surface stats (6m-1m term slope & put-call skew,
    10 features, 0 s Heston calibration) to test whether 2 free chain stats already suffice.

Any remaining gap across RF, GBM, MLP, LSTM, GAN, Hybrid PINN, Pure-Physics PINN, and
Heston FFT is now 100% pure model design (not missing Tuesday market information).

Run from the repo root (100% offline using existing SPX 2023 caches):
    python source/ML_models/ablation_heston_features.py --smoke-test   # ~40 s check
    python source/ML_models/ablation_heston_features.py                # ~35-40 min full run
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

if "source" not in sys.path:
    sys.path.append("source")  # run from the repo root

from classical_models.comparing_models.compare_funcs import SPX, overall_errors
from error_overall_all import (
    MONEYNESS_BINS, MATURITY_BINS, QUOTE_FREE_FEATURES,
    NN_MAX_EPOCHS, NN_BATCH_SIZE, NN_LR, NN_PATIENCE,
    build_fair_gbm, build_fair_rf, compute_vega_weights, _bucket_label,
)
from ML_models.neural_networks.neural_nets import (
    decode_predictions, predict_nn_model, target_values, train_nn_model,
)
from ML_models.pinn import (
    START, END, S_REF, HESTON_BOX_MIN, HESTON_BOX_MAX,
    PINN_LABELS, PINN_SHORT_NAMES, PINN_COLOURS, PINNNet,
    _set_seed, _call_to_put_parity, _eval_hybrid_val_loss,
    heston_physics_loss, load_round2_spx_data,
)

HESTON_KNOB_COLS = ["v0_prev", "kappa_prev", "theta_prev", "xi_prev", "rho_prev"]
SURFACE_STAT_COLS = ["term_slope_lag", "skew_lag"]

# Extended 11-input box for Hybrid PINN + (atm_iv_lag, spot_ret)
EXT_BOX_MIN = np.append(HESTON_BOX_MIN, np.array([0.05, -0.06], dtype=np.float32))
EXT_BOX_MAX = np.append(HESTON_BOX_MAX, np.array([0.50,  0.06], dtype=np.float32))

PINN_OVERLAY_CSV = os.path.join("source", "data", "pinn_spx_2023_1day_quote_free_overlay.csv")
PINN_BUCKETS_CSV = os.path.join("source", "data", "pinn_spx_2023_1day_quote_free_buckets.csv")

ABLATION_LABELS = {
    "gbm_surf":        "GBM (quote-free + Tue slope/skew)",
    "rf_heston":       "Random Forest (matched info: +5 Heston knobs)",
    "gbm_heston":      "GBM (matched info: +5 Heston knobs)",
    "mlp_heston":      "MLP (matched info: +5 Heston knobs)",
    "lstm_heston":     "LSTM (matched info: +5 Heston knobs)",
    "gan_heston":      "GAN (matched info: +5 Heston knobs)",
    "pinn_hybrid_mkt": "Heston PINN hybrid (matched info: +atm_iv, ret)",
}
ABLATION_SHORT = {
    **PINN_SHORT_NAMES,
    "gbm_surf":        "GBM+Surf",
    "rf_heston":       "RF+",
    "gbm_heston":      "GBM+",
    "mlp_heston":      "MLP+",
    "lstm_heston":     "LSTM+",
    "gan_heston":      "GAN+",
    "pinn_hybrid_mkt": "PINN-Hyb+",
}
# Matched family colours so Left (Before) and Right (After) panels are instantly comparable
MATCHED_COLOURS = {
    "hist_vol_zm":     PINN_COLOURS["hist_vol_zm"],
    "vix_dec":         PINN_COLOURS["vix_dec"],
    "heston":          PINN_COLOURS["heston"],
    "pinn_pure":       PINN_COLOURS["pinn_pure"],
    "rf":              PINN_COLOURS["rf"],
    "rf_heston":       PINN_COLOURS["rf"],
    "gbm":             PINN_COLOURS["gbm"],
    "gbm_heston":      PINN_COLOURS["gbm"],
    "nn":              PINN_COLOURS["nn"],
    "mlp_heston":      PINN_COLOURS["nn"],
    "lstm":            PINN_COLOURS["lstm"],
    "lstm_heston":     PINN_COLOURS["lstm"],
    "gan":             PINN_COLOURS["gan"],
    "gan_heston":      PINN_COLOURS["gan"],
    "pinn_hybrid":     PINN_COLOURS["pinn_hybrid"],
    "pinn_hybrid_mkt": PINN_COLOURS["pinn_hybrid"],
    "gbm_surf":        "#0072b2",
}


def _sync_if_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _compute_tuesday_surface_stats(prev_chains):
    """Compute 2 market-wide Tuesday surface summary stats (100% quote-free, zero calib):
      - term_slope_lag : Tuesday 6-month ATM IV minus Tuesday 1-month ATM IV
      - skew_lag       : Tuesday downside put IV (K/S ~ 0.91) minus upside call IV (K/S ~ 1.07)
    """
    prev = prev_chains.copy()
    prev = prev[(prev["best_bid"] > 0) & (prev["T"] > 0)]
    prev = prev.dropna(subset=["S", "strike", "T", "r", "impl_volatility", "cp_flag"])
    for col in ("S", "strike", "T", "r", "impl_volatility"):
        prev[col] = prev[col].astype(float)
    prev_q = prev["q"].astype(float).fillna(0.0) if "q" in prev else 0.0
    prev_F = prev["S"] * np.exp((prev["r"] - prev_q) * prev["T"])
    prev["log_mF"] = np.log(prev["strike"] / prev_F)
    prev["moneyness"] = prev["strike"] / prev["S"]

    stats = {}
    for t_date, g in prev.groupby("date"):
        atm_1m = g[(g["log_mF"].abs() < 0.02) & g["T"].between(20.0 / 365.0, 60.0 / 365.0)]
        if atm_1m.empty:
            atm_1m = g[(g["log_mF"].abs() < 0.05) & g["T"].between(14.0 / 365.0, 90.0 / 365.0)]
        iv_1m = float(atm_1m["impl_volatility"].median()) if not atm_1m.empty else float(g["impl_volatility"].median())

        atm_6m = g[(g["log_mF"].abs() < 0.03) & g["T"].between(120.0 / 365.0, 240.0 / 365.0)]
        if atm_6m.empty:
            atm_6m = g[(g["log_mF"].abs() < 0.06) & g["T"].between(90.0 / 365.0, 365.0 / 365.0)]
        iv_6m = float(atm_6m["impl_volatility"].median()) if not atm_6m.empty else iv_1m

        med = g[g["T"].between(20.0 / 365.0, 90.0 / 365.0)]
        puts_dn = med[(med["cp_flag"] == "P") & med["moneyness"].between(0.88, 0.94)]
        calls_up = med[(med["cp_flag"] == "C") & med["moneyness"].between(1.04, 1.10)]
        if puts_dn.empty:
            puts_dn = g[(g["cp_flag"] == "P") & g["moneyness"].between(0.85, 0.96)]
        if calls_up.empty:
            calls_up = g[(g["cp_flag"] == "C") & g["moneyness"].between(1.02, 1.15)]
        skew = (
            float(puts_dn["impl_volatility"].median()) - float(calls_up["impl_volatility"].median())
            if (not puts_dn.empty and not calls_up.empty) else 0.0
        )

        stats[t_date] = {
            "atm_iv_1m": iv_1m,
            "term_slope_lag": iv_6m - iv_1m,
            "skew_lag": skew,
            "prev_spot": float(g["S"].iloc[0]),
        }
    return stats


def _attach_surface_features(df, tue_stats, prev_day, ensure_base_cols=False):
    """Attach Tuesday's market-wide term_slope_lag and skew_lag (1-day lag, quote-free)."""
    out = df.copy()
    if ensure_base_cols:
        out["moneyness"] = out["strike"] / out["S"]
        F = out["S"] * np.exp((out["r"] - out["q"]) * out["T"])
        out["log_mF"] = np.log(out["strike"] / F)
        out["atm_iv_lag"] = out["date"].map(
            lambda d: tue_stats[prev_day[d]]["atm_iv_1m"] if (d in prev_day and prev_day[d] in tue_stats) else np.nan
        )
        prev_s = out["date"].map(
            lambda d: tue_stats[prev_day[d]]["prev_spot"] if (d in prev_day and prev_day[d] in tue_stats) else np.nan
        )
        out["spot_ret"] = np.log(out["S"] / prev_s)

    out["term_slope_lag"] = out["date"].map(
        lambda d: tue_stats[prev_day[d]]["term_slope_lag"] if (d in prev_day and prev_day[d] in tue_stats) else np.nan
    )
    out["skew_lag"] = out["date"].map(
        lambda d: tue_stats[prev_day[d]]["skew_lag"] if (d in prev_day and prev_day[d] in tue_stats) else np.nan
    )
    return out


# =============================================================================
# Extended Hybrid PINN (11 inputs: 9 Heston + atm_iv_lag + spot_ret)
# =============================================================================

def _heston_mkt_input_matrix(df):
    """Build 11-column physical input array: (x, v, tau, r, q, kappa, theta, xi, rho, atm_iv_lag, spot_ret).
    Leaves (x, tau, r, q) UNCLIPPED so intrinsic_smooth & put-call parity remain exact.
    """
    S = df["S"].to_numpy(float)
    K = df["strike"].to_numpy(float)
    mat = np.column_stack([
        np.log(S / K),
        df["v0_prev"].to_numpy(float),
        df["T"].to_numpy(float),
        df["r"].to_numpy(float),
        df["q"].to_numpy(float),
        df["kappa_prev"].to_numpy(float),
        df["theta_prev"].to_numpy(float),
        df["xi_prev"].to_numpy(float),
        df["rho_prev"].to_numpy(float),
        df["atm_iv_lag"].to_numpy(float),
        df["spot_ret"].to_numpy(float),
    ]).astype(np.float32)
    clip_cols = [1, 5, 6, 7, 8, 9, 10]
    mat[:, clip_cols] = np.clip(mat[:, clip_cols], EXT_BOX_MIN[clip_cols], EXT_BOX_MAX[clip_cols])
    return mat


def train_hybrid_pinn_mkt_month(train_df, max_epochs=35, batch_size=4096,
                                n_pde=256, n_payoff=128, n_bc=64,
                                lr=3e-3, patience=6, val_frac=0.15,
                                lambda_data=100.0, lambda_payoff=10.0,
                                lambda_bc=1.0, lambda_pde=0.05,
                                weight_decay=1e-5, seed=0, device=None):
    """Train the 11-input Hybrid PINN (+ atm_iv_lag, spot_ret) FROM SCRATCH on one month."""
    _set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    u_dates = np.sort(train_df["date"].unique())
    n_val_dates = max(1, int(round(len(u_dates) * val_frac)))
    val_dates = set(u_dates[-n_val_dates:])
    val_mask = train_df["date"].isin(val_dates).to_numpy()
    tr_df = train_df.iloc[np.where(~val_mask)[0]]
    va_df = train_df.iloc[np.where(val_mask)[0]]

    def _to_tensors(sub):
        X = torch.tensor(_heston_mkt_input_matrix(sub), dtype=torch.float32, device=device)
        S = torch.tensor(sub["S"].to_numpy(float), dtype=torch.float32, device=device)
        K = torch.tensor(sub["strike"].to_numpy(float), dtype=torch.float32, device=device)
        r = torch.tensor(sub["r"].to_numpy(float), dtype=torch.float32, device=device)
        q = torch.tensor(sub["q"].to_numpy(float), dtype=torch.float32, device=device)
        T = torch.tensor(sub["T"].to_numpy(float), dtype=torch.float32, device=device)
        is_c = torch.tensor((sub["cp_flag"] == "C").to_numpy(), dtype=torch.bool, device=device)
        mid = torch.tensor(sub["mid"].to_numpy(float), dtype=torch.float32, device=device)
        return X, S, K, r, q, T, is_c, mid

    X_tr, S_tr, K_tr, r_tr, q_tr, T_tr, is_c_tr, mid_tr = _to_tensors(tr_df)
    X_va, S_va, K_va, r_va, q_va, T_va, is_c_va, mid_va = _to_tensors(va_df)

    model = PINNNet(EXT_BOX_MIN, EXT_BOX_MAX).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    n_tr = len(X_tr)
    best_val = float("inf")
    best_state = None
    no_improve = 0
    epochs_run = 0

    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()

            u_hat = model(X_tr[idx])
            c_hat = K_tr[idx] * u_hat
            p_hat = (
                c_hat
                - S_tr[idx] * torch.exp(-q_tr[idx] * T_tr[idx])
                + K_tr[idx] * torch.exp(-r_tr[idx] * T_tr[idx])
            )
            v_hat = torch.where(is_c_tr[idx], c_hat, p_hat)
            loss_data = torch.mean(((v_hat - mid_tr[idx]) / S_REF) ** 2)

            loss_phys, _, _, _ = heston_physics_loss(
                model, n_pde, n_payoff, n_bc, device,
                lambda_payoff=lambda_payoff, lambda_bc=lambda_bc, lambda_pde=lambda_pde,
            )
            loss = lambda_data * loss_data + loss_phys
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        val_loss = _eval_hybrid_val_loss(
            model, X_va, S_va, K_va, r_va, q_va, T_va, is_c_va, mid_va, device
        )
        sched.step(val_loss)
        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, epochs_run


def predict_hybrid_pinn_mkt(model, eval_df, batch_size=16384):
    """Predict dollar prices for the 11-input Hybrid PINN (calls via PINN, puts via parity)."""
    device = next(model.parameters()).device
    X = _heston_mkt_input_matrix(eval_df)
    n = len(X)
    u_preds = np.empty(n, dtype=np.float64)

    model.eval()
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            u_preds[i:i + batch_size] = model(xb).cpu().numpy()

    S = eval_df["S"].to_numpy(float)
    K = eval_df["strike"].to_numpy(float)
    r = eval_df["r"].to_numpy(float)
    q = eval_df["q"].to_numpy(float)
    T = eval_df["T"].to_numpy(float)
    is_call = (eval_df["cp_flag"] == "C").to_numpy()

    call_lo = np.maximum(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    call_hi = S * np.exp(-q * T)
    call = np.clip(K * u_preds, call_lo, call_hi)
    put = _call_to_put_parity(call, S, K, r, q, T)
    return np.where(is_call, call, put)


# =============================================================================
# Plots & LaTeX Export
# =============================================================================

def _format_latex(results, n_quotes, n_days):
    def esc(text):
        return (str(text)
                .replace("\\", r"\textbackslash{}")
                .replace("&", r"\&")
                .replace("%", r"\%")
                .replace("$", r"\$")
                .replace("_", r"\_")
                .replace("–", "--"))

    def fmt(val, nd):
        return "--" if pd.isna(val) else f"{val:.{nd}f}"

    lines = [
        "% Auto-generated by source/ML_models/ablation_heston_features.py",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        (f"\\caption{{Matched-information quote-free benchmark on SPX 2023 "
         f"({n_quotes:,} weekly Wednesday calls and puts across {n_days} days; "
         f"1-day lag: Tuesday close to Wednesday close).}}"),
        r"\label{tab:ablation_matched_info_spx_2023}",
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
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def plot_before_after_and_grid(before_buckets, ablat_buckets, matched_keys):
    """Save (1) symmetric Before vs. After quote-free Winner Map, and (2) matched-info RMSE grid."""
    m_labels = [f"{a:g}–{b:g}" for a, b in zip(MONEYNESS_BINS[:-1], MONEYNESS_BINS[1:])]
    t_labels = [f"{a:g}–{b:g}" for a, b in zip(MATURITY_BINS[:-1], MATURITY_BINS[1:])]
    min_cell_n = 20

    # Symmetric 10-model families (matching colours left vs. right!)
    family_order = [
        ("hist_vol_zm", "hist_vol_zm",     "BS-HV = BS zero-mean hist. vol"),
        ("vix_dec",     "vix_dec",         "BS-VIX = BS VIX"),
        ("heston",      "heston",          "Heston = Heston FFT (5 Tue knobs)"),
        ("rf",          "rf_heston",       "RF / RF+ = Random Forest"),
        ("gbm",         "gbm_heston",      "GBM / GBM+ = Gradient Boosted Trees"),
        ("nn",          "mlp_heston",      "MLP / MLP+ = Neural Network (MLP)"),
        ("lstm",        "lstm_heston",     "LSTM / LSTM+ = LSTM Neural Network"),
        ("gan",         "gan_heston",      "GAN / GAN+ = GAN (Gen.–Assessor)"),
        ("pinn_pure",   "pinn_pure",       "PINN-Pure = Heston PINN (pure physics)"),
        ("pinn_hybrid", "pinn_hybrid_mkt", "PINN-Hyb / + = Heston PINN (hybrid)"),
    ]
    key_to_fam = {}
    for idx, (k_bef, k_aft, _) in enumerate(family_order):
        key_to_fam[k_bef] = idx
        key_to_fam[k_aft] = idx

    cmap = ListedColormap([MATCHED_COLOURS[k_bef] for k_bef, _, _ in family_order])
    n_grid = before_buckets.pivot(index="maturity_bin", columns="moneyness_bin", values="n_options").reindex(
        index=t_labels, columns=m_labels
    )

    # --- Figure 1: Symmetric Before vs. After Quote-Free Winner Map ---
    fig, axes = plt.subplots(1, 2, figsize=(19.0, 7.5), constrained_layout=True)
    panels = [
        (before_buckets, "best_no_lagged_iv", "best_rmse_no_lagged_iv",
         "Before: Separate Inputs (ML: 1m ATM IV + ret | Heston/PINN: 5 knobs)"),
        (ablat_buckets, "best_matched_qf", "best_rmse_matched_qf",
         "After: Strict Matched Quote-Free Info (All ML & Hybrid PINN get 5 knobs + ATM IV + ret)"),
    ]

    for ax, (bdf, win_col, rmse_col, title) in zip(axes, panels):
        win_grid = bdf.pivot(index="maturity_bin", columns="moneyness_bin", values=win_col).reindex(
            index=t_labels, columns=m_labels
        )
        rmse_grid = bdf.pivot(index="maturity_bin", columns="moneyness_bin", values=rmse_col).reindex(
            index=t_labels, columns=m_labels
        )

        idx_mat = np.full((len(t_labels), len(m_labels)), np.nan)
        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                nv = n_grid.iloc[i, j]
                wm = win_grid.iloc[i, j]
                if pd.notna(nv) and nv >= min_cell_n and wm in key_to_fam:
                    idx_mat[i, j] = key_to_fam[wm]

        cmap_copy = cmap.copy()
        cmap_copy.set_bad(color="#eeeeee")
        ax.imshow(np.ma.masked_invalid(idx_mat), cmap=cmap_copy,
                  vmin=-0.5, vmax=len(family_order) - 0.5, aspect="auto")

        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                nv = n_grid.iloc[i, j]
                wm = win_grid.iloc[i, j]
                rv = rmse_grid.iloc[i, j]
                if pd.notna(nv) and nv >= min_cell_n and wm in ABLATION_SHORT:
                    txt = f"{ABLATION_SHORT[wm]}\n${rv:.2f}\n(n={int(nv):,})"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6.9,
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

    handles = [Patch(color=MATCHED_COLOURS[k_bef], label=lbl) for k_bef, _, lbl in family_order]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=8.3)
    fig.suptitle("Strict Matched-Information Quote-Free Benchmark on SPX 2023 (1-Day Lag): Before vs. After",
                 fontweight="bold", fontsize=12)

    os.makedirs("figures", exist_ok=True)
    out_win = os.path.join("figures", "heatmap_ablation_heston_features_spx_2023.png")
    fig.savefig(out_win, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Before/After Heatmap: {out_win}")

    # --- Figure 2: Per-model RMSE grid for the matched-info models + Heston + PINN-Pure ---
    grid_models = ["heston", "pinn_pure"] + [k for k in matched_keys if k in ablat_buckets.columns.str.replace("rmse_", "", regex=False)]
    # Preserve exact display order
    ordered_grid = [m for m in ["heston", "pinn_pure", "gbm_surf", "rf_heston", "gbm_heston",
                                "mlp_heston", "lstm_heston", "gan_heston", "pinn_hybrid_mkt"]
                    if f"rmse_{m}" in ablat_buckets.columns]
    ncols = 3
    nrows = int(np.ceil(len(ordered_grid) / ncols))
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.1 * nrows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes2).ravel()

    grids, all_vals = {}, []
    for m in ordered_grid:
        g = ablat_buckets.pivot(index="maturity_bin", columns="moneyness_bin", values=f"rmse_{m}").reindex(
            index=t_labels, columns=m_labels
        ).to_numpy(float)
        g[n_grid.to_numpy(float) < min_cell_n] = np.nan
        grids[m] = g
        valid = g[np.isfinite(g) & (g > 0)]
        if len(valid):
            all_vals.append(valid)

    flat_vals = np.concatenate(all_vals) if all_vals else np.array([1.0, 50.0])
    norm_scale = LogNorm(
        vmin=max(0.5, float(np.percentile(flat_vals, 2))),
        vmax=max(float(np.percentile(flat_vals, 98)), 2.0),
    )

    im = None
    for ax, m in zip(axes_flat, ordered_grid):
        g = grids[m]
        im = ax.imshow(np.ma.masked_invalid(g), cmap="viridis_r", norm=norm_scale, aspect="auto")
        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                if np.isfinite(g[i, j]):
                    txt_col = "white" if norm_scale(g[i, j]) > 0.55 else "black"
                    ax.text(j, i, f"{g[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color=txt_col)
        ax.set_xticks(range(len(m_labels)))
        ax.set_xticklabels(m_labels, rotation=35, ha="right", fontsize=7.2)
        ax.set_yticks(range(len(t_labels)))
        ax.set_yticklabels(t_labels, fontsize=7.2)
        ax.set_title(ABLATION_SHORT.get(m, m), fontweight="bold")
        ax.set_xlabel("K / S", fontsize=8)
        ax.set_ylabel("Days", fontsize=8)

    for ax in axes_flat[len(ordered_grid):]:
        ax.axis("off")
    if im is not None:
        cbar = fig2.colorbar(im, ax=axes_flat.tolist(), shrink=0.85, pad=0.02)
        cbar.set_label("RMSE ($ per option, log scale)")
    fig2.suptitle("Matched-Information Quote-Free RMSE ($) by Moneyness × Maturity (SPX 2023)",
                  fontweight="bold", fontsize=12)
    out_grid = os.path.join("figures", "heatmap_ablation_rmse_grid_spx_2023.png")
    fig2.savefig(out_grid, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved Matched RMSE Grid   : {out_grid}")


def main():
    parser = argparse.ArgumentParser(
        description="Strict matched-information quote-free benchmark across ALL ML models and Hybrid PINN."
    )
    parser.add_argument("--smoke-test", action="store_true",
                        help="Quick ~40 s check (tiny trees / 2 epochs) to verify everything runs cleanly.")
    parser.add_argument("--pinn-epochs", type=int, default=35,
                        help="Max epochs/month for Hybrid PINN+Mkt (default 35, matching v2 PINN).")
    args = parser.parse_args()

    nn_epochs = 2 if args.smoke_test else NN_MAX_EPOCHS
    pinn_epochs = 2 if args.smoke_test else args.pinn_epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    if args.smoke_test:
        print("*** SMOKE TEST MODE (tiny trees / 2 epochs) — NOT thesis results! ***")
    print("STRICT MATCHED-INFORMATION QUOTE-FREE BENCHMARK (SPX 2023, 1-day lag, zero iv_lag)")
    print(f"Device: {device} | NN max epochs/mo: {nn_epochs} | PINN max epochs/mo: {pinn_epochs}")
    print("=" * 88)

    # 1) Load exact Round 2 cached dataset (702,009 quotes across 44 Wednesdays)
    df_eval, feat_df, unquoted_df, heston_params, prev_day, months, heston_calib_s = load_round2_spx_data()
    prev_cache = f"source/data/cache_prev_day_chains_{SPX}_{START}_{END}.pkl"
    prev_chains = pd.read_pickle(prev_cache)
    tue_stats = _compute_tuesday_surface_stats(prev_chains)

    feat_df = _attach_surface_features(feat_df, tue_stats, prev_day, ensure_base_cols=False)
    unquoted_df = _attach_surface_features(unquoted_df, tue_stats, prev_day, ensure_base_cols=True)

    ts_df = pd.DataFrame(tue_stats).T
    print(f"Tuesday term_slope_lag (6m - 1m ATM IV): [{ts_df['term_slope_lag'].min():.4f}, {ts_df['term_slope_lag'].max():.4f}]")
    print(f"Tuesday skew_lag (OTM put - OTM call)  : [{ts_df['skew_lag'].min():.4f}, {ts_df['skew_lag'].max():.4f}]")

    matched_cols = list(QUOTE_FREE_FEATURES) + HESTON_KNOB_COLS
    surf_cols = list(QUOTE_FREE_FEATURES) + SURFACE_STAT_COLS

    specs = [
        ("gbm_surf",        "gbm",  surf_cols),
        ("rf_heston",       "rf",   matched_cols),
        ("gbm_heston",      "gbm",  matched_cols),
        ("mlp_heston",      "nn",   matched_cols),
        ("lstm_heston",     "lstm", matched_cols),
        ("gan_heston",      "gan",  matched_cols),
        ("pinn_hybrid_mkt", "pinn", None),
    ]

    new_keys = [k for k, _, _ in specs]
    train_times = {k: 0.0 for k in new_keys}
    pred_times = {k: 0.0 for k in new_keys}
    ep_logs = {"mlp_heston": [], "lstm_heston": [], "gan_heston": [], "pinn_hybrid_mkt": []}

    for k in new_keys:
        feat_df[f"price_{k}"] = np.nan
        if not unquoted_df.empty:
            unquoted_df[f"price_{k}"] = np.nan

    # 2) Exact Round 2 expanding monthly walk-forward (10 months, Mar-Dec 2023)
    print("\n--- Running 10-Month Expanding Walk-Forward (All Models) ---")
    for month in months:
        train = feat_df[feat_df["month"] < month]
        test = feat_df[feat_df["month"] == month]
        y_train = target_values(train, "iv_direct")
        w_train = compute_vega_weights(train)
        unq_m = unquoted_df[unquoted_df["month"] == month] if not unquoted_df.empty else pd.DataFrame()

        notes = []
        for k, kind, cols in specs:
            if kind == "rf":
                t0 = time.perf_counter()
                model = (RandomForestRegressor(n_estimators=10, max_depth=10, min_samples_leaf=20,
                                               max_features=0.7, n_jobs=-1, random_state=0)
                         if args.smoke_test else build_fair_rf(random_state=0))
                model.fit(train[cols], y_train, sample_weight=w_train)
                train_times[k] += time.perf_counter() - t0

                t0 = time.perf_counter()
                preds = decode_predictions(test, model.predict(test[cols]), "iv_direct")
                pred_times[k] += time.perf_counter() - t0
                if not unq_m.empty:
                    unquoted_df.loc[unq_m.index, f"price_{k}"] = decode_predictions(
                        unq_m, model.predict(unq_m[cols]), "iv_direct"
                    )
            elif kind == "gbm":
                t0 = time.perf_counter()
                model = (HistGradientBoostingRegressor(max_iter=20, max_leaf_nodes=31, random_state=0)
                         if args.smoke_test else build_fair_gbm(random_state=0))
                model.fit(train[cols], y_train, sample_weight=w_train)
                train_times[k] += time.perf_counter() - t0

                t0 = time.perf_counter()
                preds = decode_predictions(test, model.predict(test[cols]), "iv_direct")
                pred_times[k] += time.perf_counter() - t0
                if not unq_m.empty:
                    unquoted_df.loc[unq_m.index, f"price_{k}"] = decode_predictions(
                        unq_m, model.predict(unq_m[cols]), "iv_direct"
                    )
            elif kind in ("nn", "lstm", "gan"):
                _sync_if_cuda()
                t0 = time.perf_counter()
                bundle = train_nn_model(
                    kind, train,
                    target_method="iv_direct",
                    epochs=nn_epochs,
                    batch_size=NN_BATCH_SIZE,
                    lr=NN_LR,
                    patience=NN_PATIENCE,
                    features=cols,
                    sample_weight=w_train,
                )
                _sync_if_cuda()
                train_times[k] += time.perf_counter() - t0
                ep_logs[k].append(bundle["epochs_run"])

                _sync_if_cuda()
                t0 = time.perf_counter()
                preds = predict_nn_model(bundle, test, history_df=train)
                _sync_if_cuda()
                pred_times[k] += time.perf_counter() - t0
                if not unq_m.empty:
                    unquoted_df.loc[unq_m.index, f"price_{k}"] = predict_nn_model(
                        bundle, unq_m, history_df=train
                    )
            else:
                _sync_if_cuda()
                t0 = time.perf_counter()
                p_model, ep_run = train_hybrid_pinn_mkt_month(
                    train, max_epochs=pinn_epochs, seed=0, device=device,
                )
                _sync_if_cuda()
                train_times[k] += time.perf_counter() - t0
                ep_logs[k].append(ep_run)

                _sync_if_cuda()
                t0 = time.perf_counter()
                preds = predict_hybrid_pinn_mkt(p_model, test)
                _sync_if_cuda()
                pred_times[k] += time.perf_counter() - t0
                if not unq_m.empty:
                    unquoted_df.loc[unq_m.index, f"price_{k}"] = predict_hybrid_pinn_mkt(p_model, unq_m)

            feat_df.loc[test.index, f"price_{k}"] = preds
            m_rmse = float(np.sqrt(np.mean((preds - test["mid"].to_numpy(float)) ** 2)))
            notes.append(f"{ABLATION_SHORT[k]}=${m_rmse:.2f}")

        print(f"  {month} | " + " | ".join(notes))

    # Align predictions onto df_eval (exact 702,009 rows)
    test_mask = feat_df["month"].isin(months)
    for k in new_keys:
        s = pd.Series(feat_df.loc[test_mask, f"price_{k}"].to_numpy(),
                      index=feat_df.loc[test_mask, "_orig_idx"].to_numpy())
        df_eval[f"price_{k}"] = s.reindex(df_eval.index).to_numpy()

    # 3) Overall accuracy & calm-middle breakdown vs Round 2 + v2 PINN baselines
    errs = overall_errors(df_eval, ["heston"] + new_keys, show_all=True)
    base_df = pd.read_csv(PINN_OVERLAY_CSV, index_col="Model", encoding="utf-8")

    mid_mask = (df_eval["strike"] / df_eval["S"]).between(0.90, 1.20) & df_eval["days"].between(7, 365)
    wing_mask = ~mid_mask
    mid_errs = overall_errors(df_eval[mid_mask], ["heston"] + new_keys, show_all=False)["rmse"]
    wing_errs = overall_errors(df_eval[wing_mask], ["heston"] + new_keys, show_all=False)["rmse"]

    new_rows = pd.DataFrame({
        ABLATION_LABELS[k]: {
            "RMSE ($)": errs["rmse"][k],
            "MdAE ($)": errs["mdae"][k],
            "MAPE (%)": errs["mape"][k],
            "Train s":  train_times[k],
            "Pred s":   pred_times[k],
        }
        for k in new_keys
    }).T
    summary_df = pd.concat([base_df, new_rows])
    summary_df.index.name = "Model"

    os.makedirs("source/data", exist_ok=True)
    out_csv = os.path.join("source", "data", "ablation_heston_features_spx_2023.csv")
    out_tex = os.path.join("source", "data", "ablation_heston_features_spx_2023.tex")
    summary_df.to_csv(out_csv, float_format="%.6f")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(_format_latex(summary_df, len(df_eval), df_eval["date"].nunique()))

    print("\n--- Overall Quote-Free SPX 2023 Scoreboard (702,009 quotes) ---")
    print(summary_df.to_string(formatters={
        "RMSE ($)": "{:8.3f}".format,
        "MdAE ($)": "{:8.3f}".format,
        "MAPE (%)": "{:8.2f}".format,
        "Train s":  lambda x: "     n/a" if pd.isna(x) else f"{x:8.2f}",
        "Pred s":   "{:8.3f}".format,
    }))
    ep_str = ", ".join(
        f"{ABLATION_SHORT[k]}: mean {np.mean(v):.1f} ep [{min(v)}-{max(v)}]"
        for k, v in ep_logs.items() if v
    )
    print(f"Early-stopping convergence: {ep_str}")

    print(f"\n--- Calm Middle (K/S in [0.90, 1.20], 7-365d; n={int(mid_mask.sum()):,}) vs Wings (n={int(wing_mask.sum()):,}) ---")
    for m in ["heston"] + new_keys:
        lbl = "Heston FFT (1-day calib)" if m == "heston" else ABLATION_LABELS[m]
        print(f"  {lbl:48s} | Middle=${mid_errs[m]:6.3f} | Wings=${wing_errs[m]:6.3f}")

    # 4) Exact 64-cell MONEYNESS_BINS x MATURITY_BINS overlay & symmetric matched-info winner map
    before_buckets = pd.read_csv(PINN_BUCKETS_CSV, encoding="utf-8")
    work = df_eval.copy()
    work["moneyness"] = work["strike"] / work["S"]
    work["moneyness_bin"] = pd.cut(work["moneyness"], MONEYNESS_BINS)
    work["maturity_bin"] = pd.cut(work["days"], MATURITY_BINS)

    rows = []
    for (m_bin, t_bin), g in work.groupby(["moneyness_bin", "maturity_bin"], observed=False):
        rec = {
            "moneyness_bin": _bucket_label(m_bin),
            "maturity_bin": _bucket_label(t_bin),
        }
        for k in new_keys:
            rec[f"rmse_{k}"] = float(np.sqrt(np.mean((g[f"price_{k}"] - g["mid"]) ** 2))) if len(g) > 0 else np.nan
        rows.append(rec)

    ablat_buckets = before_buckets.merge(pd.DataFrame(rows), on=["moneyness_bin", "maturity_bin"], how="left")

    # Strict 10-model matched-information quote-free comparison (symmetric with Before panel!)
    matched_qf_models = [
        "hist_vol_zm", "vix_dec", "heston", "pinn_pure",
        "rf_heston", "gbm_heston", "mlp_heston", "lstm_heston", "gan_heston", "pinn_hybrid_mkt",
    ]
    best_m, best_rmse_m = [], []
    for _, row in ablat_buckets.iterrows():
        valid = {m: row[f"rmse_{m}"] for m in matched_qf_models if pd.notna(row[f"rmse_{m}"])}
        if valid:
            bm = min(valid, key=valid.get)
            best_m.append(bm)
            best_rmse_m.append(valid[bm])
        else:
            best_m.append("")
            best_rmse_m.append(np.nan)
    ablat_buckets["best_matched_qf"] = best_m
    ablat_buckets["best_rmse_matched_qf"] = best_rmse_m

    out_buckets = os.path.join("source", "data", "ablation_heston_features_spx_2023_buckets.csv")
    ablat_buckets.to_csv(out_buckets, index=False, float_format="%.6f")

    print("\n--- Quote-Free Cell Wins (out of 64 Moneyness x Maturity cells) ---")
    print("  BEFORE (Separate inputs):", before_buckets["best_no_lagged_iv"].value_counts().to_dict())
    print("  AFTER  (Matched info)   :", ablat_buckets["best_matched_qf"].value_counts().to_dict())
    print(f"Saved Summary CSV : {out_csv}")
    print(f"Saved Summary LaTeX: {out_tex}")
    print(f"Saved Buckets CSV : {out_buckets}")

    plot_before_after_and_grid(before_buckets, ablat_buckets, new_keys)

    # 5) Supplemental check on the 30,895 unquoted-on-Tuesday quotes (where BS-Lag is NaN)
    if not unquoted_df.empty:
        valid_u = unquoted_df.dropna(subset=["price_heston"] + [f"price_{k}" for k in new_keys])
        u_errs = overall_errors(valid_u, ["heston"] + new_keys, show_all=True)
        u_df = pd.DataFrame({
            "Model": ["Heston FFT (1-day calib)"] + [ABLATION_LABELS[k] for k in new_keys],
            "N quotes": [len(valid_u)] * (1 + len(new_keys)),
            "RMSE ($)": [u_errs["rmse"][m] for m in ["heston"] + new_keys],
            "MdAE ($)": [u_errs["mdae"][m] for m in ["heston"] + new_keys],
            "MAPE (%)": [u_errs["mape"][m] for m in ["heston"] + new_keys],
        })
        out_unq = os.path.join("source", "data", "ablation_heston_features_unquoted_tuesday.csv")
        u_df.to_csv(out_unq, index=False, float_format="%.6f")
        print(f"\nSupplemental — Unquoted on Tuesday (BS-Lag is NaN, n={len(valid_u):,}):")
        print(u_df.to_string(index=False))
        print(f"Saved Unquoted CSV: {out_unq}")


if __name__ == "__main__":
    main()
