"""Cross-Sector 2023 Option Pricing Benchmark: 11 SPDR Sector ETFs + SPX.

Fair, matched-information quote-free comparison across ALL 11 US equity sectors
(XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV, XLY) plus SPX (loaded directly
from our verified matched-info SPX 2023 benchmark — zero recomputation).

Design (100% consistent with error_by_sector.py, Round 2, and Ch. 6):
  - 1-trading-day lag (Tuesday close -> Wednesday close) across 2023 Wednesdays.
  - Expanding monthly walk-forward (Jan–Feb warm-up, 10 test months Mar–Dec 2023).
  - American sector ETFs: q = 0 and dividend-free filter (keep only options with no
    ex-dividend date before expiry), matching error_by_sector.py exactly.
  - Strict matched-information quote-free inputs (zero option-specific iv_lag):
      * RF+, GBM+, MLP+, LSTM+, GAN+: base 8 quote-free features + 5 Tuesday Heston knobs
      * PINN-Hyb+: 9 Heston inputs + atm_iv_lag + spot_ret (scale-invariant S_ref = median(S))
      * PINN-Pure: loads saved v2 Pure-Physics Heston PINN checkpoint (ZERO retraining!)
      * Classical baselines: BS-Hist, BS-VIX, Heston FFT (Tue calib), and BS-Lag (reference)

Outputs (thesis-ready):
  1) figures/heatmap_sector_vs_model_2023.png     — Sector x Model matrix (normalised bps + $ + winner star)
  2) figures/dotplot_sector_relative_rmse_2023.png — Horizontal dot plot (Relative RMSE vs Heston = 1.0)
  3) source/data/sector_benchmark_2023_rmse.csv    — Dollar RMSE + sector stats
  4) source/data/sector_benchmark_2023_bps.csv     — Normalised bps of spot + quote-free winner
  5) source/data/sector_benchmark_2023_summary.tex — Clean LaTeX table for Chapter 7

All WRDS downloads, Heston calibrations, and per-sector model results are cached under
source/data/cache_* (gitignored), so interrupting or re-plotting never loses work.

Run from the repo root:
    python source/ML_models/sector_benchmark_2023.py --smoke-test           # ~1-2 min (2 ETFs, tiny)
    python source/ML_models/sector_benchmark_2023.py --fast                 # ~15-20 min (core 8 models)
    python source/ML_models/sector_benchmark_2023.py                        # ~25-35 min (ALL 11 models)
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

if "source" not in sys.path:
    sys.path.append("source")  # run from repo root

from classical_models.Heston.heston import calibrate_heston_by_date, heston_price_chain
from classical_models.comparing_models.compare_funcs import (
    SPX, cached, load_ex_dividend_dates, drop_options_over_dividends,
    _load_returns, _load_weekly_chains, _add_black_scholes_vols,
    _add_black_scholes_prices, _previous_trading_day, _load_previous_day_chains,
)
from data_importing.data_import import get_vix
from error_overall_all import (
    QUOTE_FREE_FEATURES, NN_MAX_EPOCHS, NN_BATCH_SIZE, NN_LR, NN_PATIENCE,
    build_fair_gbm, build_fair_rf, compute_vega_weights, engineer_features_prev_day,
)
from ML_models.neural_networks.neural_nets import (
    decode_predictions, predict_nn_model, target_values, train_nn_model,
)
from ML_models.pinn import (
    START, END, HESTON_BOX_MIN, HESTON_BOX_MAX, PINNNet,
    _set_seed, _attach_tuesday_heston_params, _call_to_put_parity,
    heston_physics_loss, predict_heston_pinn,
)

SECTOR_ETFS = [
    (110007, "XLB",  "Materials"),
    (213084, "XLC",  "Comm. Services"),
    (110011, "XLE",  "Energy"),
    (110012, "XLF",  "Financials"),
    (110013, "XLI",  "Industrials"),
    (110014, "XLK",  "Technology"),
    (110009, "XLP",  "Cons. Staples"),
    (208181, "XLRE", "Real Estate"),
    (110015, "XLU",  "Utilities"),
    (110008, "XLV",  "Health Care"),
    (110010, "XLY",  "Cons. Discret."),
]

HESTON_KNOB_COLS = ["v0_prev", "kappa_prev", "theta_prev", "xi_prev", "rho_prev"]

# Wider atm_iv_lag & spot_ret box so volatile sector ETFs (e.g. XLE, XLK) never clip
SECTOR_EXT_MIN = np.append(HESTON_BOX_MIN, np.array([0.05, -0.12], dtype=np.float32))
SECTOR_EXT_MAX = np.append(HESTON_BOX_MAX, np.array([0.80,  0.12], dtype=np.float32))

PURE_PINN_CKPT = os.path.join("source", "ML_models", "saved", "pinn_heston_pure.pt")
SPX_ABLATION_CSV = os.path.join("source", "data", "ablation_heston_features_spx_2023.csv")
SPX_WEEKLY_CSV = os.path.join("source", "data", "spx_2023_weekly_rmse_timeseries.csv")

RESULTS_CACHE = os.path.join("source", "data", "cache_sector_benchmark_2023_results.pkl")
OUT_RMSE_CSV = os.path.join("source", "data", "sector_benchmark_2023_rmse.csv")
OUT_BPS_CSV = os.path.join("source", "data", "sector_benchmark_2023_bps.csv")
OUT_LATEX = os.path.join("source", "data", "sector_benchmark_2023_summary.tex")
FIG_HEATMAP = os.path.join("figures", "heatmap_sector_vs_model_2023.png")
FIG_DOTPLOT = os.path.join("figures", "dotplot_sector_relative_rmse_2023.png")

ALL_MODELS = [
    ("hist_vol_zm",     "BS-Hist"),
    ("vix_dec",         "BS-VIX"),
    ("heston",          "Heston"),
    ("rf_heston",       "RF+"),
    ("gbm_heston",      "GBM+"),
    ("mlp_heston",      "MLP+"),
    ("lstm_heston",     "LSTM+"),
    ("gan_heston",      "GAN+"),
    ("pinn_pure",       "PINN-Pure"),
    ("pinn_hybrid_mkt", "PINN-Hyb+"),
    ("lagged_iv",       "BS-Lag"),
]
FAST_MODELS = [
    ("hist_vol_zm",     "BS-Hist"),
    ("vix_dec",         "BS-VIX"),
    ("heston",          "Heston"),
    ("rf_heston",       "RF+"),
    ("gbm_heston",      "GBM+"),
    ("pinn_pure",       "PINN-Pure"),
    ("pinn_hybrid_mkt", "PINN-Hyb+"),
    ("lagged_iv",       "BS-Lag"),
]


def _rmse(pred, mid):
    err = np.asarray(pred, dtype=float) - np.asarray(mid, dtype=float)
    return float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan


def _mdae(pred, mid):
    err = np.abs(np.asarray(pred, dtype=float) - np.asarray(mid, dtype=float))
    return float(np.median(err)) if len(err) else np.nan


# =============================================================================
# Scale-Invariant Hybrid PINN (works identically on $34 XLF, $170 XLK, $4500 SPX)
# =============================================================================

def _sector_pinn_inputs(df):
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
    mat[:, clip_cols] = np.clip(mat[:, clip_cols], SECTOR_EXT_MIN[clip_cols], SECTOR_EXT_MAX[clip_cols])
    return mat


def _eval_val_loss_scaled(model, X_va, S_va, K_va, r_va, q_va, T_va, is_c_va, mid_va, s_ref):
    model.eval()
    with torch.no_grad():
        u = model(X_va)
        c = K_va * u
        p = c - S_va * torch.exp(-q_va * T_va) + K_va * torch.exp(-r_va * T_va)
        v = torch.where(is_c_va, c, p)
        return float(torch.mean(((v - mid_va) / s_ref) ** 2).item())


def train_sector_hybrid_pinn_month(train_df, max_epochs=35, n_pde=128, n_payoff=64, n_bc=32,
                                   lr=3e-3, patience=6, val_frac=0.15,
                                   lambda_data=100.0, lambda_payoff=10.0,
                                   lambda_bc=1.0, lambda_pde=0.05,
                                   weight_decay=1e-5, seed=0, device=None):
    """Train scale-invariant 11-input Hybrid PINN from scratch on one ETF's expanding window."""
    _set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Scale dollar residuals by median spot price so data loss matches dimensionless PDE loss
    s_ref = float(train_df["S"].median())

    u_dates = np.sort(train_df["date"].unique())
    n_val_dates = max(1, int(round(len(u_dates) * val_frac)))
    val_dates = set(u_dates[-n_val_dates:])
    val_mask = train_df["date"].isin(val_dates).to_numpy()
    tr_df = train_df.iloc[np.where(~val_mask)[0]]
    va_df = train_df.iloc[np.where(val_mask)[0]]
    if len(tr_df) < 32:
        tr_df = train_df
        va_df = train_df

    def _to_tensors(sub):
        X = torch.tensor(_sector_pinn_inputs(sub), dtype=torch.float32, device=device)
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

    model = PINNNet(SECTOR_EXT_MIN, SECTOR_EXT_MAX).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    n_tr = len(X_tr)
    batch_size = min(1024, max(128, n_tr // 12))
    best_val = float("inf")
    best_state = None
    no_improve = 0

    for _ in range(1, max_epochs + 1):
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
            loss_data = torch.mean(((v_hat - mid_tr[idx]) / s_ref) ** 2)

            loss_phys, _, _, _ = heston_physics_loss(
                model, n_pde, n_payoff, n_bc, device,
                lambda_payoff=lambda_payoff, lambda_bc=lambda_bc, lambda_pde=lambda_pde,
            )
            loss = lambda_data * loss_data + loss_phys
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        val_loss = _eval_val_loss_scaled(
            model, X_va, S_va, K_va, r_va, q_va, T_va, is_c_va, mid_va, s_ref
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
    return model


def predict_sector_hybrid_pinn(model, eval_df, batch_size=16384):
    device = next(model.parameters()).device
    X = _sector_pinn_inputs(eval_df)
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
# Data Loader & Evaluator for One Sector ETF (American, q = 0, dividend-free)
# =============================================================================

def load_sector_etf_2023(username, secid, vix_df):
    """Load & cache one American Sector ETF for 2023 (dividend-free, q=0, 1-day lag)."""
    classical = ["hist_vol_zm", "vix_dec", "lagged_iv", "heston"]

    rtn = cached(
        f"source/data/cache_returns_{secid}_{START}_{END}.pkl",
        lambda: _load_returns(username, secid, START, END),
    )
    ex_dates = load_ex_dividend_dates(username, secid, START, END)
    df = _load_weekly_chains(username, secid, START, END, rtn.index, use_dividends=False)
    df = drop_options_over_dividends(df, ex_dates)
    df["q"] = 0.0
    df["vix_dec"] = df["date"].map(vix_df["vix_dec"])

    other_classical = [m for m in classical if m != "vix_dec"]
    df = _add_black_scholes_vols(df, rtn, username, secid, START, END, other_classical)
    df = _add_black_scholes_prices(df, classical)

    prev_day = _previous_trading_day(rtn)
    prev_chains = _load_previous_day_chains(df, rtn, username, secid, START, END)
    prev_chains_clean = drop_options_over_dividends(prev_chains.assign(q=0.0), ex_dates)

    # Cache Tuesday Heston calibration parameters per ETF
    heston_params = cached(
        f"source/data/cache_heston_params_{secid}_{START}_{END}.pkl",
        lambda: calibrate_heston_by_date(prev_chains_clean),
    )
    pricing_dates = df["date"].unique()
    params_by_date = {d: heston_params[prev_day[d]] for d in pricing_dates if prev_day[d] in heston_params}
    df["price_heston"] = heston_price_chain(df, params_by_date)

    # Exact matched quote filter
    df = df.dropna(subset=[f"price_{m}" for m in classical]).copy()
    feat_df = engineer_features_prev_day(df.assign(_orig_idx=df.index), prev_chains_clean, prev_day)
    feat_df = _attach_tuesday_heston_params(feat_df, heston_params, prev_day)
    feat_df = feat_df.dropna(subset=HESTON_KNOB_COLS).reset_index(drop=True)
    feat_df["month"] = feat_df["date"].dt.to_period("M")

    all_months = sorted(feat_df["month"].unique())
    months = [m for m in all_months if m >= pd.Period("2023-03", freq="M")]
    test_mask = feat_df["month"].isin(months)
    eval_idx = feat_df.loc[test_mask, "_orig_idx"].to_numpy()
    df_eval = _attach_tuesday_heston_params(df.loc[eval_idx].copy(), heston_params, prev_day)

    return df_eval, feat_df, months


def evaluate_one_sector(secid, ticker, name, username, vix_df, pure_model, args, device):
    """Run all selected models on one Sector ETF with expanding monthly walk-forward."""
    t_start = time.perf_counter()
    print(f"\n================ {ticker} ({name}, secid={secid}) ================")
    df_eval, feat_df, months = load_sector_etf_2023(username, secid, vix_df)

    matched_cols = QUOTE_FREE_FEATURES + HESTON_KNOB_COLS
    model_specs = [
        ("rf_heston",       "rf"),
        ("gbm_heston",      "gbm"),
        ("pinn_hybrid_mkt", "pinn"),
    ]
    if not args.fast:
        model_specs = [
            ("rf_heston",       "rf"),
            ("gbm_heston",      "gbm"),
            ("mlp_heston",      "nn"),
            ("lstm_heston",     "lstm"),
            ("gan_heston",      "gan"),
            ("pinn_hybrid_mkt", "pinn"),
        ]

    # 1) Pure-Physics PINN (zero retraining! Dimensionless V/K works on any share price)
    df_eval["price_pinn_pure"] = predict_heston_pinn(pure_model, df_eval)

    # 2) Expanding monthly walk-forward (Mar–Dec 2023)
    nn_epochs = 2 if args.smoke_test else NN_MAX_EPOCHS
    pinn_epochs = 2 if args.smoke_test else 35
    for k, _ in model_specs:
        feat_df[f"price_{k}"] = np.nan

    for month in months:
        train = feat_df[feat_df["month"] < month]
        test = feat_df[feat_df["month"] == month]
        if len(train) < 100 or len(test) == 0:
            continue
        t_mo = time.perf_counter()
        y_train = target_values(train, "iv_direct")
        w_train = compute_vega_weights(train)
        nn_bs = min(NN_BATCH_SIZE, max(128, len(train) // 16))

        for k, kind in model_specs:
            if kind == "rf":
                model = (RandomForestRegressor(n_estimators=10, max_depth=10, min_samples_leaf=10,
                                               max_features=0.7, n_jobs=-1, random_state=0)
                         if args.smoke_test else build_fair_rf(random_state=0))
                model.fit(train[matched_cols], y_train, sample_weight=w_train)
                preds = decode_predictions(test, model.predict(test[matched_cols]), "iv_direct")
            elif kind == "gbm":
                model = (HistGradientBoostingRegressor(max_iter=20, max_leaf_nodes=31, random_state=0)
                         if args.smoke_test else build_fair_gbm(random_state=0))
                model.fit(train[matched_cols], y_train, sample_weight=w_train)
                preds = decode_predictions(test, model.predict(test[matched_cols]), "iv_direct")
            elif kind in ("nn", "lstm", "gan"):
                bundle = train_nn_model(
                    kind, train,
                    target_method="iv_direct",
                    epochs=nn_epochs,
                    batch_size=nn_bs,
                    lr=NN_LR,
                    patience=NN_PATIENCE,
                    features=matched_cols,
                    sample_weight=w_train,
                )
                preds = predict_nn_model(bundle, test, history_df=train)
            else:
                p_model = train_sector_hybrid_pinn_month(
                    train, max_epochs=pinn_epochs, seed=0, device=device,
                )
                preds = predict_sector_hybrid_pinn(p_model, test)
            feat_df.loc[test.index, f"price_{k}"] = preds
        print(f"  [{ticker}] {month} done (train={len(train):,}, test={len(test):,}, {time.perf_counter() - t_mo:.1f}s)",
              flush=True)

    # Align ML & PINN predictions onto df_eval (drop any month skipped if train < 100)
    test_rows = feat_df[feat_df["month"].isin(months)].set_index("_orig_idx")
    for k, _ in model_specs:
        df_eval[f"price_{k}"] = test_rows.loc[df_eval.index, f"price_{k}"].to_numpy()

    valid_cols = [f"price_{k}" for k, _ in model_specs] + ["price_heston", "price_lagged_iv", "price_pinn_pure"]
    df_eval = df_eval.dropna(subset=valid_cols).copy()

    # Summary stats
    mean_spot = float(df_eval["S"].mean())
    avg_iv_pct = float(df_eval["impl_volatility"].median() * 100.0)
    n_quotes = int(len(df_eval))
    n_days = int(df_eval["date"].nunique())

    row = {
        "ticker": ticker,
        "sector": name,
        "secid": secid,
        "n_quotes": n_quotes,
        "n_days": n_days,
        "mean_spot": mean_spot,
        "avg_iv_pct": avg_iv_pct,
    }
    model_list = FAST_MODELS if args.fast else ALL_MODELS
    for k, _ in model_list:
        row[f"rmse_{k}"] = _rmse(df_eval[f"price_{k}"], df_eval["mid"])
        row[f"mdae_{k}"] = _mdae(df_eval[f"price_{k}"], df_eval["mid"])

    dt = time.perf_counter() - t_start
    qf_keys = [k for k, _ in model_list if k != "lagged_iv"]
    best_qf = min(qf_keys, key=lambda k: row[f"rmse_{k}"])
    best_bps = 10000.0 * row[f"rmse_{best_qf}"] / mean_spot
    hest_bps = 10000.0 * row["rmse_heston"] / mean_spot
    print(f"  Done {ticker}: n={n_quotes:,} quotes ({n_days} wks) | spot=${mean_spot:.2f} | "
          f"med IV={avg_iv_pct:.1f}% | Heston=${row['rmse_heston']:.3f} ({hest_bps:.1f} bps) | "
          f"Best QF={best_qf} ${row[f'rmse_{best_qf}']:.3f} ({best_bps:.1f} bps) | "
          f"BS-Lag=${row['rmse_lagged_iv']:.3f} | {dt:.1f}s")
    return row


def load_spx_row(args):
    """Build the verified SPX 2023 row directly from our saved matched-info CSV."""
    if not os.path.exists(SPX_ABLATION_CSV):
        return None
    ab = pd.read_csv(SPX_ABLATION_CSV).set_index("Model")
    mean_spot = 4315.0
    avg_iv_pct = 15.8
    if os.path.exists(SPX_WEEKLY_CSV):
        wk = pd.read_csv(SPX_WEEKLY_CSV)
        mean_spot = float(wk["spot"].mean())
        avg_iv_pct = float(wk["vix_pct"].median())

    csv_map = {
        "hist_vol_zm":     "Black–Scholes zero-mean historical vol",
        "vix_dec":         "Black–Scholes VIX",
        "heston":          "Heston (calibrated on previous day)",
        "rf_heston":       "Random Forest (matched info: +5 Heston knobs)",
        "gbm_heston":      "GBM (matched info: +5 Heston knobs)",
        "mlp_heston":      "MLP (matched info: +5 Heston knobs)",
        "lstm_heston":     "LSTM (matched info: +5 Heston knobs)",
        "gan_heston":      "GAN (matched info: +5 Heston knobs)",
        "pinn_pure":       "Heston PINN (pure physics)",
        "pinn_hybrid_mkt": "Heston PINN hybrid (matched info: +atm_iv, ret)",
        "lagged_iv":       "Black–Scholes lagged IV (previous day's implied vol)",
    }
    row = {
        "ticker": "SPX",
        "sector": "S&P 500 Index",
        "secid": SPX,
        "n_quotes": 702009,
        "n_days": 44,
        "mean_spot": mean_spot,
        "avg_iv_pct": avg_iv_pct,
    }
    model_list = FAST_MODELS if args.fast else ALL_MODELS
    for k, _ in model_list:
        lbl = csv_map[k]
        row[f"rmse_{k}"] = float(ab.loc[lbl, "RMSE ($)"])
        row[f"mdae_{k}"] = float(ab.loc[lbl, "MdAE ($)"])
    return row


# =============================================================================
# Visualisations & LaTeX Export
# =============================================================================

def plot_sector_heatmap(df_res, model_list, save_path):
    """Sector x Model Heatmap: colour = Relative RMSE vs Heston; text = bps of spot + $ + ★."""
    # Sort ETFs from calmest (lowest median IV) to most volatile, with SPX separated at bottom
    etfs = df_res[df_res["ticker"] != "SPX"].sort_values("avg_iv_pct", ascending=True)
    spx = df_res[df_res["ticker"] == "SPX"]
    ordered = pd.concat([etfs, spx], ignore_index=True)

    keys = [k for k, _ in model_list]
    short_names = [s for _, s in model_list]
    qf_keys = [k for k in keys if k != "lagged_iv"]
    n_rows, n_cols = len(ordered), len(keys)

    rel_mat = np.zeros((n_rows, n_cols), dtype=float)
    bps_mat = np.zeros((n_rows, n_cols), dtype=float)
    usd_mat = np.zeros((n_rows, n_cols), dtype=float)
    best_qf_idx = []

    for r_i, (_, row) in enumerate(ordered.iterrows()):
        h_rmse = float(row["rmse_heston"])
        spot = float(row["mean_spot"])
        qf_vals = [float(row[f"rmse_{k}"]) for k in qf_keys]
        best_qf_idx.append(int(np.argmin(qf_vals)))
        for c_i, k in enumerate(keys):
            val = float(row[f"rmse_{k}"])
            usd_mat[r_i, c_i] = val
            bps_mat[r_i, c_i] = 10000.0 * val / spot
            rel_mat[r_i, c_i] = val / h_rmse if h_rmse > 0 else np.nan

    fig, ax = plt.subplots(figsize=(max(12.5, 1.15 * n_cols), max(6.8, 0.58 * n_rows + 1.5)))

    # Diverging green (<1.0 = beats Heston) -> white (1.0) -> red (>1.0 = worse than Heston)
    norm = TwoSlopeNorm(vmin=0.45, vcenter=1.0, vmax=2.0)
    im = ax.imshow(np.clip(rel_mat, 0.45, 2.0), cmap="RdYlGn_r", norm=norm, aspect="auto")

    for r_i in range(n_rows):
        is_spx = ordered.loc[r_i, "ticker"] == "SPX"
        for c_i in range(n_cols):
            bps = bps_mat[r_i, c_i]
            usd = usd_mat[r_i, c_i]
            rel = rel_mat[r_i, c_i]
            is_winner = (c_i == best_qf_idx[r_i])
            star = "★ " if is_winner else ""
            usd_str = f"${usd:.2f}" if is_spx else f"${usd:.3f}"
            txt = f"{star}{bps:.1f}\n({usd_str})"
            # High-contrast text against saturated ends
            dark_bg = (rel <= 0.62) or (rel >= 1.65)
            ax.text(
                c_i, r_i, txt,
                ha="center", va="center",
                fontsize=7.8 if is_winner else 7.3,
                fontweight="bold" if is_winner else "normal",
                color="white" if dark_bg else "#111111",
            )
            if is_winner:
                rect = plt.Rectangle((c_i - 0.49, r_i - 0.48), 0.98, 0.96,
                                     fill=False, edgecolor="#111111", linewidth=1.8, zorder=5)
                ax.add_patch(rect)

    # Visual dividers: separate BS-Lag (rightmost col) and SPX (bottom row)
    if "lagged_iv" in keys:
        lag_col = keys.index("lagged_iv")
        ax.axvline(lag_col - 0.5, color="#111111", linestyle="--", linewidth=1.8, zorder=6)
    if not spx.empty:
        ax.axhline(n_rows - 1.5, color="#111111", linestyle="-", linewidth=1.8, zorder=6)

    y_labels = [
        f"{row['ticker']} – {row['sector']}  (IV {row['avg_iv_pct']:.0f}%, n={int(row['n_quotes']):,})"
        for _, row in ordered.iterrows()
    ]
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(y_labels, fontsize=8.8)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(short_names, fontsize=9.2, fontweight="bold")
    ax.xaxis.tick_top()

    ax.set_title(
        "Cross-Sector 2023 Option Pricing Heatmap (11 SPDR ETFs sorted Calm → Volatile, plus SPX)\n"
        "Cell text: RMSE in bps of spot (top) and $ (bottom)  |  ★ = best quote-free model  |  Colour = ratio vs. Heston FFT",
        loc="left", fontweight="bold", fontsize=11, pad=26,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Relative RMSE vs. Heston FFT  (< 1.0 beats Heston)", fontsize=9.2)
    cbar.set_ticks([0.5, 0.75, 1.0, 1.5, 2.0])
    cbar.set_ticklabels(["0.5×", "0.75×", "1.0× (Heston)", "1.5×", "≥ 2.0×"])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Sector x Model Heatmap: {save_path}")


def plot_sector_dotplot(df_res, model_list, save_path):
    """Companion horizontal Cleveland dot plot: Relative RMSE vs Heston (1.0) per sector."""
    etfs = df_res[df_res["ticker"] != "SPX"].sort_values("avg_iv_pct", ascending=True)
    spx = df_res[df_res["ticker"] == "SPX"]
    ordered = pd.concat([etfs, spx], ignore_index=True)

    dot_styles = {
        "lagged_iv":       ("BS-Lag (needs Tue quote)", "#d62728", "D", 6.2),
        "gbm_heston":      ("GBM+ (+5 Heston knobs)",   "#1f77b4", "o", 7.2),
        "rf_heston":       ("RF+ (+5 Heston knobs)",    "#9467bd", "s", 6.5),
        "lstm_heston":     ("LSTM+ (+5 Heston knobs)",  "#e377c2", "^", 6.8),
        "pinn_hybrid_mkt": ("PINN-Hyb+ (matched info)", "#d4a017", "P", 7.6),
        "pinn_pure":       ("PINN-Pure (zero quotes)",  "#17becf", "v", 6.2),
    }
    avail_keys = [k for k, _ in model_list if k in dot_styles]

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    y_pos = np.arange(len(ordered))

    # Horizontal guide lines & Heston = 1.0 benchmark
    for y in y_pos:
        ax.axhline(y, color="#e5e5e5", linewidth=0.9, zorder=1)
    ax.axvline(1.0, color="#2ca02c", linestyle="--", linewidth=2.0, label="Heston FFT (= 1.00 baseline)", zorder=2)

    for k in avail_keys:
        lbl, col, mk, sz = dot_styles[k]
        ratios = ordered[f"rmse_{k}"].to_numpy(float) / ordered["rmse_heston"].to_numpy(float)
        ax.plot(np.clip(ratios, 0.0, 2.2), y_pos, linestyle="none",
                marker=mk, markersize=sz, color=col, markeredgecolor="#222222",
                markeredgewidth=0.5, label=lbl, zorder=4)

    if not spx.empty:
        ax.axhline(len(ordered) - 1.5, color="#444444", linestyle=":", linewidth=1.2)

    y_labels = [f"{r['ticker']} – {r['sector']} (IV {r['avg_iv_pct']:.0f}%)" for _, r in ordered.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(0.15, 2.25)
    ax.set_xlabel("Relative RMSE vs. Heston FFT  (< 1.0 = beats Heston,  > 1.0 = worse than Heston)",
                  fontsize=10.2, fontweight="bold")
    ax.set_title("Cross-Sector Accuracy Margin vs. Heston FFT (11 SPDR Sector ETFs + SPX, 2023)",
                 loc="left", fontweight="bold", fontsize=11.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.6)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Sector Relative Dot Plot: {save_path}")


def save_tables(df_res, model_list):
    """Save dollar RMSE CSV, normalised bps CSV, and clean LaTeX table."""
    etfs = df_res[df_res["ticker"] != "SPX"].sort_values("avg_iv_pct", ascending=True)
    spx = df_res[df_res["ticker"] == "SPX"]
    ordered = pd.concat([etfs, spx], ignore_index=True)

    keys = [k for k, _ in model_list]
    qf_keys = [k for k in keys if k != "lagged_iv"]
    short_map = dict(model_list)

    # 1) Dollar RMSE CSV
    usd_cols = ["ticker", "sector", "n_quotes", "n_days", "mean_spot", "avg_iv_pct"] + [f"rmse_{k}" for k in keys]
    os.makedirs(os.path.dirname(OUT_RMSE_CSV), exist_ok=True)
    ordered[usd_cols].to_csv(OUT_RMSE_CSV, index=False)

    # 2) Normalised bps of Spot CSV + Quote-free winner
    bps_df = ordered[["ticker", "sector", "n_quotes", "mean_spot", "avg_iv_pct"]].copy()
    winners = []
    for _, row in ordered.iterrows():
        best_k = min(qf_keys, key=lambda k: float(row[f"rmse_{k}"]))
        winners.append(short_map[best_k])
    for k in keys:
        bps_df[f"bps_{k}"] = 10000.0 * ordered[f"rmse_{k}"] / ordered["mean_spot"]
    bps_df["best_quote_free"] = winners
    bps_df.to_csv(OUT_BPS_CSV, index=False)

    # 3) Clean LaTeX table (normalised bps of spot)
    tex_keys = [k for k in ["hist_vol_zm", "heston", "rf_heston", "gbm_heston",
                            "lstm_heston", "pinn_pure", "pinn_hybrid_mkt", "lagged_iv"] if k in keys]
    header = " & ".join(["Sector", "Med IV", "$N$"] + [short_map[k] for k in tex_keys])
    lines = [
        "% Auto-generated by source/ML_models/sector_benchmark_2023.py",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Cross-sector 2023 pricing error normalised by underlying spot price "
        r"(RMSE in basis points of spot, $10{,}000 \times \mathrm{RMSE}/\bar{S}$; lower is better). "
        r"Bold marks the best quote-free model in each sector.}",
        r"\label{tab:sector_benchmark_2023}",
        r"\begin{tabular}{@{}lrr" + "r" * len(tex_keys) + r"@{}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for _, row in ordered.iterrows():
        if row["ticker"] == "SPX":
            lines.append(r"\midrule")
        best_k = min([k for k in tex_keys if k != "lagged_iv"], key=lambda k: float(row[f"rmse_{k}"]))
        cells = [f"{row['ticker']} ({row['sector']})", f"{row['avg_iv_pct']:.1f}\\%", f"{int(row['n_quotes']):,}"]
        for k in tex_keys:
            bps = 10000.0 * float(row[f"rmse_{k}"]) / float(row["mean_spot"])
            s = f"\\textbf{{{bps:.1f}}}" if k == best_k else f"{bps:.1f}"
            cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(OUT_LATEX, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved Dollar CSV : {OUT_RMSE_CSV}")
    print(f"Saved BPS CSV    : {OUT_BPS_CSV}")
    print(f"Saved LaTeX Table: {OUT_LATEX}")
    return bps_df


def main():
    parser = argparse.ArgumentParser(description="Cross-Sector 2023 Benchmark (11 SPDR ETFs + SPX)")
    parser.add_argument("--username", type=str, default="alexmatijasevic", help="WRDS username")
    parser.add_argument("--fast", action="store_true",
                        help="Core 8 models only (skip MLP+, LSTM+, GAN+ -> ~15-20 min)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Quick 2-ETF check (XLU + XLE, tiny trees / 2 epochs — NOT thesis results)")
    parser.add_argument("--recompute", action="store_true",
                        help="Ignore cached per-sector results and re-run every ETF")
    args = parser.parse_args()

    _set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_list = FAST_MODELS if args.fast else ALL_MODELS
    mode_tag = "fast" if args.fast else "full"

    print("=" * 88)
    if args.smoke_test:
        print("*** SMOKE TEST MODE (2 ETFs: XLU & XLE, tiny trees / 2 epochs) — NOT thesis results! ***")
    print(f"CROSS-SECTOR 2023 OPTION PRICING BENCHMARK (Mode: {mode_tag} | Device: {device})")
    print("=" * 88)

    if not os.path.exists(PURE_PINN_CKPT):
        raise FileNotFoundError(f"Missing saved Pure-Physics PINN checkpoint: {PURE_PINN_CKPT}")
    pure_model = PINNNet(HESTON_BOX_MIN, HESTON_BOX_MAX).to(device)
    pure_model.load_state_dict(torch.load(PURE_PINN_CKPT, map_location=device, weights_only=True))
    pure_model.eval()

    vix_df = cached(
        f"source/data/cache_vix_{START}_{END}.pkl",
        lambda: get_vix(args.username, START, END, save=False),
    )

    etf_list = [(110015, "XLU", "Utilities"), (110011, "XLE", "Energy")] if args.smoke_test else SECTOR_ETFS

    # Load incremental per-sector cache so interruptions never waste work
    saved_cache = {}
    if (not args.smoke_test) and (not args.recompute) and os.path.exists(RESULTS_CACHE):
        saved_cache = pd.read_pickle(RESULTS_CACHE)

    req_cols = [f"rmse_{k}" for k, _ in model_list]
    rows = []
    for secid, ticker, name in etf_list:
        if (not args.smoke_test) and (ticker in saved_cache) and all(c in saved_cache[ticker] for c in req_cols):
            print(f"Using cached results for {ticker} ({name})")
            rows.append(saved_cache[ticker])
            continue
        row = evaluate_one_sector(secid, ticker, name, args.username, vix_df, pure_model, args, device)
        rows.append(row)
        if not args.smoke_test:
            saved_cache[ticker] = row
            pd.to_pickle(saved_cache, RESULTS_CACHE)

    spx_row = load_spx_row(args)
    if spx_row is not None:
        rows.append(spx_row)

    df_res = pd.DataFrame(rows)

    print("\n--- Cross-Sector Summary (RMSE in bps of spot; lower is better) ---")
    if args.smoke_test:
        tmp_h = os.path.join("figures", "heatmap_sector_vs_model_2023_smoke.png")
        tmp_d = os.path.join("figures", "dotplot_sector_relative_rmse_2023_smoke.png")
        plot_sector_heatmap(df_res, model_list, tmp_h)
        plot_sector_dotplot(df_res, model_list, tmp_d)
        print("\nSmoke test passed! Remove --smoke-test to run all 11 SPDR Sector ETFs.")
    else:
        bps_df = save_tables(df_res, model_list)
        print(bps_df.to_string(index=False))
        plot_sector_heatmap(df_res, model_list, FIG_HEATMAP)
        plot_sector_dotplot(df_res, model_list, FIG_DOTPLOT)


if __name__ == "__main__":
    main()
