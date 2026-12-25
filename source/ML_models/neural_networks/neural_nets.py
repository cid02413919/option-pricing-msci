"""Neural Network option pricers: Standard MLP, LSTM, and GAN (Generator-Assessor NN).

Models (matched 128-128-64 SiLU backbone for fair cross-architecture comparison):
  1. StandardNN : 3-layer MLP mapping option + lagged market features -> target.
  2. LSTMNet    : Reads the last `seq_len` dates of market-regime context (ATM IV,
                  spot return, rate) via an LSTM, then feeds into the same
                  128-128-64 SiLU head as StandardNN.
  3. GAN        : Generator-Assessor ("GAR") adversarial pair. Generator (same
                  128-128-64 SiLU backbone + noise z) predicts the target; Assessor
                  judges real vs. generated (features, target) pairs. Inference
                  sets z = 0 for deterministic prices.

Target modes (`target_method`, matching gbm.py / random_forest.py):
  - "iv"           : learns implied vol adjustment (target_iv - iv_lag), decoded via BS.
  - "iv_direct"    : learns target_iv directly (quote-free, no iv_lag), decoded via BS.
  - "residual"     : learns normalized BS correction (mid - bs_bench) / S.
  - "price_over_S" : learns normalized option price mid / S directly.

Supports sample weighting (e.g., clipped vega^2 weights to align IV-space MSE
with dollar-price RMSE per Christoffersen & Jacobs) and chronological validation
early stopping with ReduceLROnPlateau.

Run from the repo root:
    python source/ML_models/neural_networks/neural_nets.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

if "source" not in sys.path:
    sys.path.append("source")

from classical_models.black_scholes.bs_funcs import black_scholes_call, black_scholes_put
from ML_models.gbm import FEATURES, engineer_features

# Shared labels and plot colours for comparison scripts
ML_LABELS = {
    "rf":   "Random Forest",
    "gbm":  "Gradient Boosted Trees (GBM)",
    "nn":   "Neural Network (MLP)",
    "lstm": "LSTM Neural Network",
    "gan":  "GAN (Generator–Assessor NN)",
}
ML_COLOURS = {
    "rf":   "olive",
    "gbm":  "goldenrod",
    "nn":   "navy",
    "lstm": "crimson",
    "gan":  "magenta",
}

SEQ_COLS = ["atm_iv_lag", "spot_ret", "r"]


# =============================================================================
# 1. Target encoding / decoding & sequence builder
# =============================================================================

def target_values(df, target_method="iv"):
    """Training target vector y for the chosen formulation."""
    if target_method == "iv":
        return (df["target_iv"] - df["iv_lag"]).to_numpy(float)
    if target_method == "iv_direct":
        return df["target_iv"].to_numpy(float)
    if target_method == "residual":
        return ((df["mid"] - df["benchmark_price"]) / df["S"]).to_numpy(float)
    if target_method == "price_over_S":
        return (df["mid"] / df["S"]).to_numpy(float)
    raise ValueError(f"Unknown target_method: {target_method!r}")


def decode_predictions(df, raw_pred, target_method="iv"):
    """Convert raw model predictions back into dollar option prices."""
    raw_pred = np.asarray(raw_pred, dtype=float)
    S = df["S"].to_numpy(float)
    if target_method == "price_over_S":
        return np.maximum(raw_pred * S, 0.0)
    if target_method == "residual":
        return np.maximum(df["benchmark_price"].to_numpy(float) + raw_pred * S, 0.0)
    if target_method in ("iv", "iv_direct"):
        pred_iv = (df["iv_lag"].to_numpy(float) + raw_pred) if target_method == "iv" else raw_pred
        pred_iv = np.clip(pred_iv, 0.01, 3.0)
        K, r, T, q = (df[c].to_numpy(float) for c in ("strike", "r", "T", "q"))
        call = black_scholes_call(S, K, pred_iv, r, T, q)
        put = black_scholes_put(S, K, pred_iv, r, T, q)
        return np.where(df["is_call"].to_numpy() == 1, call, put)
    raise ValueError(f"Unknown target_method: {target_method!r}")


def build_market_sequences(df, seq_len=5, history_df=None):
    """Build (N, seq_len, 3) market-regime sequences per row using only dates <= row date."""
    mkt = df.groupby("date")[SEQ_COLS].median()
    if history_df is not None and not history_df.empty:
        hist = history_df[history_df["date"] < df["date"].min()].groupby("date")[SEQ_COLS].median()
        mkt = pd.concat([hist, mkt])
    mkt = mkt.sort_index()

    vals = mkt.to_numpy(np.float32)
    pad = np.repeat(vals[:1], seq_len - 1, axis=0)
    padded = np.vstack([pad, vals])
    windows = np.stack([padded[i:i + seq_len] for i in range(len(mkt))])  # (D, seq_len, 3)

    date_idx = {d: i for i, d in enumerate(mkt.index)}
    return windows[df["date"].map(date_idx).to_numpy()]


def _weighted_mse(pred, target, weight):
    return torch.sum(weight * (pred - target) ** 2) / torch.clamp(torch.sum(weight), min=1e-8)


# =============================================================================
# 2. PyTorch architectures (matched 128-128-64 SiLU backbone)
# =============================================================================

class StandardNN(nn.Module):
    """3-layer Multi-Layer Perceptron with smooth SiLU activations."""
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LSTMNet(nn.Module):
    """LSTM over recent market-regime dates + matched 128-128-64 option-feature head."""
    def __init__(self, in_dim, seq_dim=len(SEQ_COLS), hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(seq_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(in_dim + hidden, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, seq):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([x, h[-1]], dim=-1)).squeeze(-1)


class GANGenerator(nn.Module):
    """Generator: matched 128-128-64 backbone mapping features + latent noise z -> target."""
    def __init__(self, in_dim, noise_dim=4):
        super().__init__()
        self.noise_dim = noise_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim + noise_dim, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, z):
        return self.net(torch.cat([x, z], dim=-1)).squeeze(-1)


class GANAssessor(nn.Module):
    """Assessor (Discriminator): scores whether (features, target) looks real or generated."""
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + 1, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x, y):
        return self.net(torch.cat([x, y.unsqueeze(-1)], dim=-1)).squeeze(-1)


# =============================================================================
# 3. Training & prediction API
# =============================================================================

def train_nn_model(kind, train_df, target_method="iv", epochs=45, batch_size=1024,
                   seq_len=5, lr=3e-3, seed=0, features=None, sample_weight=None,
                   val_frac=0.15, patience=7, weight_decay=1e-5):
    """Fit 'nn', 'lstm', or 'gan' on `train_df` with standardized inputs/targets,
    optional sample weighting, LR scheduling, and chronological early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_cols = list(FEATURES if features is None else features)

    if sample_weight is None:
        w_all = np.ones(len(train_df), dtype=np.float32)
    else:
        w_all = np.asarray(sample_weight, dtype=np.float32)
        if len(w_all) != len(train_df):
            raise ValueError(f"sample_weight length {len(w_all)} != len(train_df) {len(train_df)}")

    # Strictly chronological validation split (last ~val_frac of unique dates)
    u_dates = np.sort(train_df["date"].unique())
    use_val = val_frac > 0 and len(u_dates) >= 4
    if use_val:
        n_val_dates = max(1, int(round(len(u_dates) * val_frac)))
        val_dates = set(u_dates[-n_val_dates:])
        val_mask = train_df["date"].isin(val_dates).to_numpy()
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        tr_df = train_df.iloc[tr_idx]
        va_df = train_df.iloc[va_idx]
        w_tr_np = w_all[tr_idx]
        w_va_np = w_all[va_idx]
    else:
        tr_df = train_df
        va_df = None
        w_tr_np = w_all
        w_va_np = None

    # Fit scalers on inner training rows only (zero validation leakage)
    x_tr_raw = tr_df[feature_cols].to_numpy(float)
    y_tr_raw = target_values(tr_df, target_method).reshape(-1, 1)
    x_scaler = StandardScaler().fit(x_tr_raw)
    y_scaler = StandardScaler().fit(y_tr_raw)

    X_tr = torch.tensor(x_scaler.transform(x_tr_raw), dtype=torch.float32, device=device)
    y_tr = torch.tensor(y_scaler.transform(y_tr_raw).ravel(), dtype=torch.float32, device=device)
    w_tr = torch.tensor(w_tr_np, dtype=torch.float32, device=device)

    X_va = y_va = w_va = None
    if use_val:
        X_va = torch.tensor(x_scaler.transform(va_df[feature_cols].to_numpy(float)),
                            dtype=torch.float32, device=device)
        y_va = torch.tensor(y_scaler.transform(target_values(va_df, target_method).reshape(-1, 1)).ravel(),
                            dtype=torch.float32, device=device)
        w_va = torch.tensor(w_va_np, dtype=torch.float32, device=device)

    seq_scaler, seq_tr, seq_va = None, None, None
    if kind == "lstm":
        seq_tr_raw = build_market_sequences(tr_df, seq_len=seq_len)
        seq_scaler = StandardScaler().fit(seq_tr_raw.reshape(-1, len(SEQ_COLS)))
        seq_tr_norm = seq_scaler.transform(seq_tr_raw.reshape(-1, len(SEQ_COLS))).reshape(seq_tr_raw.shape)
        seq_tr = torch.tensor(seq_tr_norm, dtype=torch.float32, device=device)
        if use_val:
            seq_va_raw = build_market_sequences(va_df, seq_len=seq_len, history_df=tr_df)
            seq_va_norm = seq_scaler.transform(seq_va_raw.reshape(-1, len(SEQ_COLS))).reshape(seq_va_raw.shape)
            seq_va = torch.tensor(seq_va_norm, dtype=torch.float32, device=device)

    in_dim = len(feature_cols)

    if kind == "nn":
        model = StandardNN(in_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    elif kind == "lstm":
        model = LSTMNet(in_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    elif kind == "gan":
        model = GANGenerator(in_dim).to(device)
        assessor = GANAssessor(in_dim).to(device)
        opt_g = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        opt_d = torch.optim.Adam(assessor.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_g, mode="min", factor=0.5, patience=3)
        bce = nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unknown model kind: {kind!r}")

    n = len(X_tr)
    best_val = float("inf")
    best_state = None
    no_improve = 0
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb, wb = X_tr[idx], y_tr[idx], w_tr[idx]

            if kind == "gan":
                # 1) Assessor learns to separate real (x, y) from Generator (x, fake_y)
                with torch.no_grad():
                    fake_d = model(xb, torch.randn(len(xb), model.noise_dim, device=device))
                opt_d.zero_grad()
                loss_d = 0.5 * (bce(assessor(xb, yb), torch.ones_like(yb))
                                + bce(assessor(xb, fake_d), torch.zeros_like(yb)))
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(assessor.parameters(), 5.0)
                opt_d.step()

                # 2) Generator matches weighted target (MSE) while fooling the Assessor
                opt_g.zero_grad()
                fake_g = model(xb, torch.randn(len(xb), model.noise_dim, device=device))
                loss_g = _weighted_mse(fake_g, yb, wb) + 0.01 * bce(assessor(xb, fake_g), torch.ones_like(yb))
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt_g.step()
            else:
                opt.zero_grad()
                pred = model(xb, seq_tr[idx]) if kind == "lstm" else model(xb)
                loss = _weighted_mse(pred, yb, wb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

        if use_val:
            model.eval()
            with torch.no_grad():
                if kind == "lstm":
                    va_pred = model(X_va, seq_va)
                elif kind == "gan":
                    va_pred = model(X_va, torch.zeros(len(X_va), model.noise_dim, device=device))
                else:
                    va_pred = model(X_va)
                val_loss = float(_weighted_mse(va_pred, y_va, w_va).item())

            sched.step(val_loss)
            if val_loss < best_val - 1e-6:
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
    return {
        "kind": kind,
        "target_method": target_method,
        "features": feature_cols,
        "model": model,
        "x_scaler": x_scaler,
        "seq_scaler": seq_scaler,
        "y_scaler": y_scaler,
        "seq_len": seq_len,
        "epochs_run": epochs_run,
    }


def predict_nn_model(bundle, test_df, history_df=None):
    """Predict dollar option prices on `test_df` using a trained bundle from train_nn_model."""
    kind = bundle["kind"]
    model = bundle["model"]
    device = next(model.parameters()).device
    feature_cols = bundle.get("features", FEATURES)

    X = torch.tensor(bundle["x_scaler"].transform(test_df[feature_cols].to_numpy(float)),
                     dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        if kind == "lstm":
            seq_raw = build_market_sequences(test_df, seq_len=bundle["seq_len"], history_df=history_df)
            seq_norm = bundle["seq_scaler"].transform(seq_raw.reshape(-1, len(SEQ_COLS))).reshape(seq_raw.shape)
            seq_t = torch.tensor(seq_norm, dtype=torch.float32, device=device)
            pred_scaled = model(X, seq_t)
        elif kind == "gan":
            z = torch.zeros(len(X), model.noise_dim, device=device)   # deterministic z=0 at inference
            pred_scaled = model(X, z)
        else:
            pred_scaled = model(X)

    raw_pred = bundle["y_scaler"].inverse_transform(pred_scaled.cpu().numpy().reshape(-1, 1)).ravel()
    return decode_predictions(test_df, raw_pred, bundle["target_method"])


# =============================================================================
# 4. Standalone walk-forward test (matching random_forest.py)
# =============================================================================

if __name__ == "__main__":
    MODELS = {"nn": True, "lstm": True, "gan": True}
    TARGET_METHOD = "iv"   # "iv", "residual", or "price_over_S"
    CP_FILTER = "both"     # "both", "C", or "P"
    EPOCHS = 45

    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data",
                             "cache_weekly_chains_108105_2023-01-01_2023-12-31.pkl")
    if not os.path.exists(DATA_PATH):
        print(f"Cache file not found: {DATA_PATH}\nRun: python source/download_spx_cache.py")
        sys.exit(1)

    raw_df = pd.read_pickle(DATA_PATH)
    df = engineer_features(raw_df, cp_filter=CP_FILTER)
    df["month"] = df["date"].dt.to_period("M")
    months = sorted(df["month"].unique())[2:]   # Jan-Feb form initial training window

    active = [k for k, on in MODELS.items() if on]
    monthly_rmse = pd.DataFrame(index=[str(m) for m in months])
    last_bundles = {}

    for kind in active:
        print(f"\n---- Training {ML_LABELS[kind]} (target={TARGET_METHOD}) ----")
        df[f"price_{kind}"] = np.nan
        for m in months:
            train = df[df["month"] < m]
            test = df[df["month"] == m]
            bundle = train_nn_model(kind, train, target_method=TARGET_METHOD, epochs=EPOCHS)
            df.loc[test.index, f"price_{kind}"] = predict_nn_model(bundle, test, history_df=train)
            last_bundles[kind] = bundle
            rmse = np.sqrt(mean_squared_error(test["mid"], df.loc[test.index, f"price_{kind}"]))
            monthly_rmse.loc[str(m), kind] = rmse
            print(f"  {m} | RMSE: ${rmse:.2f} (epochs={bundle['epochs_run']})")

    tested = df[df["month"].isin(months)]
    monthly_rmse["bs_lag"] = [
        np.sqrt(mean_squared_error(df.loc[df["month"] == m, "mid"],
                                   df.loc[df["month"] == m, "benchmark_price"]))
        for m in months
    ]
    print("\nMonthly RMSE ($):\n", monthly_rmse.round(2).to_string())

    summary = {
        k: {
            "RMSE ($)": np.sqrt(mean_squared_error(tested["mid"], tested[f"price_{k}"])),
            "R2": r2_score(tested["mid"], tested[f"price_{k}"]),
        }
        for k in active
    }
    summary["bs_lag"] = {
        "RMSE ($)": np.sqrt(mean_squared_error(tested["mid"], tested["benchmark_price"])),
        "R2": r2_score(tested["mid"], tested["benchmark_price"]),
    }
    print("\nOverall summary:\n", pd.DataFrame(summary).T.round(4).to_string())

    save_dir = os.path.join(os.path.dirname(__file__), "..", "saved")
    os.makedirs(save_dir, exist_ok=True)
    for kind, bundle in last_bundles.items():
        bundle["model"] = bundle["model"].cpu()
        torch.save(bundle, os.path.join(save_dir, f"{kind}_{TARGET_METHOD}_model.pt"))

    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, len(active), figsize=(5 * len(active), 5), squeeze=False)
    max_p = float(tested["mid"].max())
    for ax, kind in zip(axes[0], active):
        ax.scatter(tested["mid"], tested[f"price_{kind}"], s=2, alpha=0.25, color=ML_COLOURS[kind])
        ax.plot([0, max_p], [0, max_p], "r--", lw=1)
        ax.set_title(ML_LABELS[kind])
        ax.set_xlabel("Market mid ($)")
        ax.set_ylabel("Predicted price ($)")
    fig.suptitle(f"SPX Neural Nets vs Market (target={TARGET_METHOD}, Mar–Dec 2023)")
    fig.tight_layout()
    fig.savefig(f"figures/neural_nets_{TARGET_METHOD}_vs_market.png", dpi=300)
    plt.show()
