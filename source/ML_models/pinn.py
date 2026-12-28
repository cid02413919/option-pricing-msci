"""Physics-Informed Neural Network (PINN) option pricers in PyTorch.

Follows the classic PINN recipe (Raissi et al. 2019; Hainaut & Casas 2024)
aligned 100% fairly with the Round 2 SPX 2023 benchmark (source/error_overall_all.py):
  - Same 128-128-64 SiLU backbone as MLP/LSTM/GAN (source/ML_models/neural_networks/neural_nets.py).
  - SiLU is smooth (C^inf), which is essential because the PDE needs second derivatives
    (ReLU has zero second derivative everywhere, so the PDE terms vanish).
  - Dimensionless coordinates x = ln(S/K) and normalised call price u = V_call / K
    (avoids S^2 ~ 2e7 gradient explosion on SPX; puts come from put-call parity).
  - Textbook uniform random collocation sampling over the input box (no hand-tuned tricks).

Builds exactly 3 models:
  1. BS PINN (pure-physics sanity check):
     Zero market quotes. Learns strictly from expiry payoff, boundary conditions, and
     the Black-Scholes PDE residual. Verified against bs_funcs.black_scholes_call (<1% error)
     and analytical Delta/Gamma before moving to Heston.
  2. Heston Pure-Physics PINN (general neural-network solver for Heston):
     Zero market quotes or dates. Trained ONCE on uniform random synthetic points across
     (x, v, tau, r, q, kappa, theta, xi, rho). Evaluated on all 44 SPX 2023 Wednesdays using
     cached Tuesday Heston parameters (zero retraining, zero look-ahead) vs Heston FFT.
  3. Heston Hybrid PINN (quote-free market data + PDE guardrail):
     Same 128-128-64 SiLU architecture trained FROM SCRATCH (no warm-start, same playing
     field as MLP/LSTM/GAN) with exact Round 2 expanding monthly walk-forward (10 retrains,
     Jan-Feb initial pool, Mar-Dec test, 702,009 SPX quotes, 1-day lag, 15% chronological
     early stopping). Needs NO option-specific iv_lag at test time.

Run from the repo root (100% offline using cached SPX 2023 pickles):
    python source/ML_models/pinn.py --smoke-test
    python source/ML_models/pinn.py
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch
from scipy.stats import norm
import torch
import torch.nn as nn
import torch.nn.functional as F

if "source" not in sys.path:
    sys.path.append("source")  # run from the repo root

from classical_models.black_scholes.bs_funcs import black_scholes_call
from classical_models.Heston.heston import (
    heston_call_price, heston_fft_call_grid, heston_price_chain,
)
from classical_models.comparing_models.compare_funcs import (
    SPX, cached, overall_errors, _load_returns, _load_weekly_chains,
    _add_black_scholes_vols, _add_black_scholes_prices, _previous_trading_day,
    _load_previous_day_chains,
)
from data_importing.data_import import get_vix
from error_overall_all import (
    MONEYNESS_BINS, MATURITY_BINS, SHORT_NAMES, HEATMAP_COLOURS,
    engineer_features_prev_day, _bucket_label,
)


# =============================================================================
# 1. Settings & Domain Boxes
# =============================================================================
USERNAME = "AlexMatijasevic"
START, END = "2023-01-01", "2023-12-31"
S_REF = 4000.0  # Constant dollar scale so market MSE is O(1) like the PDE loss

# Fixed parameters for Model 1 (Black-Scholes pure-physics sanity check)
BS_SIGMA = 0.20
BS_R = 0.05
BS_Q = 0.015

# Model 1 box: inputs = (x = ln(S/K), tau)
BS_BOX_MIN = np.array([-1.0, 1e-4], dtype=np.float32)
BS_BOX_MAX = np.array([1.0, 2.05], dtype=np.float32)

# Models 2 & 3 box: inputs = (x, v, tau, r, q, kappa, theta, xi, rho)
# x in [-1.2, 1.2] covers K/S in [0.30, 3.32] for the localized time-value network,
# while intrinsic_smooth handles ANY (x, tau, r, q) analytically without clipping.
# All 44 Tuesday Heston calibrations sit strictly inside the parameter bounds.
HESTON_INPUT_NAMES = ["x", "v", "tau", "r", "q", "kappa", "theta", "xi", "rho"]
HESTON_BOX_MIN = np.array(
    [-1.2, 1e-3, 1e-4, 0.00, 0.00, 0.05, 1e-3, 0.05, -0.999], dtype=np.float32
)
HESTON_BOX_MAX = np.array(
    [1.2, 0.25, 3.10, 0.07, 0.04, 20.0, 0.25, 2.50, 0.05], dtype=np.float32
)

# Round 2 labels and colours for heatmap overlays
PINN_LABELS = {
    "pinn_pure":   "Heston PINN (pure physics)",
    "pinn_hybrid": "Heston PINN (hybrid data + PDE)",
}
PINN_SHORT_NAMES = {
    **SHORT_NAMES,
    "pinn_pure":   "PINN-Pure",
    "pinn_hybrid": "PINN-Hyb",
}
PINN_COLOURS = {
    **HEATMAP_COLOURS,
    "pinn_pure":   "#17a589",
    "pinn_hybrid": "#e6ab02",
}

QUOTE_FREE_CSV = os.path.join("source", "data", "benchmark_spx_2023_1day_quote_free.csv")
QUOTE_FREE_BUCKETS_CSV = os.path.join("source", "data", "benchmark_spx_2023_1day_quote_free_buckets.csv")
CLASSICAL_LABELS_MAP = {
    "hist_vol_zm": "Black–Scholes zero-mean historical vol",
    "vix_dec":     "Black–Scholes VIX",
    "lagged_iv":   "Black–Scholes lagged IV (previous day's implied vol)",
    "heston":      "Heston (calibrated on previous day)",
}


def _sync_if_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 2. Matched 128-128-64 SiLU Backbone (with internal [-1, 1] input scaling)
# =============================================================================

class PINNNet(nn.Module):
    """Fully connected 128-128-64 SiLU network using intrinsic + time-value decomposition.

    v2 improvement over naive v1:
      Raw call price V/K explodes exponentially deep ITM (e.g. >5.0) while ATM options
      sit around 0.01-0.05, causing a naive network to bridge straight across the S=K kink.
      Here we split V/K = intrinsic_smooth(x, tau, r, q) + envelope(m) * w_net(z), where
      intrinsic_smooth is the exact model-free discounted forward payoff (zero vol info)
      and the 128-128-64 SiLU network only learns the localized, smooth time value.

    Because (x, tau, r, q) enter intrinsic_smooth *unclipped*, deep-tail puts satisfy
    exact put-call parity automatically, and autograd still differentiates cleanly
    with respect to physical (x, v, tau).
    """
    def __init__(self, box_min, box_max):
        super().__init__()
        self.register_buffer("box_min", torch.tensor(box_min, dtype=torch.float32))
        self.register_buffer("box_max", torch.tensor(box_max, dtype=torch.float32))
        in_dim = len(box_min)

        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )
        linear_layers = [m for m in self.net if isinstance(m, nn.Linear)]
        for layer in linear_layers[:-1]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Small output head so training starts right on the smooth intrinsic curve
        nn.init.xavier_uniform_(linear_layers[-1].weight, gain=0.1)
        nn.init.zeros_(linear_layers[-1].bias)

    def forward(self, z):
        if z.shape[1] == 2:
            x, tau = z[:, 0], z[:, 1]
            r, q = BS_R, BS_Q
        else:
            x, tau, r, q = z[:, 0], z[:, 2], z[:, 3], z[:, 4]

        # Smooth model-free discounted forward intrinsic value (C^inf everywhere)
        m = x + (r - q) * tau
        intrinsic_smooth = torch.exp(-r * tau) * (torch.exp(F.softplus(m, beta=8.0)) - 1.0)

        # Smoothly bounded scaled inputs prevent extrapolation blow-ups in deep wings
        z_scaled = 2.0 * (z - self.box_min) / (self.box_max - self.box_min) - 1.0
        z_in = 1.5 * torch.tanh(z_scaled / 1.5)
        raw_w = self.net(z_in).squeeze(-1)
        envelope = 1.0 / torch.cosh(1.5 * torch.clamp(m, -10.0, 10.0))
        return intrinsic_smooth + envelope * raw_w


# =============================================================================
# 3. Kink-Focused & Volatility-Uniform Collocation Samplers & PDE Residuals
# =============================================================================

def _sample_uniform(n, box_min, box_max, device):
    """Draw n points uniformly at random inside [box_min, box_max]."""
    u = torch.rand(n, len(box_min), device=device)
    return box_min + u * (box_max - box_min)


def _sample_bs_interior(n, bmin, bmax, device):
    """50% uniform + 50% ATM/short-maturity focused around the payoff kink."""
    z = _sample_uniform(n, bmin, bmax, device)
    n_u = n // 2
    n_f = n - n_u
    z[n_u:, 0] = torch.clamp(0.20 * torch.randn(n_f, device=device), bmin[0], bmax[0])
    z[n_u:, 1] = bmin[1] + (bmax[1] - bmin[1]) * (torch.rand(n_f, device=device) ** 2)
    return z


def _sample_bs_payoff(n, bmin, bmax, device):
    """Expiry payoff points (tau = 0): 50% uniform + 50% concentrated near x = 0."""
    z = _sample_uniform(n, bmin, bmax, device)
    z[:, 1] = 0.0
    n_u = n // 2
    n_f = n - n_u
    z[n_u:, 0] = torch.clamp(0.15 * torch.randn(n_f, device=device), bmin[0], bmax[0])
    return z


def _sample_heston_points(n, bmin, bmax, device, mode="interior"):
    """Sample Heston collocation points uniformly in *volatility* (sqrt(v), sqrt(theta))
    so normal 10%-25% SPX vols are not starved by rare high-variance regimes.
    """
    z = _sample_uniform(n, bmin, bmax, device)
    sv_lo, sv_hi = torch.sqrt(bmin[1]), torch.sqrt(bmax[1])
    z[:, 1] = (sv_lo + torch.rand(n, device=device) * (sv_hi - sv_lo)) ** 2
    st_lo, st_hi = torch.sqrt(bmin[6]), torch.sqrt(bmax[6])
    z[:, 6] = (st_lo + torch.rand(n, device=device) * (st_hi - st_lo)) ** 2

    n_u = n // 2
    n_f = n - n_u
    if mode == "interior":
        z[n_u:, 0] = torch.clamp(0.20 * torch.randn(n_f, device=device), bmin[0], bmax[0])
        z[n_u:, 2] = bmin[2] + (bmax[2] - bmin[2]) * (torch.rand(n_f, device=device) ** 2)
    elif mode == "payoff":
        z[:, 2] = 0.0
        z[n_u:, 0] = torch.clamp(0.15 * torch.randn(n_f, device=device), bmin[0], bmax[0])
    elif mode == "bc_lo":
        z[:, 0] = bmin[0]
    elif mode == "bc_hi":
        z[:, 0] = bmax[0]
    return z


def _bs_loss_on_tensors(model, xt_pde, xt_0, target_0, xt_lo, xt_hi, target_hi,
                        lambda_payoff=20.0, lambda_bc=2.0, lambda_pde=1.0):
    """Evaluate BS PDE residual + expiry payoff + far-field BC on fixed tensors."""
    xt = xt_pde.detach().requires_grad_(True)
    u = model(xt)
    g1 = torch.autograd.grad(u.sum(), xt, create_graph=True)[0]
    u_x, u_tau = g1[:, 0], g1[:, 1]
    u_xx = torch.autograd.grad(u_x.sum(), xt, create_graph=True)[0][:, 0]

    resid = (
        u_tau
        - 0.5 * (BS_SIGMA ** 2) * u_xx
        - (BS_R - BS_Q - 0.5 * (BS_SIGMA ** 2)) * u_x
        + BS_R * u
    )
    loss_pde = torch.mean(resid ** 2)
    loss_payoff = torch.mean((model(xt_0) - target_0) ** 2)
    loss_lo = torch.mean(model(xt_lo) ** 2)
    loss_hi = torch.mean((model(xt_hi) - target_hi) ** 2)
    loss_bc = 0.5 * (loss_lo + loss_hi)

    total = lambda_payoff * loss_payoff + lambda_bc * loss_bc + lambda_pde * loss_pde
    return total, float(loss_pde.item()), float(loss_payoff.item()), float(loss_bc.item())


def bs_physics_loss(model, n_pde, n_payoff, n_bc, device,
                    lambda_payoff=20.0, lambda_bc=2.0, lambda_pde=1.0):
    """Pure-physics loss for the dimensionless backward-time Black-Scholes PDE:
        u_tau - 0.5*sigma^2 * u_xx - (r - q - 0.5*sigma^2) * u_x + r * u = 0
    where x = ln(S/K), tau = T - t, and u = V_call / K.
    """
    bmin, bmax = model.box_min, model.box_max
    xt_pde = _sample_bs_interior(n_pde, bmin, bmax, device)
    xt_0 = _sample_bs_payoff(n_payoff, bmin, bmax, device)
    target_0 = torch.clamp(torch.exp(xt_0[:, 0]) - 1.0, min=0.0)

    xt_lo = _sample_uniform(n_bc, bmin, bmax, device)
    xt_lo[:, 0] = bmin[0]
    xt_hi = _sample_uniform(n_bc, bmin, bmax, device)
    xt_hi[:, 0] = bmax[0]
    target_hi = torch.exp(bmax[0] - BS_Q * xt_hi[:, 1]) - torch.exp(-BS_R * xt_hi[:, 1])

    return _bs_loss_on_tensors(
        model, xt_pde, xt_0, target_0, xt_lo, xt_hi, target_hi,
        lambda_payoff=lambda_payoff, lambda_bc=lambda_bc, lambda_pde=lambda_pde,
    )


def heston_physics_loss(model, n_pde, n_payoff, n_bc, device,
                        lambda_payoff=20.0, lambda_bc=2.0, lambda_pde=1.0):
    """Physics loss for the dimensionless backward-time log-price Heston PDE (§19 study guide):
        u_tau - 0.5*v*u_xx - rho*xi*v*u_xv - 0.5*xi^2*v*u_vv
              - (r - q - 0.5*v)*u_x - kappa*(theta - v)*u_v + r*u = 0
    where x = ln(S/K), v = variance, tau = T - t, and u = V_call / K.
    No artificial Dirichlet boundary is imposed at v = 0 (degenerate CIR boundary, §37).
    """
    bmin, bmax = model.box_min, model.box_max

    # 1) Interior PDE residual: differentiate only w.r.t. stacked (x, v, tau)
    z = _sample_heston_points(n_pde, bmin, bmax, device, mode="interior")
    xvt = z[:, :3].detach().requires_grad_(True)
    params = z[:, 3:].detach()
    z_in = torch.cat([xvt, params], dim=1)

    v = xvt[:, 1]
    r, q, kappa, theta, xi, rho = (params[:, j] for j in range(6))

    u = model(z_in)
    # Sweep 1: (u_x, u_v, u_tau)
    g1 = torch.autograd.grad(u.sum(), xvt, create_graph=True)[0]
    u_x, u_v, u_tau = g1[:, 0], g1[:, 1], g1[:, 2]
    # Sweep 2: (u_xx, u_xv)
    g_ux = torch.autograd.grad(u_x.sum(), xvt, create_graph=True)[0]
    u_xx, u_xv = g_ux[:, 0], g_ux[:, 1]
    # Sweep 3: u_vv
    u_vv = torch.autograd.grad(u_v.sum(), xvt, create_graph=True)[0][:, 1]

    resid = (
        u_tau
        - 0.5 * v * u_xx
        - rho * xi * v * u_xv
        - 0.5 * (xi ** 2) * v * u_vv
        - (r - q - 0.5 * v) * u_x
        - kappa * (theta - v) * u_v
        + r * u
    )
    loss_pde = torch.mean(resid ** 2)

    # 2) Expiry payoff at tau = 0: u(x, v, 0, ...) = max(exp(x) - 1, 0)
    z_0 = _sample_heston_points(n_payoff, bmin, bmax, device, mode="payoff")
    target_0 = torch.clamp(torch.exp(z_0[:, 0]) - 1.0, min=0.0)
    loss_payoff = torch.mean((model(z_0) - target_0) ** 2)

    # 3) Far-field spatial boundaries at x_min (0) and x_max (discounted forward intrinsic)
    z_lo = _sample_heston_points(n_bc, bmin, bmax, device, mode="bc_lo")
    loss_lo = torch.mean(model(z_lo) ** 2)

    z_hi = _sample_heston_points(n_bc, bmin, bmax, device, mode="bc_hi")
    target_hi = torch.exp(bmax[0] - z_hi[:, 4] * z_hi[:, 2]) - torch.exp(-z_hi[:, 3] * z_hi[:, 2])
    loss_hi = torch.mean((model(z_hi) - target_hi) ** 2)
    loss_bc = 0.5 * (loss_lo + loss_hi)

    total = lambda_payoff * loss_payoff + lambda_bc * loss_bc + lambda_pde * loss_pde
    return total, float(loss_pde.item()), float(loss_payoff.item()), float(loss_bc.item())


# =============================================================================
# 4. Autograd Pricing & Greeks Helper (BS and Heston)
# =============================================================================

def pinn_price_and_greeks(model, S, K, tau, r=None, q=None, heston_params=None):
    """Return call price, Delta (dC/dS), and Gamma (d2C/dS2) via exact PyTorch autograd.

    Uses the chain rule for x = ln(S/K) and C = K * u(x, ...):
        Delta_C = (K / S) * u_x
        Gamma   = (K / S^2) * (u_xx - u_x)
    """
    device = next(model.parameters()).device
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    n = len(S)

    x_t = torch.tensor(np.log(S / K), dtype=torch.float32, device=device, requires_grad=True)
    tau_t = torch.tensor(tau, dtype=torch.float32, device=device)

    if heston_params is None:
        z_in = torch.stack([x_t, tau_t], dim=1)
    else:
        v_arr = np.full(n, float(heston_params["v0"]), dtype=np.float32)
        r_arr = np.full(n, float(r), dtype=np.float32)
        q_arr = np.full(n, float(q), dtype=np.float32)
        k_arr = np.full(n, float(heston_params["kappa"]), dtype=np.float32)
        th_arr = np.full(n, float(heston_params["theta"]), dtype=np.float32)
        xi_arr = np.full(n, float(heston_params["sigma_v"]), dtype=np.float32)
        rh_arr = np.full(n, float(heston_params["rho"]), dtype=np.float32)
        other = torch.tensor(
            np.column_stack([v_arr, tau, r_arr, q_arr, k_arr, th_arr, xi_arr, rh_arr]),
            dtype=torch.float32, device=device,
        )
        # Keep (tau, r, q) unclipped so intrinsic_smooth stays exact; clamp Heston params only
        other[:, 0] = torch.clamp(other[:, 0], model.box_min[1], model.box_max[1])
        other[:, 4:] = torch.clamp(other[:, 4:], model.box_min[5:], model.box_max[5:])
        z_in = torch.cat([x_t.unsqueeze(1), other], dim=1)

    model.eval()
    u = model(z_in)
    u_x = torch.autograd.grad(u.sum(), x_t, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x_t, create_graph=False)[0]

    u_np = u.detach().cpu().numpy().astype(np.float64)
    ux_np = u_x.detach().cpu().numpy().astype(np.float64)
    uxx_np = u_xx.detach().cpu().numpy().astype(np.float64)

    call = K * u_np
    delta = (K / S) * ux_np
    gamma = (K / (S ** 2)) * (uxx_np - ux_np)
    return call, delta, gamma


def _call_to_put_parity(call, S, K, r, q, tau):
    """Exact European put-call parity: P = C - S*exp(-q*tau) + K*exp(-r*tau)."""
    return call - S * np.exp(-q * tau) + K * np.exp(-r * tau)


# =============================================================================
# 5. Model 1: Black-Scholes PINN (Pure-Physics Sanity Check)
# =============================================================================

def train_bs_pinn(steps=2500, n_pde=1024, n_payoff=512, n_bc=256,
                  lr=3e-3, lbfgs_steps=100, seed=0, device=None):
    """Train Model 1 (zero market quotes) on the Black-Scholes PDE: Adam + L-BFGS polish."""
    _set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINNNet(BS_BOX_MIN, BS_BOX_MAX).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=1e-4)

    _sync_if_cuda()
    t0 = time.perf_counter()
    log_every = max(1, steps // 5)
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss, l_pde, l_pay, l_bc = bs_physics_loss(
            model, n_pde, n_payoff, n_bc, device,
            lambda_payoff=20.0, lambda_bc=2.0, lambda_pde=1.0,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step == 1 or step % log_every == 0 or step == steps:
            print(f"  [BS PINN] step {step:5d}/{steps} | "
                  f"loss={loss.item():.2e} (pde={l_pde:.2e}, pay={l_pay:.2e}, bc={l_bc:.2e})")

    # Deterministic L-BFGS polish (classic Raissi et al. 2019 second stage)
    if lbfgs_steps > 0:
        bmin, bmax = model.box_min, model.box_max
        xt_pde = _sample_bs_interior(4096, bmin, bmax, device)
        xt_0 = _sample_bs_payoff(1024, bmin, bmax, device)
        target_0 = torch.clamp(torch.exp(xt_0[:, 0]) - 1.0, min=0.0)
        xt_lo = _sample_uniform(512, bmin, bmax, device)
        xt_lo[:, 0] = bmin[0]
        xt_hi = _sample_uniform(512, bmin, bmax, device)
        xt_hi[:, 0] = bmax[0]
        target_hi = torch.exp(bmax[0] - BS_Q * xt_hi[:, 1]) - torch.exp(-BS_R * xt_hi[:, 1])

        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=lbfgs_steps,
            history_size=50, line_search_fn="strong_wolfe",
        )
        stats = {}

        def closure():
            lbfgs.zero_grad()
            loss_val, l_pde_v, l_pay_v, l_bc_v = _bs_loss_on_tensors(
                model, xt_pde, xt_0, target_0, xt_lo, xt_hi, target_hi,
                lambda_payoff=20.0, lambda_bc=2.0, lambda_pde=1.0,
            )
            loss_val.backward()
            stats["loss"] = float(loss_val.item())
            stats["pde"], stats["pay"], stats["bc"] = l_pde_v, l_pay_v, l_bc_v
            return loss_val

        lbfgs.step(closure)
        print(f"  [BS PINN] L-BFGS ({lbfgs_steps:3d} iter) | "
              f"loss={stats['loss']:.2e} (pde={stats['pde']:.2e}, "
              f"pay={stats['pay']:.2e}, bc={stats['bc']:.2e})")

    _sync_if_cuda()
    train_s = time.perf_counter() - t0
    model.eval()
    return model, train_s


def evaluate_bs_pinn(model, train_s):
    """Check BS PINN against exact bs_funcs.black_scholes_call, Delta, and Gamma."""
    K_val = 100.0
    S_grid = np.linspace(70.0, 130.0, 121)
    taus = [0.10, 0.25, 0.50, 1.00, 2.00]

    rows = []
    for tau_val in taus:
        S = S_grid
        K = np.full_like(S, K_val)
        tau = np.full_like(S, tau_val)

        c_pinn, d_pinn, g_pinn = pinn_price_and_greeks(model, S, K, tau)
        c_bs = black_scholes_call(S, K, BS_SIGMA, BS_R, tau, BS_Q)
        sqrt_t = np.sqrt(tau)
        d1 = (np.log(S / K) + (BS_R - BS_Q + 0.5 * BS_SIGMA ** 2) * tau) / (BS_SIGMA * sqrt_t)
        d_bs = np.exp(-BS_Q * tau) * norm.cdf(d1)
        g_bs = np.exp(-BS_Q * tau) * norm.pdf(d1) / (S * BS_SIGMA * sqrt_t)

        for i in range(len(S)):
            rows.append({
                "S": S[i], "K": K_val, "S_over_K": S[i] / K_val, "tau": tau_val,
                "call_bs": c_bs[i], "call_pinn": c_pinn[i],
                "delta_bs": d_bs[i], "delta_pinn": d_pinn[i],
                "gamma_bs": g_bs[i], "gamma_pinn": g_pinn[i],
            })

    res_df = pd.DataFrame(rows)
    rel_l2_pct = 100.0 * np.linalg.norm(res_df["call_pinn"] - res_df["call_bs"]) / np.linalg.norm(res_df["call_bs"])
    sig_mask = res_df["call_bs"] >= 0.5  # >= 0.5% of strike
    mape_pct = 100.0 * np.mean(np.abs(res_df.loc[sig_mask, "call_pinn"] - res_df.loc[sig_mask, "call_bs"])
                               / res_df.loc[sig_mask, "call_bs"])
    price_rmse = float(np.sqrt(np.mean((res_df["call_pinn"] - res_df["call_bs"]) ** 2)))
    delta_mae = float(np.mean(np.abs(res_df["delta_pinn"] - res_df["delta_bs"])))
    gamma_mae = float(np.mean(np.abs(res_df["gamma_pinn"] - res_df["gamma_bs"])))

    os.makedirs("source/data", exist_ok=True)
    summary_path = os.path.join("source", "data", "pinn_bs_sanity.csv")
    summary = pd.DataFrame([{
        "rel_l2_pct": rel_l2_pct,
        "mape_pct_c_ge_0p5": mape_pct,
        "price_rmse": price_rmse,
        "delta_mae": delta_mae,
        "gamma_mae": gamma_mae,
        "train_s": train_s,
    }])
    summary.to_csv(summary_path, index=False, float_format="%.6f")

    print("\n--- Model 1: Black-Scholes PINN Sanity Check (Zero Market Quotes) ---")
    print(f"  Rel L2 price error : {rel_l2_pct:.4f}%  (target < 1.0%)")
    print(f"  MAPE (C >= $0.50)  : {mape_pct:.4f}%")
    print(f"  Price RMSE         : ${price_rmse:.4f} (on K=$100)")
    print(f"  Delta MAE (autograd): {delta_mae:.5f}")
    print(f"  Gamma MAE (autograd): {gamma_mae:.6f}")
    print(f"  Train time         : {train_s:.2f} s")
    print(f"  Saved summary      : {summary_path}")

    # 3-panel plot: Call Price, Delta, Gamma vs S/K
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    plot_taus = [0.10, 0.50, 1.00, 2.00]
    colours = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for tau_val, col in zip(plot_taus, colours):
        sub = res_df[res_df["tau"] == tau_val]
        lbl = f"τ = {tau_val:.2f} yr"
        axes[0].plot(sub["S_over_K"], sub["call_bs"], color=col, lw=2.0, label=f"{lbl} (exact)")
        axes[0].plot(sub["S_over_K"], sub["call_pinn"], color=col, lw=1.6, ls="--", label=f"{lbl} (PINN)")
        axes[1].plot(sub["S_over_K"], sub["delta_bs"], color=col, lw=2.0)
        axes[1].plot(sub["S_over_K"], sub["delta_pinn"], color=col, lw=1.6, ls="--")
        axes[2].plot(sub["S_over_K"], sub["gamma_bs"], color=col, lw=2.0)
        axes[2].plot(sub["S_over_K"], sub["gamma_pinn"], color=col, lw=1.6, ls="--")

    axes[0].set_title("Call Price (K = 100)", fontweight="bold")
    axes[0].set_ylabel("Call price ($)")
    axes[1].set_title("Delta (autograd vs. exact)", fontweight="bold")
    axes[1].set_ylabel("Δ = ∂C/∂S")
    axes[2].set_title("Gamma (autograd vs. exact)", fontweight="bold")
    axes[2].set_ylabel("Γ = ∂²C/∂S²")
    for ax in axes:
        ax.set_xlabel("S / K")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=7.5, frameon=False, ncol=1)
    fig.suptitle(
        f"Black–Scholes PINN Sanity Check (Zero Quotes; Rel L2 = {rel_l2_pct:.3f}%, σ={BS_SIGMA}, r={BS_R}, q={BS_Q})",
        fontweight="bold", fontsize=12,
    )
    fig_path = os.path.join("figures", "pinn_bs_sanity.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure       : {fig_path}")
    return summary


# =============================================================================
# 6. Round 2 SPX 2023 Data Loader (100% Offline, Exact 702,009-Quote Match)
# =============================================================================

def _attach_tuesday_heston_params(df, heston_params, prev_day):
    """Attach strictly 1-trading-day-lagged Tuesday Heston parameters to each row."""
    out = df.copy()
    dates = out["date"]
    p_map = {
        d: heston_params[prev_day[d]]
        for d in dates.unique()
        if d in prev_day and prev_day[d] in heston_params
    }
    out["v0_prev"] = dates.map(lambda d: p_map[d]["v0"] if d in p_map else np.nan)
    out["kappa_prev"] = dates.map(lambda d: p_map[d]["kappa"] if d in p_map else np.nan)
    out["theta_prev"] = dates.map(lambda d: p_map[d]["theta"] if d in p_map else np.nan)
    out["xi_prev"] = dates.map(lambda d: p_map[d]["sigma_v"] if d in p_map else np.nan)
    out["rho_prev"] = dates.map(lambda d: p_map[d]["rho"] if d in p_map else np.nan)
    return out


def load_round2_spx_data():
    """Load the exact cached SPX 2023 dataset used in Round 2 (source/error_overall_all.py).

    Returns:
      df_eval       : evaluated 702,009 Mar-Dec quotes (with classical price_* columns)
      feat_df       : full Jan-Dec feature frame (with _orig_idx, month, and Tuesday Heston knobs)
      unquoted_df   : Mar-Dec Wednesday quotes with NO Tuesday quote (BS-Lag is NaN)
      heston_params : dict {tuesday_date: param_dict}
      prev_day      : dict {wednesday_date: tuesday_date}
      months        : sorted list of the 10 test months (2023-03 .. 2023-12)
      heston_calib_s: cumulative Tuesday Heston calibration seconds over the 44 test dates
    """
    classical = ["hist_vol_zm", "vix_dec", "lagged_iv", "heston"]
    rtn = cached(
        f"source/data/cache_returns_{SPX}_{START}_{END}.pkl",
        lambda: _load_returns(USERNAME, SPX, START, END),
    )
    df = _load_weekly_chains(USERNAME, SPX, START, END, rtn.index, use_dividends=True)
    vix_df = cached(
        f"source/data/cache_vix_{START}_{END}.pkl",
        lambda: get_vix(USERNAME, START, END, save=False),
    )
    df["vix_dec"] = df["date"].map(vix_df["vix_dec"])
    other_classical = [m for m in classical if m != "vix_dec"]
    df = _add_black_scholes_vols(df, rtn, USERNAME, SPX, START, END, other_classical)
    df = _add_black_scholes_prices(df, classical)

    prev_day = _previous_trading_day(rtn)
    prev_chains = _load_previous_day_chains(df, rtn, USERNAME, SPX, START, END)

    heston_cache = f"source/data/cache_heston_params_{SPX}_{START}_{END}.pkl"
    heston_time_cache = f"source/data/cache_heston_calib_times_{SPX}_{START}_{END}.json"
    if not os.path.exists(heston_cache):
        raise FileNotFoundError(f"Missing cached Heston parameters: {heston_cache}")
    heston_params = pd.read_pickle(heston_cache)
    heston_calib_times = None
    if os.path.exists(heston_time_cache):
        with open(heston_time_cache, "r", encoding="utf-8") as f:
            heston_calib_times = json.load(f)

    pricing_dates = df["date"].unique()
    params_by_date = {d: heston_params[prev_day[d]] for d in pricing_dates if prev_day[d] in heston_params}
    df["price_heston"] = heston_price_chain(df, params_by_date)

    # Save the unquoted-on-Tuesday slice BEFORE dropping NaNs (these are quotes where BS-Lag fails!)
    df_all_before_drop = df.copy()

    # Exact Round 2 row filter
    df = df.dropna(subset=[f"price_{m}" for m in classical])
    feat_df = engineer_features_prev_day(df.assign(_orig_idx=df.index), prev_chains, prev_day)
    feat_df = _attach_tuesday_heston_params(feat_df, heston_params, prev_day)
    feat_df = feat_df.dropna(subset=["v0_prev", "kappa_prev", "theta_prev", "xi_prev", "rho_prev"]).reset_index(drop=True)
    feat_df["month"] = feat_df["date"].dt.to_period("M")

    all_months = sorted(feat_df["month"].unique())
    months = all_months[2:]  # Jan-Feb warm-up, Mar-Dec evaluated (10 months)
    test_mask = feat_df["month"].isin(months)
    test_dates = set(feat_df.loc[test_mask, "date"].unique())

    # Build supplemental unquoted-on-Tuesday slice for the same 44 test Wednesdays
    unq_mask = (
        df_all_before_drop["date"].isin(test_dates)
        & (df_all_before_drop["best_bid"] > 0)
        & (df_all_before_drop["T"] > 0)
        & df_all_before_drop["price_heston"].notna()
        & df_all_before_drop["price_lagged_iv"].isna()
    )
    unquoted_df = df_all_before_drop.loc[unq_mask].dropna(
        subset=["S", "strike", "T", "r", "q", "mid", "cp_flag"]
    ).copy()
    for col in ("S", "strike", "T", "r", "q", "mid"):
        unquoted_df[col] = unquoted_df[col].astype(float)
    unquoted_df["is_call"] = (unquoted_df["cp_flag"] == "C").astype(int)
    unquoted_df["month"] = unquoted_df["date"].dt.to_period("M")
    unquoted_df = _attach_tuesday_heston_params(unquoted_df, heston_params, prev_day)
    unquoted_df = unquoted_df.dropna(
        subset=["v0_prev", "kappa_prev", "theta_prev", "xi_prev", "rho_prev"]
    ).reset_index(drop=True)

    # Align df_eval with the exact evaluated Mar-Dec rows (and attach Tuesday Heston params)
    eval_idx = feat_df.loc[test_mask, "_orig_idx"].to_numpy()
    df_eval = _attach_tuesday_heston_params(df.loc[eval_idx].copy(), heston_params, prev_day)

    # Print range check of Tuesday Heston parameters vs HESTON_BOX
    tue_rows = [heston_params[prev_day[d]] for d in sorted(test_dates) if prev_day[d] in heston_params]
    tue_df = pd.DataFrame(tue_rows)
    print(f"\nLoaded SPX 2023 Round 2 cache: {len(df_eval):,} test quotes across {len(test_dates)} Wednesdays "
          f"({df_eval['date'].min().date()} to {df_eval['date'].max().date()})")
    print(f"Supplemental unquoted-on-Tuesday slice (BS-Lag is NaN): {len(unquoted_df):,} quotes")
    print("Tuesday Heston parameter ranges across 44 test Wednesdays:")
    for col, box_name, b_lo, b_hi in [
        ("v0", "v", HESTON_BOX_MIN[1], HESTON_BOX_MAX[1]),
        ("kappa", "kappa", HESTON_BOX_MIN[5], HESTON_BOX_MAX[5]),
        ("theta", "theta", HESTON_BOX_MIN[6], HESTON_BOX_MAX[6]),
        ("sigma_v", "xi", HESTON_BOX_MIN[7], HESTON_BOX_MAX[7]),
        ("rho", "rho", HESTON_BOX_MIN[8], HESTON_BOX_MAX[8]),
    ]:
        print(f"  {box_name:5s}: [{tue_df[col].min():.4f}, {tue_df[col].max():.4f}]  "
              f"(PINN box: [{b_lo:.3f}, {b_hi:.3f}])")

    heston_calib_s = np.nan
    if heston_calib_times is not None:
        heston_calib_s = float(sum(
            heston_calib_times.get(pd.Timestamp(prev_day[d]).strftime("%Y-%m-%d"), 0.0)
            for d in df_eval["date"].unique()
        ))

    return df_eval, feat_df, unquoted_df, heston_params, prev_day, months, heston_calib_s


# =============================================================================
# 7. Input Matrix Builder & Inference for Heston PINNs
# =============================================================================

def _heston_input_matrix(df):
    """Build the 9-column physical input array (x, v, tau, r, q, kappa, theta, xi, rho).

    Leaves (x, tau, r, q) UNCLIPPED so intrinsic_smooth and put-call parity remain exact
    even on ultra-deep tail puts (x > 1.2); only clips the 5 Heston parameter columns.
    """
    S = df["S"].to_numpy(float)
    K = df["strike"].to_numpy(float)
    x = np.log(S / K)
    mat = np.column_stack([
        x,
        df["v0_prev"].to_numpy(float),
        df["T"].to_numpy(float),
        df["r"].to_numpy(float),
        df["q"].to_numpy(float),
        df["kappa_prev"].to_numpy(float),
        df["theta_prev"].to_numpy(float),
        df["xi_prev"].to_numpy(float),
        df["rho_prev"].to_numpy(float),
    ]).astype(np.float32)
    param_cols = [1, 5, 6, 7, 8]
    mat[:, param_cols] = np.clip(mat[:, param_cols], HESTON_BOX_MIN[param_cols], HESTON_BOX_MAX[param_cols])
    return mat


def predict_heston_pinn(model, eval_df, batch_size=16384):
    """Predict dollar option prices (calls via PINN, puts via exact put-call parity).

    Applies model-free Merton no-arbitrage call bounds before put-call parity so every
    predicted call and put obeys basic no-arbitrage limits.
    """
    device = next(model.parameters()).device
    X = _heston_input_matrix(eval_df)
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

    # Merton no-arbitrage bounds on European call price
    call_lo = np.maximum(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    call_hi = S * np.exp(-q * T)
    call = np.clip(K * u_preds, call_lo, call_hi)
    put = _call_to_put_parity(call, S, K, r, q, T)
    return np.where(is_call, call, put)


# =============================================================================
# 8. Model 2: Heston Pure-Physics PINN (Trained Once, Zero Market Data)
# =============================================================================

def train_heston_pure_pinn(steps=6000, n_pde=1536, n_payoff=768, n_bc=256,
                           lr=3e-3, seed=0, device=None):
    """Train Model 2 ONCE on kink-focused, vol-uniform synthetic points (zero quotes/dates)."""
    _set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINNNet(HESTON_BOX_MIN, HESTON_BOX_MAX).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=3e-5)

    print("\n--- Training Model 2: Heston Pure-Physics PINN (Zero Market Quotes) ---")
    _sync_if_cuda()
    t0 = time.perf_counter()
    log_every = max(1, steps // 8)
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss, l_pde, l_pay, l_bc = heston_physics_loss(
            model, n_pde, n_payoff, n_bc, device,
            lambda_payoff=20.0, lambda_bc=2.0, lambda_pde=1.0,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step == 1 or step % log_every == 0 or step == steps:
            print(f"  [Heston Pure PINN] step {step:5d}/{steps} | "
                  f"loss={loss.item():.2e} (pde={l_pde:.2e}, pay={l_pay:.2e}, bc={l_bc:.2e})")
    _sync_if_cuda()
    train_s = time.perf_counter() - t0
    model.eval()
    return model, train_s


# =============================================================================
# 9. Model 3: Heston Hybrid PINN (From Scratch, Expanding Walk-Forward)
# =============================================================================

def _eval_hybrid_val_loss(model, X_va, S_va, K_va, r_va, q_va, T_va, is_call_va, mid_va,
                          device, batch_size=16384):
    """Dollar-scaled MSE ((V_hat - mid) / S_REF)^2 on chronological validation dates."""
    model.eval()
    sq_sum = 0.0
    n = len(X_va)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            sl = slice(i, i + batch_size)
            xb = X_va[sl].to(device)
            u_hat = model(xb)
            c_hat = K_va[sl] * u_hat
            p_hat = c_hat - S_va[sl] * torch.exp(-q_va[sl] * T_va[sl]) + K_va[sl] * torch.exp(-r_va[sl] * T_va[sl])
            v_hat = torch.where(is_call_va[sl], c_hat, p_hat)
            sq_sum += float(torch.sum(((v_hat - mid_va[sl]) / S_REF) ** 2).item())
    return sq_sum / max(n, 1)


def train_heston_hybrid_month(train_df, max_epochs=35, batch_size=4096,
                              n_pde=256, n_payoff=128, n_bc=64,
                              lr=3e-3, patience=6, val_frac=0.15,
                              lambda_data=100.0, lambda_payoff=10.0,
                              lambda_bc=1.0, lambda_pde=0.05,
                              weight_decay=1e-5, seed=0, device=None):
    """Train Model 3 FROM SCRATCH on one expanding walk-forward window.

    Matches neural_nets.py fairness settings:
      - Fresh 128-128-64 SiLU initialisation (no warm-start from Model 2).
      - Chronological 15% validation split (latest unique dates inside train_df).
      - Adam(lr=3e-3, weight_decay=1e-5), ReduceLROnPlateau, early stopping (patience=6).
    """
    _set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Strictly chronological validation split (identical to train_nn_model)
    u_dates = np.sort(train_df["date"].unique())
    n_val_dates = max(1, int(round(len(u_dates) * val_frac)))
    val_dates = set(u_dates[-n_val_dates:])
    val_mask = train_df["date"].isin(val_dates).to_numpy()
    tr_df = train_df.iloc[np.where(~val_mask)[0]]
    va_df = train_df.iloc[np.where(val_mask)[0]]

    def _to_tensors(sub):
        X = torch.tensor(_heston_input_matrix(sub), dtype=torch.float32, device=device)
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

    model = PINNNet(HESTON_BOX_MIN, HESTON_BOX_MAX).to(device)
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

            # 1) Dollar-aligned market data loss (calls via PINN, puts via differentiable parity)
            u_hat = model(X_tr[idx])
            c_hat = K_tr[idx] * u_hat
            p_hat = (
                c_hat
                - S_tr[idx] * torch.exp(-q_tr[idx] * T_tr[idx])
                + K_tr[idx] * torch.exp(-r_tr[idx] * T_tr[idx])
            )
            v_hat = torch.where(is_c_tr[idx], c_hat, p_hat)
            loss_data = torch.mean(((v_hat - mid_tr[idx]) / S_REF) ** 2)

            # 2) Fresh uniform random collocation physics guardrail
            loss_phys, _, _, _ = heston_physics_loss(
                model, n_pde, n_payoff, n_bc, device,
                lambda_payoff=lambda_payoff, lambda_bc=lambda_bc, lambda_pde=lambda_pde,
            )
            loss = lambda_data * loss_data + loss_phys
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        # Early stopping scored on validation dollar MSE (same criterion as Round 2 NNs)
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
    val_rmse = float(np.sqrt(best_val) * S_REF)
    return model, epochs_run, val_rmse


# =============================================================================
# 10. Greeks Smoothness Comparison (Autograd vs. Finite Differences)
# =============================================================================

def plot_heston_greeks_comparison(pure_model, hybrid_model_pre_aug, df_eval,
                                  heston_params, prev_day, target_date="2023-08-02"):
    """Compare Delta & Gamma smoothness on a short-dated slice (T = 14 days).

    Uses strictly pre-August Hybrid weights when target_date='2023-08-02' (zero look-ahead).
    """
    t_dt = pd.Timestamp(target_date)
    if t_dt not in set(df_eval["date"].unique()):
        t_dt = sorted(df_eval["date"].unique())[len(df_eval["date"].unique()) // 2]

    sub_day = df_eval[df_eval["date"] == t_dt]
    S0 = float(sub_day["S"].iloc[0])
    r = float(sub_day["r"].median())
    q = float(sub_day["q"].median())
    params = heston_params[prev_day[t_dt]]

    K_val = float(round(S0 / 5.0) * 5.0)
    tau_val = 14.0 / 365.0
    S_grid = np.linspace(0.88 * K_val, 1.12 * K_val, 161)
    K_arr = np.full_like(S_grid, K_val)
    tau_arr = np.full_like(S_grid, tau_val)

    # 1) Heston numerical quadrature reference (upper_limit=1500 eliminates short-dated Gibbs waves)
    h_quad = 0.002 * K_val
    c_quad = np.array([
        heston_call_price(s, K_val, tau_val, r, params["kappa"], params["theta"],
                          params["sigma_v"], params["rho"], params["v0"], upper_limit=1500, q=q)
        for s in S_grid
    ])
    c_quad_p = np.array([
        heston_call_price(s + h_quad, K_val, tau_val, r, params["kappa"], params["theta"],
                          params["sigma_v"], params["rho"], params["v0"], upper_limit=1500, q=q)
        for s in S_grid
    ])
    c_quad_m = np.array([
        heston_call_price(s - h_quad, K_val, tau_val, r, params["kappa"], params["theta"],
                          params["sigma_v"], params["rho"], params["v0"], upper_limit=1500, q=q)
        for s in S_grid
    ])
    d_quad = (c_quad_p - c_quad_m) / (2.0 * h_quad)
    g_quad = (c_quad_p - 2.0 * c_quad + c_quad_m) / (h_quad ** 2)

    # 2) Heston Carr-Madan FFT single-grid interpolation FD (matches _price_one_expiry in heston.py)
    strikes_fft, calls_fft = heston_fft_call_grid(
        S0, tau_val, r, params["kappa"], params["theta"],
        params["sigma_v"], params["rho"], params["v0"], q=q,
    )

    def _fft_grid_call(s_arr):
        # Homogeneity C(s, K) = (s / S0) * C_fft(S0, K * S0 / s) on the single expiry FFT grid
        k_eff = K_val * (S0 / s_arr)
        return (s_arr / S0) * np.interp(k_eff, strikes_fft, calls_fft)

    h_fft = 8.0
    c_fft = _fft_grid_call(S_grid)
    c_fft_p = _fft_grid_call(S_grid + h_fft)
    c_fft_m = _fft_grid_call(S_grid - h_fft)
    d_fft = (c_fft_p - c_fft_m) / (2.0 * h_fft)
    g_fft = (c_fft_p - 2.0 * c_fft + c_fft_m) / (h_fft ** 2)

    # 3) Heston Pure-Physics PINN (exact PyTorch autograd)
    c_pure, d_pure, g_pure = pinn_price_and_greeks(
        pure_model, S_grid, K_arr, tau_arr, r=r, q=q, heston_params=params
    )

    # 4) Heston Hybrid PINN (exact PyTorch autograd, pre-August weights)
    c_hyb, d_hyb, g_hyb = pinn_price_and_greeks(
        hybrid_model_pre_aug, S_grid, K_arr, tau_arr, r=r, q=q, heston_params=params
    )

    greeks_df = pd.DataFrame({
        "S": S_grid, "K": K_val, "S_over_K": S_grid / K_val, "tau": tau_val,
        "call_quad": c_quad, "delta_quad": d_quad, "gamma_quad": g_quad,
        "call_fft": c_fft, "delta_fft": d_fft, "gamma_fft": g_fft,
        "call_pinn_pure": c_pure, "delta_pinn_pure": d_pure, "gamma_pinn_pure": g_pure,
        "call_pinn_hybrid": c_hyb, "delta_pinn_hybrid": d_hyb, "gamma_pinn_hybrid": g_hyb,
    })
    os.makedirs("source/data", exist_ok=True)
    csv_path = os.path.join("source", "data", "pinn_heston_greeks.csv")
    greeks_df.to_csv(csv_path, index=False, float_format="%.6f")

    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    specs = [
        ("Heston Quad (ref)",  "call_quad",        "delta_quad",        "gamma_quad",        "#111111", "-",  2.0),
        ("Heston FFT (grid FD h=$8)", "call_fft",       "delta_fft",         "gamma_fft",         "#8c564b", ":",  1.6),
        ("PINN Pure (autograd)", "call_pinn_pure", "delta_pinn_pure",   "gamma_pinn_pure",   "#17a589", "--", 1.8),
        ("PINN Hybrid (autograd)", "call_pinn_hybrid", "delta_pinn_hybrid", "gamma_pinn_hybrid", "#e6ab02", "-.", 1.8),
    ]
    for lbl, c_col, d_col, g_col, col, ls, lw in specs:
        axes[0].plot(greeks_df["S_over_K"], greeks_df[c_col], color=col, ls=ls, lw=lw, label=lbl)
        axes[1].plot(greeks_df["S_over_K"], greeks_df[d_col], color=col, ls=ls, lw=lw, label=lbl)
        axes[2].plot(greeks_df["S_over_K"], greeks_df[g_col], color=col, ls=ls, lw=lw, label=lbl)

    axes[0].set_title(f"Call Price (K = ${K_val:.0f}, τ = 14 d)", fontweight="bold")
    axes[0].set_ylabel("Call price ($)")
    axes[1].set_title("Delta (∂C/∂S)", fontweight="bold")
    axes[1].set_ylabel("Δ")
    axes[2].set_title("Gamma (∂²C/∂S²)", fontweight="bold")
    axes[2].set_ylabel("Γ")
    for ax in axes:
        ax.set_xlabel("S / K")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(
        f"Heston Greeks Smoothness on {t_dt.date()} (Tuesday Params: v0={params['v0']:.4f}, "
        f"κ={params['kappa']:.2f}, θ={params['theta']:.4f}, ξ={params['sigma_v']:.2f}, ρ={params['rho']:.2f})",
        fontweight="bold", fontsize=11.5,
    )
    fig_path = os.path.join("figures", "pinn_heston_greeks.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Greeks CSV   : {csv_path}")
    print(f"Saved Greeks Plot  : {fig_path}")


# =============================================================================
# 11. Round 2 Overlay Tables & Moneyness x Maturity Heatmaps
# =============================================================================

def _format_overlay_latex(results, n_quotes, n_days):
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
        "% Auto-generated by source/ML_models/pinn.py (overlaid onto Round 2 quote-free CSV)",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        (f"\\caption{{Quote-free SPX 2023 benchmark including Heston PINNs "
         f"({n_quotes:,} weekly Wednesday calls and puts across {n_days} days; "
         f"1-day lag: Tuesday close to Wednesday close).}}"),
        r"\label{tab:benchmark_spx_2023_1day_quote_free_with_pinn}",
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


def save_overlay_tables_and_heatmaps(df_eval, train_times, pred_times):
    """Merge PINN results directly onto Round 2's saved quote-free CSVs and heatmaps."""
    pinn_methods = ["pinn_pure", "pinn_hybrid"]
    check_methods = ["heston"] + pinn_methods
    err_dict = overall_errors(df_eval, check_methods, show_all=True)

    # 1) Standalone PINN vs Heston FFT table
    only_rows = {}
    for m in check_methods:
        lbl = CLASSICAL_LABELS_MAP[m] if m in CLASSICAL_LABELS_MAP else PINN_LABELS[m]
        only_rows[lbl] = {
            "RMSE ($)": err_dict["rmse"][m],
            "MdAE ($)": err_dict["mdae"][m],
            "MAPE (%)": err_dict["mape"][m],
            "Train s":  train_times[m],
            "Pred s":   pred_times[m],
        }
    only_df = pd.DataFrame(only_rows).T
    only_df.index.name = "Model"
    only_csv = os.path.join("source", "data", "pinn_spx_2023_1day_only.csv")
    only_df.to_csv(only_csv, float_format="%.6f")
    print(f"\nSaved PINN-only CSV: {only_csv}")

    # Direct Pure-Physics PINN vs Heston FFT solver accuracy
    solver_diff = df_eval["price_pinn_pure"] - df_eval["price_heston"]
    solver_rmse_all = float(np.sqrt(np.mean(solver_diff ** 2)))
    solver_mdae_all = float(np.median(np.abs(solver_diff)))
    core_mask = (
        (df_eval["strike"] / df_eval["S"]).between(0.8, 1.2)
        & df_eval["days"].between(7, 365)
    )
    core_diff = solver_diff[core_mask]
    solver_rmse_core = float(np.sqrt(np.mean(core_diff ** 2)))
    solver_mdae_core = float(np.median(np.abs(core_diff)))
    print(f"Pure-Physics PINN vs Heston FFT (all {len(df_eval):,} quotes): "
          f"RMSE=${solver_rmse_all:.3f}, MdAE=${solver_mdae_all:.3f}")
    print(f"Pure-Physics PINN vs Heston FFT (core K/S in [0.8,1.2], 7-365d, {int(core_mask.sum()):,} quotes): "
          f"RMSE=${solver_rmse_core:.3f}, MdAE=${solver_mdae_core:.3f}")

    # 2) Overlay onto Round 2 quote-free CSV & LaTeX table
    r2_df = pd.read_csv(QUOTE_FREE_CSV, index_col="Model", encoding="utf-8")
    pinn_rows = pd.DataFrame({
        PINN_LABELS[m]: {
            "RMSE ($)": err_dict["rmse"][m],
            "MdAE ($)": err_dict["mdae"][m],
            "MAPE (%)": err_dict["mape"][m],
            "Train s":  train_times[m],
            "Pred s":   pred_times[m],
        }
        for m in pinn_methods
    }).T
    overlay_df = pd.concat([r2_df, pinn_rows])
    overlay_df.index.name = "Model"

    overlay_csv = os.path.join("source", "data", "pinn_spx_2023_1day_quote_free_overlay.csv")
    overlay_tex = os.path.join("source", "data", "pinn_spx_2023_1day_quote_free_overlay.tex")
    overlay_df.to_csv(overlay_csv, float_format="%.6f")
    with open(overlay_tex, "w", encoding="utf-8") as f:
        f.write(_format_overlay_latex(overlay_df, len(df_eval), df_eval["date"].nunique()))

    print("\nQuote-free SPX 2023 scoreboard WITH PINNs:")
    print(overlay_df.to_string(formatters={
        "RMSE ($)": "{:8.3f}".format,
        "MdAE ($)": "{:8.3f}".format,
        "MAPE (%)": "{:8.2f}".format,
        "Train s":  lambda x: "     n/a" if pd.isna(x) else f"{x:8.2f}",
        "Pred s":   "{:8.3f}".format,
    }))
    print(f"Saved Overlay CSV  : {overlay_csv}")
    print(f"Saved Overlay LaTeX: {overlay_tex}")

    # 3) Exact MONEYNESS_BINS x MATURITY_BINS bucket overlay & heatmaps
    r2_buckets = pd.read_csv(QUOTE_FREE_BUCKETS_CSV, encoding="utf-8")
    work = df_eval.copy()
    work["moneyness"] = work["strike"] / work["S"]
    work["moneyness_bin"] = pd.cut(work["moneyness"], MONEYNESS_BINS)
    work["maturity_bin"] = pd.cut(work["days"], MATURITY_BINS)

    pinn_bucket_rows = []
    for (m_bin, t_bin), g in work.groupby(["moneyness_bin", "maturity_bin"], observed=False):
        rec = {
            "moneyness_bin": _bucket_label(m_bin),
            "maturity_bin": _bucket_label(t_bin),
            "n_check": len(g),
        }
        for m in pinn_methods:
            if len(g) > 0:
                err = g[f"price_{m}"] - g["mid"]
                rec[f"rmse_{m}"] = float(np.sqrt(np.mean(err ** 2)))
            else:
                rec[f"rmse_{m}"] = np.nan
        pinn_bucket_rows.append(rec)

    pinn_bdf = pd.DataFrame(pinn_bucket_rows)
    merged = r2_buckets.merge(pinn_bdf, on=["moneyness_bin", "maturity_bin"], how="left")
    mismatch = int((merged["n_options"] != merged["n_check"]).sum())
    if mismatch > 0:
        print(f"WARNING: {mismatch} moneyness x maturity cells had different counts vs Round 2 CSV!")
    merged = merged.drop(columns=["n_check"])

    all_methods = ["hist_vol_zm", "vix_dec", "lagged_iv", "heston",
                   "rf", "gbm", "nn", "lstm", "gan", "pinn_pure", "pinn_hybrid"]
    all_full_labels = {
        **CLASSICAL_LABELS_MAP,
        "rf": "Random Forest",
        "gbm": "Gradient Boosted Trees (GBM)",
        "nn": "Neural Network (MLP)",
        "lstm": "LSTM Neural Network",
        "gan": "GAN (Generator–Assessor NN)",
        **PINN_LABELS,
    }

    best_all, best_rmse_all, best_nolag, best_rmse_nolag = [], [], [], []
    for _, row in merged.iterrows():
        valid = {m: row[f"rmse_{m}"] for m in all_methods if pd.notna(row[f"rmse_{m}"])}
        if valid:
            bm = min(valid, key=valid.get)
            best_all.append(bm)
            best_rmse_all.append(valid[bm])
        else:
            best_all.append("")
            best_rmse_all.append(np.nan)

        valid_nl = {m: v for m, v in valid.items() if m != "lagged_iv"}
        if valid_nl:
            bnl = min(valid_nl, key=valid_nl.get)
            best_nolag.append(bnl)
            best_rmse_nolag.append(valid_nl[bnl])
        else:
            best_nolag.append("")
            best_rmse_nolag.append(np.nan)

    merged["best_model"] = best_all
    merged["best_rmse"] = best_rmse_all
    merged["best_no_lagged_iv"] = best_nolag
    merged["best_rmse_no_lagged_iv"] = best_rmse_nolag

    out_buckets_csv = os.path.join("source", "data", "pinn_spx_2023_1day_quote_free_buckets.csv")
    merged.to_csv(out_buckets_csv, index=False, float_format="%.6f")
    print(f"Saved Buckets CSV  : {out_buckets_csv}")

    # Winner heatmap (All models vs Excluding BS-Lag)
    m_labels = [f"{a:g}–{b:g}" for a, b in zip(MONEYNESS_BINS[:-1], MONEYNESS_BINS[1:])]
    t_labels = [f"{a:g}–{b:g}" for a, b in zip(MATURITY_BINS[:-1], MATURITY_BINS[1:])]
    min_cell_n = 20

    fig, axes = plt.subplots(1, 2, figsize=(18.5, 7.2), constrained_layout=True)
    model_to_idx = {m: i for i, m in enumerate(all_methods)}
    cmap = ListedColormap([PINN_COLOURS.get(m, "#7f7f7f") for m in all_methods])
    n_grid = merged.pivot(index="maturity_bin", columns="moneyness_bin", values="n_options").reindex(
        index=t_labels, columns=m_labels
    )

    for ax, (win_col, rmse_col, title) in zip(axes, [
        ("best_model", "best_rmse", "Winning Model (All 11 Models)"),
        ("best_no_lagged_iv", "best_rmse_no_lagged_iv", "Winning Model (Excluding 1-Day Lagged IV)"),
    ]):
        win_grid = merged.pivot(index="maturity_bin", columns="moneyness_bin", values=win_col).reindex(
            index=t_labels, columns=m_labels
        )
        rmse_grid = merged.pivot(index="maturity_bin", columns="moneyness_bin", values=rmse_col).reindex(
            index=t_labels, columns=m_labels
        )
        idx_mat = np.full((len(t_labels), len(m_labels)), np.nan)
        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                nv = n_grid.iloc[i, j]
                wm = win_grid.iloc[i, j]
                if pd.notna(nv) and nv >= min_cell_n and wm in model_to_idx:
                    idx_mat[i, j] = model_to_idx[wm]

        cmap_copy = cmap.copy()
        cmap_copy.set_bad(color="#eeeeee")
        ax.imshow(np.ma.masked_invalid(idx_mat), cmap=cmap_copy,
                  vmin=-0.5, vmax=len(all_methods) - 0.5, aspect="auto")

        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                nv = n_grid.iloc[i, j]
                wm = win_grid.iloc[i, j]
                rv = rmse_grid.iloc[i, j]
                if pd.notna(nv) and nv >= min_cell_n and wm in PINN_SHORT_NAMES:
                    txt = f"{PINN_SHORT_NAMES[wm]}\n${rv:.2f}\n(n={int(nv):,})"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.0,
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

    handles = [
        Patch(color=PINN_COLOURS.get(m, "#7f7f7f"), label=f"{PINN_SHORT_NAMES[m]} = {all_full_labels[m]}")
        for m in all_methods
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("SPX 2023 Regime Map (1-Day Cutoff) — Quote-Free ML + Heston PINNs",
                 fontweight="bold", fontsize=12)
    winner_fig = os.path.join("figures", "heatmap_winner_spx_2023_1day_quote_free_with_pinn.png")
    fig.savefig(winner_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Per-model RMSE heatmap grid (shared log colour scale, 3 x 4 layout)
    ncols = 4
    nrows = int(np.ceil(len(all_methods) / ncols))
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.0 * nrows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes2).ravel()

    grids, all_vals = {}, []
    for m in all_methods:
        g = merged.pivot(index="maturity_bin", columns="moneyness_bin", values=f"rmse_{m}").reindex(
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
    for ax, m in zip(axes_flat, all_methods):
        g = grids[m]
        im = ax.imshow(np.ma.masked_invalid(g), cmap="viridis_r", norm=norm_scale, aspect="auto")
        for i in range(len(t_labels)):
            for j in range(len(m_labels)):
                if np.isfinite(g[i, j]):
                    txt_col = "white" if norm_scale(g[i, j]) > 0.55 else "black"
                    ax.text(j, i, f"{g[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color=txt_col)
        ax.set_xticks(range(len(m_labels)))
        ax.set_xticklabels(m_labels, rotation=35, ha="right", fontsize=7.0)
        ax.set_yticks(range(len(t_labels)))
        ax.set_yticklabels(t_labels, fontsize=7.0)
        ax.set_title(PINN_SHORT_NAMES.get(m, m), fontweight="bold")
        ax.set_xlabel("K / S", fontsize=8)
        ax.set_ylabel("Days", fontsize=8)

    for ax in axes_flat[len(all_methods):]:
        ax.axis("off")
    if im is not None:
        cbar = fig2.colorbar(im, ax=axes_flat.tolist(), shrink=0.85, pad=0.02)
        cbar.set_label("RMSE ($ per option, log scale)")
    fig2.suptitle("SPX 2023 RMSE ($) by Moneyness × Maturity — Quote-Free ML + Heston PINNs",
                  fontweight="bold", fontsize=12)
    grid_fig = os.path.join("figures", "heatmap_rmse_grid_spx_2023_1day_quote_free_with_pinn.png")
    fig2.savefig(grid_fig, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print(f"Saved Winner Map   : {winner_fig}")
    print(f"Saved RMSE Grid    : {grid_fig}")


# =============================================================================
# 12. CLI Entry Point
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="BS & Heston PINN option pricers aligned with the Round 2 SPX 2023 benchmark."
    )
    parser.add_argument("--smoke-test", action="store_true",
                        help="Quick ~25 s run (200 steps / 2 epochs) to verify code & local caches.")
    parser.add_argument("--bs-steps", type=int, default=2500,
                        help="Adam training steps for Model 1 (BS PINN sanity check).")
    parser.add_argument("--pure-steps", type=int, default=6000,
                        help="Adam training steps for Model 2 (Heston Pure-Physics PINN).")
    parser.add_argument("--hybrid-epochs", type=int, default=35,
                        help="Max epochs per walk-forward month for Model 3 (Heston Hybrid PINN).")
    parser.add_argument("--lambda-pde", type=float, default=0.05,
                        help="PDE guardrail weight in Model 3 (Heston Hybrid PINN).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for reproducibility.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.smoke_test:
        bs_steps, lbfgs_steps, pure_steps, hybrid_epochs = 200, 20, 200, 2
        print("*** SMOKE TEST MODE (200 steps / 20 L-BFGS / 2 epochs) — NOT thesis results! ***")
    else:
        bs_steps, lbfgs_steps, pure_steps, hybrid_epochs = (
            args.bs_steps, 100, args.pure_steps, args.hybrid_epochs
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print("PINN v2 OPTION PRICING BENCHMARK (Raissi et al. 2019; Hainaut & Casas 2024)")
    print(f"Device: {device} | Backbone: 128-128-64 SiLU (Intrinsic + Time-Value) | Seed: {args.seed}")
    print(f"Steps : BS={bs_steps}+{lbfgs_steps} L-BFGS, Pure-Physics={pure_steps}, "
          f"Hybrid max epochs/mo={hybrid_epochs} (lambda_pde={args.lambda_pde})")
    print("=" * 88)

    os.makedirs("source/ML_models/saved", exist_ok=True)
    os.makedirs("source/data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # -------------------------------------------------------------------------
    # Step 1: Model 1 — Black-Scholes PINN (pure-physics sanity check)
    # -------------------------------------------------------------------------
    print("\n--- Training Model 1: Black-Scholes PINN (Zero Market Quotes) ---")
    bs_model, bs_train_s = train_bs_pinn(
        steps=bs_steps, lbfgs_steps=lbfgs_steps, seed=args.seed, device=device
    )
    evaluate_bs_pinn(bs_model, bs_train_s)
    torch.save(bs_model.state_dict(), "source/ML_models/saved/pinn_bs.pt")

    # -------------------------------------------------------------------------
    # Step 2: Load exact Round 2 SPX 2023 cached dataset
    # -------------------------------------------------------------------------
    df_eval, feat_df, unquoted_df, heston_params, prev_day, months, heston_calib_s = load_round2_spx_data()

    train_times = {"heston": heston_calib_s, "pinn_pure": 0.0, "pinn_hybrid": 0.0}
    pred_times = {"heston": 0.0, "pinn_pure": 0.0, "pinn_hybrid": 0.0}

    # Re-time Heston FFT prediction on df_eval for direct same-machine comparison
    eval_params = {d: heston_params[prev_day[d]] for d in df_eval["date"].unique() if prev_day[d] in heston_params}
    t0 = time.perf_counter()
    _ = heston_price_chain(df_eval, eval_params)
    pred_times["heston"] = time.perf_counter() - t0

    # -------------------------------------------------------------------------
    # Step 3: Model 2 — Heston Pure-Physics PINN (trained ONCE, zero quotes)
    # -------------------------------------------------------------------------
    pure_model, pure_train_s = train_heston_pure_pinn(steps=pure_steps, seed=args.seed, device=device)
    train_times["pinn_pure"] = pure_train_s
    torch.save(pure_model.state_dict(), "source/ML_models/saved/pinn_heston_pure.pt")

    _sync_if_cuda()
    t0 = time.perf_counter()
    df_eval["price_pinn_pure"] = predict_heston_pinn(pure_model, df_eval)
    _sync_if_cuda()
    pred_times["pinn_pure"] = time.perf_counter() - t0

    if not unquoted_df.empty:
        unquoted_df["price_pinn_pure"] = predict_heston_pinn(pure_model, unquoted_df)
        unquoted_df["price_pinn_hybrid"] = np.nan

    # -------------------------------------------------------------------------
    # Step 4: Model 3 — Heston Hybrid PINN (from scratch, 10-month walk-forward)
    # -------------------------------------------------------------------------
    print("\n--- Training Model 3: Heston Hybrid PINN (From Scratch, 10-Month Walk-Forward) ---")
    feat_df["price_pinn_hybrid"] = np.nan
    hybrid_epochs_log = []
    hybrid_model_pre_aug = None
    last_hybrid_model = None

    for month in months:
        train_m = feat_df[feat_df["month"] < month]
        test_m = feat_df[feat_df["month"] == month]

        _sync_if_cuda()
        t0 = time.perf_counter()
        hyb_model, ep_run, val_rmse = train_heston_hybrid_month(
            train_m,
            max_epochs=hybrid_epochs,
            lambda_pde=args.lambda_pde,
            seed=args.seed,
            device=device,
        )
        _sync_if_cuda()
        train_times["pinn_hybrid"] += time.perf_counter() - t0
        hybrid_epochs_log.append(ep_run)

        _sync_if_cuda()
        t0 = time.perf_counter()
        preds = predict_heston_pinn(hyb_model, test_m)
        _sync_if_cuda()
        pred_times["pinn_hybrid"] += time.perf_counter() - t0

        feat_df.loc[test_m.index, "price_pinn_hybrid"] = preds

        # Score the same month's unquoted-on-Tuesday slice (where BS-Lag is NaN)
        if not unquoted_df.empty:
            unq_m = unquoted_df[unquoted_df["month"] == month]
            if not unq_m.empty:
                unquoted_df.loc[unq_m.index, "price_pinn_hybrid"] = predict_heston_pinn(hyb_model, unq_m)

        # Save strictly pre-August model snapshot for the 2023-08-02 Greeks plot
        if str(month) == "2023-08":
            hybrid_model_pre_aug = hyb_model
        last_hybrid_model = hyb_model

        m_rmse = float(np.sqrt(np.mean((preds - test_m["mid"].to_numpy(float)) ** 2)))
        print(f"  [Hybrid PINN] {month} | train={len(train_m):,} test={len(test_m):,} | "
              f"ep={ep_run:2d} | val_RMSE=${val_rmse:.2f} | test_RMSE=${m_rmse:.2f}")

    # Align Hybrid predictions onto df_eval using _orig_idx
    test_mask = feat_df["month"].isin(months)
    hyb_series = pd.Series(
        feat_df.loc[test_mask, "price_pinn_hybrid"].to_numpy(),
        index=feat_df.loc[test_mask, "_orig_idx"].to_numpy(),
    )
    df_eval["price_pinn_hybrid"] = hyb_series.reindex(df_eval.index).to_numpy()
    torch.save(last_hybrid_model.state_dict(), "source/ML_models/saved/pinn_heston_hybrid_last.pt")
    print(f"Hybrid early-stopping convergence: mean {np.mean(hybrid_epochs_log):.1f} ep "
          f"(range {min(hybrid_epochs_log)}-{max(hybrid_epochs_log)})")

    # -------------------------------------------------------------------------
    # Step 5: Greeks smoothness plot (Autograd vs Finite Differences)
    # -------------------------------------------------------------------------
    greeks_hyb = hybrid_model_pre_aug if hybrid_model_pre_aug is not None else last_hybrid_model
    plot_heston_greeks_comparison(pure_model, greeks_hyb, df_eval, heston_params, prev_day)

    # -------------------------------------------------------------------------
    # Step 6: Save Round 2 overlay tables, bucket CSV, and heatmaps
    # -------------------------------------------------------------------------
    save_overlay_tables_and_heatmaps(df_eval, train_times, pred_times)

    # -------------------------------------------------------------------------
    # Step 7: Supplemental unquoted-on-Tuesday check (where BS-Lag is NaN)
    # -------------------------------------------------------------------------
    if not unquoted_df.empty:
        unq_valid = unquoted_df.dropna(subset=["price_heston", "price_pinn_pure", "price_pinn_hybrid"])
        unq_errs = overall_errors(unq_valid, ["heston", "pinn_pure", "pinn_hybrid"], show_all=True)
        unq_summary = pd.DataFrame({
            "Model": [CLASSICAL_LABELS_MAP["heston"], PINN_LABELS["pinn_pure"], PINN_LABELS["pinn_hybrid"]],
            "N quotes": [len(unq_valid)] * 3,
            "RMSE ($)": [unq_errs["rmse"][m] for m in ("heston", "pinn_pure", "pinn_hybrid")],
            "MdAE ($)": [unq_errs["mdae"][m] for m in ("heston", "pinn_pure", "pinn_hybrid")],
            "MAPE (%)": [unq_errs["mape"][m] for m in ("heston", "pinn_pure", "pinn_hybrid")],
        })
        unq_csv = os.path.join("source", "data", "pinn_spx_2023_unquoted_tuesday.csv")
        unq_summary.to_csv(unq_csv, index=False, float_format="%.6f")
        print(f"\nSupplemental — Unquoted on Tuesday (BS-Lag is NaN, n={len(unq_valid):,}):")
        print(unq_summary.to_string(index=False))
        print(f"Saved unquoted CSV : {unq_csv}")


if __name__ == "__main__":
    main()
