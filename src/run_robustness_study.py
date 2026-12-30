"""Robustness and hyperparameter sensitivity study for DPC-WSINDy.

Strictly read-only with respect to existing shared files: imports helpers from
`dpc_wsindy.py` and reproduces Benchmark I & II parameters identically to
`run_benchmarks.py`.

Experiments:
  1A. Colored AR(1) displacement noise (Benchmark I, eta=0.25, rho in {0, 0.2, 0.4, 0.6}, N_MC=30)
      Comparing WSINDy, DPC-WSINDy (standard MAD), and DPC-WSINDy (AR(1)-calibrated MAD).
  1B. Non-Gaussian & 2%-outlier impulsive noise (Benchmark I, eta=0.25, N_MC=30)
      Models: Gaussian, Uniform, Laplace, Student-t(5), Gaussian + 2% +-5*sigma spikes.
      Comparing WSINDy, DPC-WSINDy (Hermite), and DPC-WSINDy (Hampel + Appell deg-4/5).
  1C. Hyperparameter sensitivity:
      - Benchmark I (eta=0.30, N_MC=20): test-function smoothness r in {4,5,6} x tau in {0.04..0.12}.
      - Benchmark II 2-DOF host-NES (eta=0.25, N_MC=25): cross-Gram IV shrinkage gamma in {0.0..1.0}.

Outputs:
  results/robustness_metrics.json
  results/robustness_cache.npz
  manuscript/figures/fig7_robustness_sensitivity.{pdf,png}
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import label, median_filter

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "src")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Read-only imports from existing core module
from dpc_wsindy import (
    PHI_INV_075,
    build_test_functions,
    estimate_sigma_mad,
    fit_lienard_oscillator,
    fit_nes_2dof,
    hermite_prob_scaled,
    pc_stqp,
    pc_stqp_gram,
    stlsq,
)


# ---------------------------------------------------------------------------
# Helpers matching run_benchmarks.py verbatim
# ---------------------------------------------------------------------------
def compute_f1_support(est: np.ndarray, true: np.ndarray, tol: float = 1e-2) -> float:
    p = np.abs(est) > tol
    g = np.abs(true) > tol
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 1.0


def hbm_residual_nes(Om, A, c1, k1, eps, cn, kn1, kn3, f0, kn2=0.0, kn5=0.0):
    """Exact 1-harmonic describing function residual for 2-DOF host-NES system."""
    K1 = (k1 - Om**2) + 1j * Om * c1
    k_eq = kn1 + 0.75 * kn3 * (A**2) + 0.625 * kn5 * (A**4)
    Zn = k_eq + 1j * Om * cn
    H = K1 * (1.0 - Zn / (Om**2)) + eps * Zn
    return (np.abs(H) ** 2) * (A**2) - f0**2


def extract_isola_stats(theta, eps, om_grid=None, a_grid=None):
    c1, k1, f0, cn, kn1, kn2, kn3, kn5 = theta
    if om_grid is None:
        om_grid = np.linspace(0.82, 1.15, 320)
    if a_grid is None:
        a_grid = np.linspace(0.0, 2.8, 520)
    OO, AA = np.meshgrid(om_grid, a_grid)
    R = hbm_residual_nes(OO, AA, c1, k1, eps, cn, kn1, kn3, f0, kn2, kn5)
    labeled, n_comp = label(R < 0)
    if n_comp < 2:
        return {"has_isola": False, "n_comp": int(n_comp), "peak_om": None, "peak_aw": None, "om_min": None, "om_max": None}
    best = None
    for k in range(1, n_comp + 1):
        ys, xs = np.where(labeled == k)
        if ys.min() > 5 and len(ys) > 100:
            if best is None or len(ys) > best[0]:
                best = (len(ys), ys, xs)
    if best is None:
        return {"has_isola": False, "n_comp": int(n_comp), "peak_om": None, "peak_aw": None, "om_min": None, "om_max": None}
    _, ys, xs = best
    idx_top = int(np.argmax(ys))
    return {
        "has_isola": True,
        "n_comp": int(n_comp),
        "peak_om": float(om_grid[xs[idx_top]]),
        "peak_aw": float(a_grid[ys[idx_top]]),
        "om_min": float(om_grid[xs.min()]),
        "om_max": float(om_grid[xs.max()]),
        "aw_min": float(a_grid[ys.min()]),
        "aw_max": float(a_grid[ys.max()]),
    }


# ---------------------------------------------------------------------------
# New estimators for Experiments 1A & 1B
# ---------------------------------------------------------------------------
def estimate_ar1_mad(y: np.ndarray) -> tuple[float, float, float]:
    """Blind AR(1)-calibrated second-difference MAD noise estimator.

    For stationary AR(1) noise eta_k = rho * eta_{k-1} + sqrt(1-rho^2)*eps_k:
      d2_k = y_{k+2} - 2*y_{k+1} + y_k
      Var(d2_k) = 2 * sigma^2 * (1 - rho) * (3 - rho)
      r1 = corr(d2[:-1], d2[1:]) satisfies rho^2 - (3 + 2*r1)*rho + (4 + 6*r1) = 0.
    Returns (sigma_ar1, rho_hat, r1_raw).
    """
    d2 = y[2:] - 2.0 * y[1:-1] + y[:-2]
    mad = float(np.median(np.abs(d2 - np.median(d2))))
    r1_raw = float(np.corrcoef(d2[:-1], d2[1:])[0, 1])
    if not np.isfinite(r1_raw):
        r1_raw = -2.0 / 3.0
    r1 = float(np.clip(r1_raw, -2.0 / 3.0, -0.505))
    b_coef = 3.0 + 2.0 * r1
    c_coef = 4.0 + 6.0 * r1
    disc = max(0.0, b_coef**2 - 4.0 * c_coef)
    rho_hat = float(np.clip((b_coef - np.sqrt(disc)) / 2.0, 0.0, 0.85))
    denom = float(PHI_INV_075) * np.sqrt(2.0 * (1.0 - rho_hat) * (3.0 - rho_hat))
    sigma_ar1 = mad / denom
    return sigma_ar1, rho_hat, r1_raw


def hampel_despike_5pt(y: np.ndarray, k_sigma: float = 4.5) -> tuple[np.ndarray, float, float]:
    """5-point local median despiking guard replacing ONLY |y - med5| > k_sigma * sigma_MAD."""
    sigma_mad = estimate_sigma_mad(y)
    y_med = median_filter(y, size=5, mode="nearest")
    mask = np.abs(y - y_med) > (k_sigma * sigma_mad)
    y_clean = y.copy()
    y_clean[mask] = y_med[mask]
    frac_flagged = float(np.mean(mask))
    return y_clean, sigma_mad, frac_flagged


def estimate_kappa4_d2(y_clean: np.ndarray, sigma_use: float) -> float:
    """Blind fourth-cumulant estimator from despiked second differences.

    For iid noise eta_k, kappa_4(d2) = (1^4 + (-2)^4 + 1^4)*kappa_4(eta) = 18*kappa_4(eta).
    Uses centered sample fourth cumulant (m4 - 3*m2^2)/18, clipped to
    [-1.5*sigma^4, 12.0*sigma^4] to accommodate Uniform (-1.2), Laplace (+3.0),
    and Student-t(5) (+6.0) while guarding against finite-sample tail spikes.
    """
    d2 = y_clean[2:] - 2.0 * y_clean[1:-1] + y_clean[:-2]
    d2_0 = d2 - np.median(d2)
    m2 = float(np.mean(d2_0**2))
    m4 = float(np.mean(d2_0**4))
    k4_raw = (m4 - 3.0 * (m2**2)) / 18.0
    s4 = float(sigma_use) ** 4
    return float(np.clip(k4_raw, -1.5 * s4, 12.0 * s4))


def lienard_constraints():
    """Passivity/coercivity bounds and inequalities matching dpc_wsindy.fit_lienard_oscillator."""
    bounds = [
        (None, None),  # k0
        (None, None),  # k1
        (None, None),  # k2
        (0.05, None),  # k3 >= 0.05
        (None, None),  # k4
        (0.0, None),   # k5 >= 0
        (None, None),  # c0
        (None, None),  # c1
        (0.02, None),  # c2 >= 0.02
        (None, None),  # c3
        (None, None),  # f1
        (None, None),  # f2
    ]
    rows_A, rows_r = [], []
    for xv in (-3.5, 3.5):
        r_d = np.zeros(12)
        r_d[6:10] = [-1.0, -xv, -xv**2, -xv**3]
        rows_A.append(r_d)
        rows_r.append(-0.1)
        r_k = np.zeros(12)
        r_k[1:6] = [-1.0, -xv, -xv**2, -xv**3, -xv**4]
        rows_A.append(r_k)
        rows_r.append(-0.2)
    return bounds, np.vstack(rows_A), np.array(rows_r)


def fit_lienard_custom(
    t: np.ndarray,
    x_obs: np.ndarray,
    u_cos: np.ndarray,
    u_sin: np.ndarray,
    sigma_override: float | None = None,
    kappa4_override: float = 0.0,
    p_smooth: int = 5,
    threshold: float = 0.06,
    debias: bool = True,
    constrained: bool = True,
) -> tuple[np.ndarray, float]:
    """Configurable DPC-WSINDy / WSINDy solver for Benchmark I."""
    dt = float(t[1] - t[0])
    if constrained or debias:
        half_widths = [
            max(12, int(round(0.55 / dt))),
            max(22, int(round(1.10 / dt))),
            max(36, int(round(1.85 / dt))),
        ]
    else:
        half_widths = [max(18, int(round(0.9 / dt)))]

    Phi, dPhi, ddPhi = build_test_functions(
        t, half_widths, p=p_smooth, n_centers_per_scale=55, deriv_norm=2
    )
    sigma_hat = estimate_sigma_mad(x_obs) if sigma_override is None else float(sigma_override)
    s_use = sigma_hat if debias else 0.0
    H = [hermite_prob_scaled(n, x_obs, s_use) for n in range(6)]
    if debias and kappa4_override != 0.0:
        # Appell polynomial degree-4 & degree-5 cumulant corrections for symmetric non-Gaussian noise
        H[4] = H[4] - kappa4_override
        H[5] = H[5] - 5.0 * kappa4_override * x_obs

    cols = [Phi @ H[q] for q in range(6)]
    cols += [-(dPhi @ H[p + 1]) / float(p + 1) for p in range(4)]
    cols += [-(Phi @ u_cos), -(Phi @ u_sin)]
    G = np.column_stack(cols)
    b = -(ddPhi @ x_obs)

    if not constrained:
        xi = stlsq(G, b, threshold=threshold, ridge=1e-7)
    else:
        bounds, ineq_A, ineq_rhs = lienard_constraints()
        xi = pc_stqp(
            G, b,
            bounds=bounds,
            ineq_A=ineq_A,
            ineq_rhs=ineq_rhs,
            threshold=threshold,
            ridge=1e-7,
            protect_idx=[3, 8],
        )
    return xi, sigma_hat


def fit_nes_gamma(
    t: np.ndarray,
    x1_obs: np.ndarray,
    x2_obs: np.ndarray,
    u_cos: np.ndarray,
    eps: float,
    gamma: float,
    threshold: float = 0.015,
) -> tuple[np.ndarray, float, float]:
    """DPC-WSINDy for 2-DOF host-NES parameterized by cross-Gram IV shrinkage gamma in [0, 1]."""
    dt = float(t[1] - t[0])
    s1 = estimate_sigma_mad(x1_obs)
    s2 = estimate_sigma_mad(x2_obs)
    sw = float(np.sqrt(s1**2 + s2**2))
    w_obs = x1_obs - x2_obs

    half_widths = [
        max(12, int(round(0.65 / dt))),
        max(20, int(round(1.25 / dt))),
        max(34, int(round(2.10 / dt))),
    ]
    hw_iv = [max(6, h // 2) for h in half_widths]
    Phi_e, dPhi_e, ddPhi_e = build_test_functions(t[::2], hw_iv, p=5, n_centers_per_scale=65, deriv_norm=2)
    Phi_o, dPhi_o, ddPhi_o = build_test_functions(t[1::2], hw_iv, p=5, n_centers_per_scale=65, deriv_norm=2)

    Ge_h = np.column_stack([-(dPhi_e @ x1_obs[::2]), Phi_e @ x1_obs[::2], -(Phi_e @ u_cos[::2])])
    Go_h = np.column_stack([-(dPhi_o @ x1_obs[1::2]), Phi_o @ x1_obs[1::2], -(Phi_o @ u_cos[1::2])])
    be_h = -(ddPhi_e @ (x1_obs[::2] + eps * x2_obs[::2]))
    bo_h = -(ddPhi_o @ (x1_obs[1::2] + eps * x2_obs[1::2]))
    Hh_raw = gamma * 0.5 * (Ge_h.T @ Go_h + Go_h.T @ Ge_h) + (1.0 - gamma) * 0.5 * (Ge_h.T @ Ge_h + Go_h.T @ Go_h)
    gh = 0.5 * (Ge_h.T @ bo_h + Go_h.T @ be_h)
    cn_h = np.sqrt(0.5 * (np.sum(Ge_h**2, axis=0) + np.sum(Go_h**2, axis=0)))
    th_h = pc_stqp_gram(
        Hh_raw, gh, cn_h,
        bounds=[(0.0, None), (0.1, None), (0.0, None)],
        threshold=0.0, ridge=1e-8, protect_idx=[0, 1, 2],
    )

    def _nes_Gb(Pp, dPp, ddPp, wv, x2v):
        H1 = hermite_prob_scaled(1, wv, sw)
        H2 = hermite_prob_scaled(2, wv, sw)
        H3 = hermite_prob_scaled(3, wv, sw)
        H5 = hermite_prob_scaled(5, wv, sw)
        return np.column_stack([dPp @ H1, -(Pp @ H1), -(Pp @ H2), -(Pp @ H3), -(Pp @ H5)]), -(ddPp @ x2v)

    Ge_n, be_n = _nes_Gb(Phi_e, dPhi_e, ddPhi_e, w_obs[::2], x2_obs[::2])
    Go_n, bo_n = _nes_Gb(Phi_o, dPhi_o, ddPhi_o, w_obs[1::2], x2_obs[1::2])
    Hn_raw = gamma * 0.5 * (Ge_n.T @ Go_n + Go_n.T @ Ge_n) + (1.0 - gamma) * 0.5 * (Ge_n.T @ Ge_n + Go_n.T @ Go_n)
    gn = 0.5 * (Ge_n.T @ bo_n + Go_n.T @ be_n)
    cn_n = np.sqrt(0.5 * (np.sum(Ge_n**2, axis=0) + np.sum(Go_n**2, axis=0)))
    bounds_n = [
        (0.0, None),   # cn >= 0
        (None, None),  # kn1
        (None, None),  # kn2
        (0.05, None),  # kn3 >= 0.05
        (0.0, None),   # kn5 >= 0
    ]
    th_n = pc_stqp_gram(
        Hn_raw, gn, cn_n,
        bounds=bounds_n,
        threshold=max(threshold, 0.12), ridge=1e-7, protect_idx=[0, 3],
    )
    return np.concatenate([th_h, th_n]), s1, s2


# ---------------------------------------------------------------------------
# Data generators for Benchmark I & II (matching run_benchmarks.py verbatim)
# ---------------------------------------------------------------------------
def simulate_benchmark_1():
    theta_true = np.array([
        0.0, -1.00, 0.25, 1.00, 0.0, 0.0,   # k0..k5
        -0.25, 0.0, 0.50, 0.0,              # c0..c3
        0.45, 0.35,                         # f1, f2
    ])
    w1, w2 = 0.85, 1.37
    dt = 0.02
    t = np.arange(0, 60.0, dt)
    u_cos = np.cos(w1 * t)
    u_sin = np.sin(w2 * t)

    def true_ode(ti, s):
        x, v = s
        k = theta_true[1] * x + theta_true[2] * x**2 + theta_true[3] * x**3
        c = theta_true[6] + theta_true[8] * x**2
        return [v, theta_true[10] * np.cos(w1 * ti) + theta_true[11] * np.sin(w2 * ti) - c * v - k]

    sol = solve_ivp(true_ode, (t[0], t[-1]), [0.4, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    return t, sol.y[0], u_cos, u_sin, theta_true


def simulate_benchmark_2():
    eps = 0.05
    c1, k1, f0, cn, kn1, kn2, kn3, kn5 = 0.005, 1.0, 0.050, 0.20, 0.0, 0.0, 1.0, 0.0
    theta_true = np.array([c1, k1, f0, cn, kn1, kn2, kn3, kn5])
    dt = 0.02
    t = np.arange(0, 200.0, dt)
    f_train_amp = 0.085
    u_train_fn = lambda ti: f_train_amp * (np.cos(0.92 * ti) + 0.8 * np.cos(1.03 * ti) + 0.5 * np.sin(0.79 * ti))
    u_train = u_train_fn(t)

    def ode_train(ti, s):
        x1, v1, x2, v2 = s
        w = x1 - x2
        fnl = cn * (v1 - v2) + kn1 * w + kn3 * w**3
        return [v1, u_train_fn(ti) - c1 * v1 - k1 * x1 - eps * fnl, v2, fnl]

    sol = solve_ivp(ode_train, (t[0], t[-1]), [0.25, 0.0, -1.35, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    return t, sol.y[0], sol.y[2], u_train, eps, theta_true


def generate_ar1_noise(rng: np.random.Generator, n: int, rho: float, sigma: float, burn_in: int = 500) -> np.ndarray:
    if rho == 0.0:
        eta = rng.normal(0.0, 1.0, size=n)
    else:
        total = n + burn_in
        eps = rng.normal(0.0, 1.0, size=total)
        buf = np.empty(total, dtype=float)
        coef = np.sqrt(1.0 - rho**2)
        val = eps[0]
        buf[0] = val
        for k in range(1, total):
            val = rho * val + coef * eps[k]
            buf[k] = val
        eta = buf[burn_in:]
    eta = eta - np.mean(eta)
    return eta * (sigma / float(np.std(eta)))


def generate_nongaussian_noise(rng: np.random.Generator, n: int, kind: str, sigma: float) -> tuple[np.ndarray, float]:
    """Generate noise realization for Experiment 1B and return (eta, realized_rms)."""
    if kind == "Gaussian":
        eta = rng.normal(0.0, 1.0, size=n)
        eta = (eta - np.mean(eta)) * (sigma / float(np.std(eta)))
    elif kind == "Uniform":
        eta = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=n)
        eta = (eta - np.mean(eta)) * (sigma / float(np.std(eta)))
    elif kind == "Laplace":
        eta = rng.laplace(0.0, 1.0 / np.sqrt(2.0), size=n)
        eta = (eta - np.mean(eta)) * (sigma / float(np.std(eta)))
    elif kind == "Student-t(5)":
        eta = rng.standard_t(df=5, size=n)
        eta = (eta - np.mean(eta)) * (sigma / float(np.std(eta)))
    elif kind == "Gauss+2% spikes":
        eta = rng.normal(0.0, sigma, size=n)
        n_spikes = max(1, int(round(0.02 * n)))
        idx = rng.choice(n, size=n_spikes, replace=False)
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_spikes)
        eta[idx] += signs * (5.0 * sigma)
    else:
        raise ValueError(f"Unknown noise kind: {kind}")
    rms = float(np.sqrt(np.mean(eta**2)))
    return eta, rms


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------
def run_exp_1a(rng: np.random.Generator, t, x_true, u_cos, u_sin, theta_true):
    print("\n--- Experiment 1A: Colored AR(1) Noise (Benchmark I, eta=0.25, N_MC=30) ---")
    std_x = float(np.std(x_true))
    eta_lvl = 0.25
    sigma_true = eta_lvl * std_x
    rhos = [0.0, 0.2, 0.4, 0.6]
    n_mc = 30
    methods = ["WSINDy", "DPC-WSINDy", "DPC-WSINDy (AR1-MAD)"]
    th_norm = float(np.linalg.norm(theta_true))

    out = {
        "eta": eta_lvl,
        "sigma_true": sigma_true,
        "rhos": rhos,
        "n_mc": n_mc,
        "methods": {m: {"err_mean": [], "err_std": [], "f1_mean": [], "f1_std": []} for m in methods},
        "diagnostics": {
            "rho_hat_mean": [],
            "rho_hat_std": [],
            "r1_raw_mean": [],
            "r1_raw_std": [],
            "sigma_mad_mean": [],
            "sigma_mad_std": [],
            "sigma_ar1_mean": [],
            "sigma_ar1_std": [],
            "pct_r1_clipped_low": [],
            "pct_r1_clipped_high": [],
            "pct_rho_clipped_high": [],
        },
    }

    for rho in rhos:
        errs = {m: [] for m in methods}
        f1s = {m: [] for m in methods}
        rho_hats, r1_raws, s_mads, s_ar1s = [], [], [], []
        n_clip_lo, n_clip_hi, n_rho_hi = 0, 0, 0

        for _ in range(n_mc):
            noise = generate_ar1_noise(rng, len(x_true), rho=rho, sigma=sigma_true, burn_in=500)
            x_obs = x_true + noise
            s_mad = estimate_sigma_mad(x_obs)
            s_ar1, rho_hat, r1_raw = estimate_ar1_mad(x_obs)
            rho_hats.append(rho_hat)
            r1_raws.append(r1_raw)
            s_mads.append(s_mad)
            s_ar1s.append(s_ar1)
            if r1_raw < -2.0 / 3.0:
                n_clip_lo += 1
            if r1_raw > -0.505:
                n_clip_hi += 1
            if rho_hat >= 0.85 - 1e-12:
                n_rho_hi += 1

            th_ws, _ = fit_lienard_oscillator(t, x_obs, u_cos, u_sin, method="WSINDy", threshold=0.06)
            th_dpc, _ = fit_lienard_oscillator(t, x_obs, u_cos, u_sin, method="DPC-WSINDy", threshold=0.06)
            th_ar1, _ = fit_lienard_custom(
                t, x_obs, u_cos, u_sin,
                sigma_override=s_ar1, kappa4_override=0.0,
                p_smooth=5, threshold=0.06, debias=True, constrained=True,
            )
            for m, th in zip(methods, (th_ws, th_dpc, th_ar1)):
                errs[m].append(min(float(np.linalg.norm(th - theta_true) / th_norm), 10.0))
                f1s[m].append(compute_f1_support(th, theta_true, tol=1e-2))

        for m in methods:
            out["methods"][m]["err_mean"].append(float(np.mean(errs[m])))
            out["methods"][m]["err_std"].append(float(np.std(errs[m])))
            out["methods"][m]["f1_mean"].append(float(np.mean(f1s[m])))
            out["methods"][m]["f1_std"].append(float(np.std(f1s[m])))

        d = out["diagnostics"]
        d["rho_hat_mean"].append(float(np.mean(rho_hats)))
        d["rho_hat_std"].append(float(np.std(rho_hats)))
        d["r1_raw_mean"].append(float(np.mean(r1_raws)))
        d["r1_raw_std"].append(float(np.std(r1_raws)))
        d["sigma_mad_mean"].append(float(np.mean(s_mads)))
        d["sigma_mad_std"].append(float(np.std(s_mads)))
        d["sigma_ar1_mean"].append(float(np.mean(s_ar1s)))
        d["sigma_ar1_std"].append(float(np.std(s_ar1s)))
        d["pct_r1_clipped_low"].append(100.0 * n_clip_lo / n_mc)
        d["pct_r1_clipped_high"].append(100.0 * n_clip_hi / n_mc)
        d["pct_rho_clipped_high"].append(100.0 * n_rho_hi / n_mc)

        print(
            f"  rho={rho:.1f} | rho_hat={np.mean(rho_hats):.3f}+-{np.std(rho_hats):.3f} "
            f"| s_mad={np.mean(s_mads):.4f}, s_ar1={np.mean(s_ar1s):.4f} (true={sigma_true:.4f}) "
            f"| WS={np.mean(errs['WSINDy'])*100:5.2f}%, DPC={np.mean(errs['DPC-WSINDy'])*100:5.2f}%, "
            f"AR1={np.mean(errs['DPC-WSINDy (AR1-MAD)'])*100:5.2f}% "
            f"| F1: {np.mean(f1s['WSINDy']):.2f}/{np.mean(f1s['DPC-WSINDy']):.2f}/{np.mean(f1s['DPC-WSINDy (AR1-MAD)']):.2f}"
        )
    return out


def run_exp_1b(rng: np.random.Generator, t, x_true, u_cos, u_sin, theta_true):
    print("\n--- Experiment 1B: Non-Gaussian & Outlier Noise (Benchmark I, eta=0.25, N_MC=30) ---")
    std_x = float(np.std(x_true))
    eta_lvl = 0.25
    sigma_true = eta_lvl * std_x
    kinds = ["Gaussian", "Uniform", "Laplace", "Student-t(5)", "Gauss+2% spikes"]
    theo_ex_kurt = {
        "Gaussian": 0.0,
        "Uniform": -1.2,
        "Laplace": 3.0,
        "Student-t(5)": 6.0,
        "Gauss+2% spikes": None,
    }
    n_mc = 30
    methods = ["WSINDy", "DPC-WSINDy", "DPC-WSINDy (Hampel/Appell)"]
    th_norm = float(np.linalg.norm(theta_true))

    out = {
        "eta": eta_lvl,
        "sigma_true": sigma_true,
        "noise_models": kinds,
        "n_mc": n_mc,
        "hampel_k_sigma": 4.5,
        "hampel_window": 5,
        "kappa4_formula": "clip((m4(d2_c) - 3*m2(d2_c)^2)/18, -1.5*sigma^4, 12.0*sigma^4)",
        "spike_note": "For 'Gauss+2% spikes', 2% randomly selected samples receive +-5*sigma impulses on top of N(0, sigma^2).",
        "methods": {m: {"err_mean": [], "err_std": [], "f1_mean": [], "f1_std": []} for m in methods},
        "diagnostics": {
            "realized_rms_mean": [],
            "sigma_mad_mean": [],
            "hampel_flagged_pct_mean": [],
            "k4_hat_norm_mean": [],
            "k4_hat_norm_std": [],
            "theo_excess_kurtosis": [theo_ex_kurt[k] for k in kinds],
        },
    }

    for kind in kinds:
        errs = {m: [] for m in methods}
        f1s = {m: [] for m in methods}
        rms_list, smad_list, flag_list, k4n_list = [], [], [], []

        for _ in range(n_mc):
            noise, rms = generate_nongaussian_noise(rng, len(x_true), kind=kind, sigma=sigma_true)
            x_obs = x_true + noise
            rms_list.append(rms)

            # Standard methods on raw x_obs
            th_ws, _ = fit_lienard_oscillator(t, x_obs, u_cos, u_sin, method="WSINDy", threshold=0.06)
            th_dpc, smad = fit_lienard_oscillator(t, x_obs, u_cos, u_sin, method="DPC-WSINDy", threshold=0.06)

            # Hampel 5-point despiking + Appell deg-4/5 cumulant correction
            x_clean, s_mad_h, frac_flag = hampel_despike_5pt(x_obs, k_sigma=4.5)
            s_clean = estimate_sigma_mad(x_clean)
            k4_hat = estimate_kappa4_d2(x_clean, s_clean)
            th_ha, _ = fit_lienard_custom(
                t, x_clean, u_cos, u_sin,
                sigma_override=s_clean, kappa4_override=k4_hat,
                p_smooth=5, threshold=0.06, debias=True, constrained=True,
            )

            smad_list.append(smad)
            flag_list.append(100.0 * frac_flag)
            k4n_list.append(k4_hat / (s_clean**4) if s_clean > 0 else 0.0)

            for m, th in zip(methods, (th_ws, th_dpc, th_ha)):
                errs[m].append(min(float(np.linalg.norm(th - theta_true) / th_norm), 10.0))
                f1s[m].append(compute_f1_support(th, theta_true, tol=1e-2))

        for m in methods:
            out["methods"][m]["err_mean"].append(float(np.mean(errs[m])))
            out["methods"][m]["err_std"].append(float(np.std(errs[m])))
            out["methods"][m]["f1_mean"].append(float(np.mean(f1s[m])))
            out["methods"][m]["f1_std"].append(float(np.std(f1s[m])))

        d = out["diagnostics"]
        d["realized_rms_mean"].append(float(np.mean(rms_list)))
        d["sigma_mad_mean"].append(float(np.mean(smad_list)))
        d["hampel_flagged_pct_mean"].append(float(np.mean(flag_list)))
        d["k4_hat_norm_mean"].append(float(np.mean(k4n_list)))
        d["k4_hat_norm_std"].append(float(np.std(k4n_list)))

        print(
            f"  {kind:16s} | rms={np.mean(rms_list):.4f}, flag={np.mean(flag_list):.2f}%, k4/s4={np.mean(k4n_list):+.2f} "
            f"| WS={np.mean(errs['WSINDy'])*100:5.2f}%, DPC={np.mean(errs['DPC-WSINDy'])*100:5.2f}%, "
            f"H/A={np.mean(errs['DPC-WSINDy (Hampel/Appell)'])*100:5.2f}% "
            f"| F1: {np.mean(f1s['WSINDy']):.2f}/{np.mean(f1s['DPC-WSINDy']):.2f}/{np.mean(f1s['DPC-WSINDy (Hampel/Appell)']):.2f}"
        )
    return out


def run_exp_1c_b1(rng: np.random.Generator, t, x_true, u_cos, u_sin, theta_true):
    print("\n--- Experiment 1C-I: Hyperparameter Sensitivity (Benchmark I, eta=0.30, N_MC=20) ---")
    std_x = float(np.std(x_true))
    eta_lvl = 0.30
    sigma_true = eta_lvl * std_x
    r_vals = [4, 5, 6]
    tau_vals = [0.04, 0.06, 0.08, 0.10, 0.12]
    n_mc = 20
    th_norm = float(np.linalg.norm(theta_true))

    # Pre-generate paired realizations so comparisons across (r, tau) are paired
    x_obs_trials = [x_true + rng.normal(0.0, sigma_true, size=len(x_true)) for _ in range(n_mc)]

    grid_err_mean = np.zeros((len(r_vals), len(tau_vals)), dtype=float)
    grid_err_std = np.zeros((len(r_vals), len(tau_vals)), dtype=float)
    grid_f1_mean = np.zeros((len(r_vals), len(tau_vals)), dtype=float)
    grid_f1_std = np.zeros((len(r_vals), len(tau_vals)), dtype=float)

    for ir, r in enumerate(r_vals):
        for it, tau in enumerate(tau_vals):
            errs, f1s = [], []
            for x_obs in x_obs_trials:
                th_hat, _ = fit_lienard_custom(
                    t, x_obs, u_cos, u_sin,
                    p_smooth=r, threshold=tau, debias=True, constrained=True,
                )
                errs.append(min(float(np.linalg.norm(th_hat - theta_true) / th_norm), 10.0))
                f1s.append(compute_f1_support(th_hat, theta_true, tol=1e-2))
            grid_err_mean[ir, it] = float(np.mean(errs))
            grid_err_std[ir, it] = float(np.std(errs))
            grid_f1_mean[ir, it] = float(np.mean(f1s))
            grid_f1_std[ir, it] = float(np.std(f1s))
        print(
            f"  r={r} (C^{r-1}) | " + " | ".join(
                f"tau={tau:.2f}: {grid_err_mean[ir, it]*100:5.2f}% (F1={grid_f1_mean[ir, it]:.2f})"
                for it, tau in enumerate(tau_vals)
            )
        )

    return {
        "eta": eta_lvl,
        "n_mc": n_mc,
        "r_values": r_vals,
        "tau_values": tau_vals,
        "grid_err_mean": grid_err_mean.tolist(),
        "grid_err_std": grid_err_std.tolist(),
        "grid_f1_mean": grid_f1_mean.tolist(),
        "grid_f1_std": grid_f1_std.tolist(),
        "slice_r_at_tau006": {
            "r_values": r_vals,
            "err_mean": grid_err_mean[:, tau_vals.index(0.06)].tolist(),
            "err_std": grid_err_std[:, tau_vals.index(0.06)].tolist(),
            "f1_mean": grid_f1_mean[:, tau_vals.index(0.06)].tolist(),
        },
        "slice_tau_at_r5": {
            "tau_values": tau_vals,
            "err_mean": grid_err_mean[r_vals.index(5), :].tolist(),
            "err_std": grid_err_std[r_vals.index(5), :].tolist(),
            "f1_mean": grid_f1_mean[r_vals.index(5), :].tolist(),
        },
    }


def run_exp_1c_b2(rng: np.random.Generator, t, x1_true, x2_true, u_train, eps, theta_true):
    print("\n--- Experiment 1C-II: Cross-Gram IV Shrinkage gamma (Benchmark II NES, eta=0.25, N_MC=25) ---")
    std1, std2 = float(np.std(x1_true)), float(np.std(x2_true))
    eta_lvl = 0.25
    gammas = [0.0, 0.50, 0.75, 0.85, 0.90, 0.95, 1.00]
    n_mc = 25
    f0 = float(theta_true[2])
    th_compare = theta_true.copy()
    th_compare[2] = 1.0
    th_norm = float(np.linalg.norm(th_compare))

    om_grid = np.linspace(0.82, 1.15, 320)
    a_grid = np.linspace(0.0, 2.8, 520)
    true_isola = extract_isola_stats(theta_true, eps, om_grid, a_grid)

    # Pre-generate paired realizations for clean gamma sweep
    trials = [
        (
            x1_true + rng.normal(0.0, eta_lvl * std1, size=len(x1_true)),
            x2_true + rng.normal(0.0, eta_lvl * std2, size=len(x2_true)),
        )
        for _ in range(n_mc)
    ]

    err_mean, err_std, f1_mean, f1_std, iso_rate = [], [], [], [], []
    for g in gammas:
        errs, f1s = [], []
        hits = 0
        for x1_obs, x2_obs in trials:
            th_hat, _, _ = fit_nes_gamma(t, x1_obs, x2_obs, u_train, eps=eps, gamma=g, threshold=0.015)
            errs.append(min(float(np.linalg.norm(th_hat - th_compare) / th_norm), 5.0))
            f1s.append(compute_f1_support(th_hat, th_compare, tol=5e-3))
            th_frc = th_hat.copy()
            th_frc[2] = f0
            ist = extract_isola_stats(th_frc, eps, om_grid, a_grid)
            if ist["has_isola"]:
                om_err = abs(ist["peak_om"] - true_isola["peak_om"])
                aw_err = abs(ist["peak_aw"] - true_isola["peak_aw"]) / true_isola["peak_aw"]
                if om_err < 0.08 and aw_err < 0.45 and ist["aw_min"] > 0.70:
                    hits += 1
        err_mean.append(float(np.mean(errs)))
        err_std.append(float(np.std(errs)))
        f1_mean.append(float(np.mean(f1s)))
        f1_std.append(float(np.std(f1s)))
        iso_rate.append(float(hits / n_mc))
        print(
            f"  gamma={g:.2f} | E_xi={np.mean(errs)*100:5.2f}%+-{np.std(errs)*100:4.2f}% "
            f"| F1={np.mean(f1s):.3f} | isola={hits}/{n_mc} ({100.0*hits/n_mc:5.1f}%)"
        )

    return {
        "eta": eta_lvl,
        "n_mc": n_mc,
        "gammas": gammas,
        "err_mean": err_mean,
        "err_std": err_std,
        "f1_mean": f1_mean,
        "f1_std": f1_std,
        "isola_rate": iso_rate,
        "isola_pct": [100.0 * v for v in iso_rate],
    }


# ---------------------------------------------------------------------------
# Figure 7: Publication-quality double-column compliant 2x2 figure
# ---------------------------------------------------------------------------
def generate_fig7(metrics: dict):
    MM_TO_IN = 1.0 / 25.4
    W_DOUBLE = 174.0 * MM_TO_IN  # 6.85 in

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.3,
        "axes.titleweight": "regular",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#333333",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.9,
        "legend.frameon": True,
        "legend.edgecolor": "#CBD5E1",
        "legend.facecolor": "#FFFFFF",
        "legend.framealpha": 0.95,
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    COL = {
        "True": "#1A1A1A",
        "DPC-WSINDy": "#005AB5",
        "Variant": "#009E73",
        "WSINDy": "#D9822B",
        "SINDy": "#C53030",
        "Accent": "#6B46C1",
    }

    def style_open(ax, hide_right=True):
        ax.spines["top"].set_visible(False)
        ax.tick_params(top=False)
        if hide_right:
            ax.spines["right"].set_visible(False)
            ax.tick_params(right=False)

    def panel_tag(ax, letter: str, dx: float = -0.16, dy: float = 1.05):
        ax.text(dx, dy, letter, transform=ax.transAxes,
                fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111")

    fig = plt.figure(figsize=(W_DOUBLE, 5.05))
    gs = gridspec.GridSpec(2, 2, hspace=0.44, wspace=0.33,
                           left=0.08, right=0.925, top=0.915, bottom=0.10)

    # --- Panel (a): Colored AR(1) noise ---
    ax = fig.add_subplot(gs[0, 0])
    style_open(ax)
    e1a = metrics["exp_1a_ar1"]
    rhos = np.array(e1a["rhos"])
    for m, col, ls, mkr, lbl in [
        ("WSINDy", COL["WSINDy"], "--", "^", "Standard WSINDy"),
        ("DPC-WSINDy", COL["DPC-WSINDy"], "-", "o", "DPC-WSINDy (std. MAD)"),
        ("DPC-WSINDy (AR1-MAD)", COL["Variant"], "-.", "D", "DPC-WSINDy (AR1-MAD)"),
    ]:
        mu = np.array(e1a["methods"][m]["err_mean"]) * 100.0
        sd = np.array(e1a["methods"][m]["err_std"]) * 100.0
        ax.plot(rhos, mu, color=col, ls=ls, marker=mkr, lw=1.45, ms=4.2, label=lbl)
        ax.fill_between(rhos, np.maximum(mu - sd, 0.0), mu + sd, color=col, alpha=0.11, lw=0)
    ax.set_xticks(rhos)
    ax.set_xlim(-0.03, 0.63)
    ymax_a = max(
        (np.array(e1a["methods"][m]["err_mean"]) + np.array(e1a["methods"][m]["err_std"])).max() * 100.0
        for m in e1a["methods"]
    )
    ax.set_ylim(0.0, ymax_a * 1.18)
    ax.set_xlabel(r"AR(1) autocorrelation $\rho$")
    ax.set_ylabel(r"Relative error $E_\xi$ (%)")
    ax.set_title(rf"Colored AR(1) noise ($\eta=25\%$, $N_{{\mathrm{{MC}}}}={e1a['n_mc']}$)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.1, handlelength=1.9, borderpad=0.30)
    panel_tag(ax, "a", dx=-0.16, dy=1.05)

    # --- Panel (b): Non-Gaussian & 2%-outlier grouped bars ---
    ax = fig.add_subplot(gs[0, 1])
    style_open(ax)
    e1b = metrics["exp_1b_nongaussian"]
    models = e1b["noise_models"]
    short_labels = ["Gauss.", "Unif.", "Lapl.", "Stud.-t\n(df=5)", "Gauss.+\n2% spikes"]
    xp = np.arange(len(models))
    w = 0.255
    bar_specs = [
        ("WSINDy", -w, COL["WSINDy"], "WSINDy"),
        ("DPC-WSINDy", 0.0, COL["DPC-WSINDy"], "DPC-WSINDy"),
        ("DPC-WSINDy (Hampel/Appell)", w, COL["Variant"], "Hampel/Appell"),
    ]
    ymax_b = 0.0
    for m, offset, col, lbl in bar_specs:
        mu = np.array(e1b["methods"][m]["err_mean"]) * 100.0
        sd = np.array(e1b["methods"][m]["err_std"]) * 100.0
        ymax_b = max(ymax_b, float(np.max(mu + sd)))
        ax.bar(
            xp + offset, mu, width=w, color=col, edgecolor="#111111", lw=0.35,
            yerr=sd, capsize=1.6, error_kw=dict(lw=0.6, ecolor="#333333"),
            label=lbl, zorder=3,
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(short_labels, fontsize=6.5)
    ax.set_ylim(0.0, ymax_b * 1.24)
    ax.set_ylabel(r"Relative error $E_\xi$ (%)")
    ax.set_title(rf"Non-Gaussian & spikes ($\eta=25\%$, $N_{{\mathrm{{MC}}}}={e1b['n_mc']}$)")
    ax.grid(True, axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=6.0, ncol=2, handlelength=1.4, columnspacing=0.8, borderpad=0.28)
    panel_tag(ax, "b", dx=-0.16, dy=1.05)

    # --- Panel (c): Benchmark II cross-Gram IV shrinkage gamma trade-off ---
    ax = fig.add_subplot(gs[1, 0])
    style_open(ax, hide_right=False)
    e2 = metrics["exp_1c_b2_gamma"]
    gammas = np.array(e2["gammas"])
    iso_pct = np.array(e2["isola_pct"])
    f1_vals = np.array(e2["f1_mean"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(COL["Variant"])
    ax2.spines["right"].set_linewidth(0.75)

    l1, = ax.plot(gammas, iso_pct, color=COL["DPC-WSINDy"], ls="-", marker="o", lw=1.45, ms=4.2, label="Isola preserved (%)")
    l2, = ax2.plot(gammas, f1_vals, color=COL["Variant"], ls="-.", marker="D", lw=1.4, ms=4.0, label=r"Support $F_1$")
    l3 = ax.axvline(0.90, color=COL["Accent"], ls="--", lw=1.0, label=r"Default $\gamma=0.90$")

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-4, 108)
    ax2.set_ylim(0.55, 1.04)
    ax.set_xlabel(r"Cross-Gram IV shrinkage $\gamma$")
    ax.set_ylabel("Isola preservation (%)", color=COL["DPC-WSINDy"])
    ax2.set_ylabel(r"Support $F_1$ score", color=COL["Variant"])
    ax.tick_params(axis="y", colors=COL["DPC-WSINDy"])
    ax2.tick_params(axis="y", colors=COL["Variant"])
    ax.set_title(rf"2-DOF NES IV shrinkage ($\eta=25\%$, $N_{{\mathrm{{MC}}}}={e2['n_mc']}$)")
    ax.grid(True)
    ax.legend(handles=[l1, l2, l3], loc="lower left", bbox_to_anchor=(0.015, 0.13), fontsize=6.0, handlelength=1.8, borderpad=0.28)
    panel_tag(ax, "c", dx=-0.16, dy=1.05)

    # --- Panel (d): Benchmark I sparsity threshold tau across smoothness r in {4, 5, 6} ---
    ax = fig.add_subplot(gs[1, 1])
    style_open(ax)
    e1c = metrics["exp_1c_b1_hyper"]
    taus = np.array(e1c["tau_values"])
    grid_err = np.array(e1c["grid_err_mean"]) * 100.0
    grid_sd = np.array(e1c["grid_err_std"]) * 100.0
    for ir, (r, col, ls, mkr) in enumerate([
        (4, COL["WSINDy"], "--", "^"),
        (5, COL["DPC-WSINDy"], "-", "o"),
        (6, COL["Variant"], "-.", "s"),
    ]):
        mu = grid_err[ir]
        sd = grid_sd[ir]
        ax.plot(taus, mu, color=col, ls=ls, marker=mkr, lw=1.45, ms=4.2, label=rf"$r={r}$ ($C^{{{r-1}}}$)")
        ax.fill_between(taus, np.maximum(mu - sd, 0.0), mu + sd, color=col, alpha=0.09, lw=0)
    ax.axvline(0.06, color=COL["Accent"], ls=":", lw=0.95, label=r"Default $\tau=0.06$")
    ax.set_xticks(taus)
    ax.set_xlim(0.036, 0.124)
    ymax_d = float(np.max(grid_err + grid_sd))
    ax.set_ylim(0.0, ymax_d * 1.24)
    ax.set_xlabel(r"Sparsity threshold $\tau$")
    ax.set_ylabel(r"Relative error $E_\xi$ (%)")
    ax.set_title(rf"Smoothness $r$ & threshold $\tau$ ($\eta=30\%$, $N_{{\mathrm{{MC}}}}={e1c['n_mc']}$)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.0, ncol=2, handlelength=1.7, columnspacing=0.8, borderpad=0.28)
    panel_tag(ax, "d", dx=-0.16, dy=1.05)

    out_pdf = os.path.join(FIG_DIR, "fig7_robustness_sensitivity.pdf")
    out_png = os.path.join(FIG_DIR, "fig7_robustness_sensitivity.png")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_pdf} & .png (600 DPI)")


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)

    t1, x1_b1, u_cos, u_sin, th_b1 = simulate_benchmark_1()
    t2, x1_b2, x2_b2, u_b2, eps_b2, th_b2 = simulate_benchmark_2()

    # Exact consistency check vs dpc_wsindy.py default functions
    x_chk = x1_b1 + rng.normal(0.0, 0.25 * float(np.std(x1_b1)), size=len(x1_b1))
    th_ref1, _ = fit_lienard_oscillator(t1, x_chk, u_cos, u_sin, method="DPC-WSINDy", threshold=0.06)
    th_loc1, _ = fit_lienard_custom(t1, x_chk, u_cos, u_sin, p_smooth=5, threshold=0.06, debias=True, constrained=True)
    assert np.allclose(th_ref1, th_loc1, atol=1e-12), "Mismatch in fit_lienard_custom vs fit_lienard_oscillator!"

    x1_chk = x1_b2 + rng.normal(0.0, 0.25 * float(np.std(x1_b2)), size=len(x1_b2))
    x2_chk = x2_b2 + rng.normal(0.0, 0.25 * float(np.std(x2_b2)), size=len(x2_b2))
    th_ref2, _, _ = fit_nes_2dof(t2, x1_chk, x2_chk, u_b2, eps=eps_b2, method="DPC-WSINDy", threshold=0.015)
    th_loc2, _, _ = fit_nes_gamma(t2, x1_chk, x2_chk, u_b2, eps=eps_b2, gamma=0.90, threshold=0.015)
    assert np.allclose(th_ref2, th_loc2, atol=1e-12), "Mismatch in fit_nes_gamma(0.90) vs fit_nes_2dof!"
    print("Consistency checks passed: local wrappers match dpc_wsindy.py verbatim (atol=1e-12).")

    # Reset RNG seed=2026 for exact reproducibility of the study
    rng = np.random.default_rng(2026)

    exp_1a = run_exp_1a(rng, t1, x1_b1, u_cos, u_sin, th_b1)
    exp_1b = run_exp_1b(rng, t1, x1_b1, u_cos, u_sin, th_b1)
    exp_1c_b1 = run_exp_1c_b1(rng, t1, x1_b1, u_cos, u_sin, th_b1)
    exp_1c_b2 = run_exp_1c_b2(rng, t2, x1_b2, x2_b2, u_b2, eps_b2, th_b2)

    metrics = {
        "seed": 2026,
        "runtime_sec": round(time.time() - t0, 2),
        "exp_1a_ar1": exp_1a,
        "exp_1b_nongaussian": exp_1b,
        "exp_1c_b1_hyper": exp_1c_b1,
        "exp_1c_b2_gamma": exp_1c_b2,
    }

    out_json = os.path.join(RESULTS_DIR, "robustness_metrics.json")
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)

    out_npz = os.path.join(RESULTS_DIR, "robustness_cache.npz")
    np.savez_compressed(
        out_npz,
        ar1_rhos=np.array(exp_1a["rhos"]),
        ar1_ws_err=np.array(exp_1a["methods"]["WSINDy"]["err_mean"]),
        ar1_ws_std=np.array(exp_1a["methods"]["WSINDy"]["err_std"]),
        ar1_dpc_err=np.array(exp_1a["methods"]["DPC-WSINDy"]["err_mean"]),
        ar1_dpc_std=np.array(exp_1a["methods"]["DPC-WSINDy"]["err_std"]),
        ar1_ar1_err=np.array(exp_1a["methods"]["DPC-WSINDy (AR1-MAD)"]["err_mean"]),
        ar1_ar1_std=np.array(exp_1a["methods"]["DPC-WSINDy (AR1-MAD)"]["err_std"]),
        ar1_rho_hat=np.array(exp_1a["diagnostics"]["rho_hat_mean"]),
        ar1_sigma_mad=np.array(exp_1a["diagnostics"]["sigma_mad_mean"]),
        ar1_sigma_ar1=np.array(exp_1a["diagnostics"]["sigma_ar1_mean"]),
        ng_ws_err=np.array(exp_1b["methods"]["WSINDy"]["err_mean"]),
        ng_ws_std=np.array(exp_1b["methods"]["WSINDy"]["err_std"]),
        ng_dpc_err=np.array(exp_1b["methods"]["DPC-WSINDy"]["err_mean"]),
        ng_dpc_std=np.array(exp_1b["methods"]["DPC-WSINDy"]["err_std"]),
        ng_ha_err=np.array(exp_1b["methods"]["DPC-WSINDy (Hampel/Appell)"]["err_mean"]),
        ng_ha_std=np.array(exp_1b["methods"]["DPC-WSINDy (Hampel/Appell)"]["err_std"]),
        b1_r_vals=np.array(exp_1c_b1["r_values"]),
        b1_tau_vals=np.array(exp_1c_b1["tau_values"]),
        b1_grid_err=np.array(exp_1c_b1["grid_err_mean"]),
        b1_grid_std=np.array(exp_1c_b1["grid_err_std"]),
        b1_grid_f1=np.array(exp_1c_b1["grid_f1_mean"]),
        b2_gammas=np.array(exp_1c_b2["gammas"]),
        b2_err_mean=np.array(exp_1c_b2["err_mean"]),
        b2_err_std=np.array(exp_1c_b2["err_std"]),
        b2_f1_mean=np.array(exp_1c_b2["f1_mean"]),
        b2_isola_pct=np.array(exp_1c_b2["isola_pct"]),
    )

    generate_fig7(metrics)
    print(f"\nALL ROBUSTNESS EXPERIMENTS COMPLETE in {time.time() - t0:.1f}s")
    print("Saved:", out_json)
    print("Saved:", out_npz)


if __name__ == "__main__":
    main()
