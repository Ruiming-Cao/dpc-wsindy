"""Benchmark IV (Non-Polynomial Oblique-Spring QZS Vibration Isolator) &
Weak Ensemble-SINDy (E-WSINDy) Baseline on Benchmark I.

Strictly isolated script writing only to:
  - results/benchmark4_metrics.json
  - results/benchmark4_cache.npz
  - manuscript/figures/fig8_qzs_and_esindy.{pdf,png}

Zero modifications to existing shared project files.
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
from matplotlib.patches import Patch
import numpy as np
from scipy.integrate import solve_ivp

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "src")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, SRC_DIR)
import gpu_accel
from dpc_wsindy import (
    build_test_functions,
    estimate_sigma_mad,
    hermite_prob_scaled,
    pc_stqp,
    sg_derivatives,
    stlsq,
)

# ---------------------------------------------------------------------------
# Publication-quality double-column Figure Styling (matching generate_figures.py)
# ---------------------------------------------------------------------------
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
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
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
    "mWSINDy-Debiased": "#009E73",
    "WSINDy": "#D9822B",
    "SINDy": "#C53030",
    "E-WSINDy": "#6B46C1",
}
LS = {
    "True": "-",
    "DPC-WSINDy": "-",
    "mWSINDy-Debiased": "-.",
    "WSINDy": "--",
    "SINDy": ":",
    "E-WSINDy": (0, (4, 1.5, 1, 1.5)),
}
MKR = {
    "SINDy": "s",
    "WSINDy": "^",
    "E-WSINDy": "v",
    "mWSINDy-Debiased": "D",
    "DPC-WSINDy": "o",
}
LBL = {
    "SINDy": "SINDy",
    "WSINDy": "WSINDy",
    "E-WSINDy": "E-WSINDy (B=30)",
    "mWSINDy-Debiased": "mWSINDy-Deb.",
    "DPC-WSINDy": "DPC-WSINDy",
}

METHODS_5 = ["SINDy", "WSINDy", "E-WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False)


def panel_tag(ax, letter: str, dx: float = -0.15, dy: float = 1.05):
    ax.text(
        dx, dy, letter, transform=ax.transAxes,
        fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111",
    )


def compute_f1_support(est: np.ndarray, true: np.ndarray, tol: float = 1e-2) -> float:
    p = np.abs(est) > tol
    g = np.abs(true) > tol
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 1.0


def bagging_stlsq(
    G: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    n_bags: int = 30,
    subsample_frac: float = 0.80,
    p_inc_thresh: float = 0.50,
    threshold: float = 0.06,
    ridge: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Row-bagged Weak Ensemble-SINDy (Fasel et al., 2022).

    Draws n_bags subsamples (without replacement) of weak-form rows, solves STLSQ
    on each bag, retains terms with inclusion probability p_inc >= p_inc_thresh,
    and aggregates retained coefficients by their elementwise median.
    """
    M, n_feat = G.shape
    m_sub = max(n_feat + 2, int(round(subsample_frac * M)))
    bags = np.zeros((n_bags, n_feat), dtype=float)
    for bi in range(n_bags):
        idx = rng.choice(M, size=m_sub, replace=False)
        bags[bi] = stlsq(G[idx], b[idx], threshold=threshold, ridge=ridge)
    p_inc = np.mean(np.abs(bags) > 1e-12, axis=0)
    xi_med = np.median(bags, axis=0)
    xi_hat = np.where(p_inc >= p_inc_thresh, xi_med, 0.0)
    return xi_hat, p_inc


# ---------------------------------------------------------------------------
# Part A: Weak Ensemble-SINDy (E-WSINDy) on Benchmark I
# ---------------------------------------------------------------------------
def fit_ewsindy_lienard(
    t: np.ndarray,
    x_obs: np.ndarray,
    u_cos: np.ndarray,
    u_sin: np.ndarray,
    rng: np.random.Generator,
    threshold: float = 0.06,
    n_bags: int = 30,
    subsample_frac: float = 0.80,
    p_inc_thresh: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Weak E-WSINDy using the SAME multi-scale test functions as mWSINDy-Debiased
    and DPC-WSINDy, WITHOUT Hermite debiasing (strongest fair E-WSINDy baseline).
    """
    dt = float(t[1] - t[0])
    half_widths = [
        max(12, int(round(0.55 / dt))),
        max(22, int(round(1.10 / dt))),
        max(36, int(round(1.85 / dt))),
    ]
    Phi, dPhi, ddPhi = build_test_functions(
        t, half_widths, p=5, n_centers_per_scale=55, deriv_norm=2
    )
    # Raw monomials (sigma = 0 -> no Hermite debiasing)
    H = [hermite_prob_scaled(n, x_obs, 0.0) for n in range(6)]
    cols = [Phi @ H[q] for q in range(6)]
    cols += [-(dPhi @ H[p + 1]) / float(p + 1) for p in range(4)]
    cols += [-(Phi @ u_cos), -(Phi @ u_sin)]
    G = np.column_stack(cols)
    b = -(ddPhi @ x_obs)
    return bagging_stlsq(
        G, b, rng,
        n_bags=n_bags,
        subsample_frac=subsample_frac,
        p_inc_thresh=p_inc_thresh,
        threshold=threshold,
        ridge=1e-7,
    )


def run_part_a_ewsindy_benchmark1(base_metrics: dict):
    print("\n=== Part A: Weak E-WSINDy Baseline on Benchmark I (Duffing-VdP, N_MC=50) ===")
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
    x_true = sol.y[0]
    std_x = float(np.std(x_true))

    # 8x8 = 64 IC grid matching Benchmark I exactly
    g1d = np.linspace(-2.5, 2.5, 8)
    xx, vv = np.meshgrid(g1d, g1d)
    ics_64 = np.column_stack([xx.ravel(), vv.ravel()])

    noise_levels = [0.00, 0.05, 0.10, 0.20, 0.30, 0.40]
    n_mc = 50
    rng = np.random.default_rng(2026)

    ew_res = {"err_mean": [], "err_std": [], "f1_mean": [], "rbr": [], "k1_mean": [], "k3_mean": [], "k5_mean": []}
    rep_30_theta = None
    gpu_ms_total = 0.0

    b1_base = base_metrics["benchmark_1_duffing_vdp"]["methods"]

    for idx_nl, nl in enumerate(noise_levels):
        sig = nl * std_x
        errs, f1s, th10_list, th_all = [], [], [], []
        for trial in range(n_mc):
            x_obs = x_true + (rng.normal(0.0, sig, size=len(x_true)) if sig > 0 else 0.0)
            th_hat, _ = fit_ewsindy_lienard(
                t, x_obs, u_cos, u_sin, rng,
                threshold=0.06, n_bags=30, subsample_frac=0.80, p_inc_thresh=0.50,
            )
            errs.append(min(float(np.linalg.norm(th_hat - theta_true) / np.linalg.norm(theta_true)), 10.0))
            f1s.append(compute_f1_support(th_hat, theta_true, tol=1e-2))
            th10_list.append(th_hat[:10])
            th_all.append(th_hat)
            if trial == 0 and nl == 0.30:
                rep_30_theta = th_hat.copy()

        th_all = np.array(th_all)
        bdd_mat, ms = gpu_accel.lienard_rbr(np.array(th10_list), ics_64, t_end=80.0, dt=0.01, blow_thresh=40.0)
        gpu_ms_total += ms

        ew_res["err_mean"].append(float(np.mean(errs)))
        ew_res["err_std"].append(float(np.std(errs)))
        ew_res["f1_mean"].append(float(np.mean(f1s)))
        ew_res["rbr"].append(float(np.mean(bdd_mat)))
        ew_res["k1_mean"].append(float(np.mean(th_all[:, 1])))
        ew_res["k3_mean"].append(float(np.mean(th_all[:, 3])))
        ew_res["k5_mean"].append(float(np.mean(th_all[:, 5])))

        print(
            f"  eta={int(nl*100):2d}% | "
            f"WSINDy={b1_base['WSINDy']['err_mean'][idx_nl]*100:5.2f}%±{b1_base['WSINDy']['err_std'][idx_nl]*100:4.2f}% | "
            f"E-WSINDy={ew_res['err_mean'][-1]*100:5.2f}%±{ew_res['err_std'][-1]*100:4.2f}% "
            f"(F1={ew_res['f1_mean'][-1]:.2f}, RBR={ew_res['rbr'][-1]*100:5.1f}%, k1={ew_res['k1_mean'][-1]:+.2f}, k3={ew_res['k3_mean'][-1]:+.2f}) | "
            f"mW-Deb={b1_base['mWSINDy-Debiased']['err_mean'][idx_nl]*100:5.2f}% | "
            f"DPC={b1_base['DPC-WSINDy']['err_mean'][idx_nl]*100:5.2f}% | GPU={ms:.1f}ms"
        )

    return {
        "seed": 2026,
        "test_functions": "multi-scale C^4 (p=5, hw=[28,55,92], same as mWSINDy-Debiased/DPC-WSINDy, NO Hermite debiasing)",
        "n_bags": 30,
        "subsample_frac": 0.80,
        "p_inc_thresh": 0.50,
        "threshold": 0.06,
        "noise_levels": noise_levels,
        "n_mc": n_mc,
        "n_ic_rbr": 64,
        "gpu_rbr_ms": round(gpu_ms_total, 2),
        "E-WSINDy": ew_res,
        "rep_30_theta": rep_30_theta.tolist() if rep_30_theta is not None else None,
        "comparison_from_benchmark_metrics_json": {
            m: {
                "err_mean": b1_base[m]["err_mean"],
                "err_std": b1_base[m]["err_std"],
                "f1_mean": b1_base[m]["f1_mean"],
                "rbr": b1_base[m]["rbr"],
            }
            for m in ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]
        },
    }


# ---------------------------------------------------------------------------
# Part B: Benchmark IV — Non-Polynomial Oblique-Spring QZS Isolator
# ---------------------------------------------------------------------------
GAMMA_QZS = 0.65
ALPHA_H_QZS = 0.85
C0_QZS = 0.08  # 2*zeta, zeta = 0.04


def f_qzs_exact(x):
    return x + 2.0 * ALPHA_H_QZS * x * (1.0 - 1.0 / np.sqrt(GAMMA_QZS**2 + x**2))


def f_poly_surrogate(th: np.ndarray, x):
    return th[0] + th[1] * x + th[2] * x**2 + th[3] * x**3 + th[4] * x**4 + th[5] * x**5


def fit_qzs_surrogate(
    t: np.ndarray,
    x_obs: np.ndarray,
    u: np.ndarray,
    method: str,
    rng: np.random.Generator,
    Phi_s=None, dPhi_s=None, ddPhi_s=None,
    Phi_m=None, dPhi_m=None, ddPhi_m=None,
    threshold: float = 0.025,
    sg_window: int = 39,
) -> tuple[np.ndarray, float]:
    """Identify 10-term polynomial surrogate for QZS isolator from displacement ONLY.

    LHS convention:
      x'' + k0 + k1*x + k2*x^2 + k3*x^3 + k4*x^4 + k5*x^5
          + c0*x' + c1*x*x' + c2*x^2*x' - g_u*u(t) = 0
    Feature vector: [k0, k1, k2, k3, k4, k5, c0, c1, c2, g_u].
    """
    dt = float(t[1] - t[0])
    sigma_hat = estimate_sigma_mad(x_obs)

    if method == "SINDy":
        xs, dx, ddx = sg_derivatives(x_obs, dt, window=sg_window, polyorder=4)
        G = np.column_stack([
            np.ones_like(xs), xs, xs**2, xs**3, xs**4, xs**5,
            dx, xs * dx, xs**2 * dx, -u,
        ])
        return stlsq(G, -ddx, threshold=threshold, ridge=1e-6), sigma_hat

    if method == "WSINDy":
        Phi, dPhi, ddPhi = Phi_s, dPhi_s, ddPhi_s
        s_use = 0.0
    elif method == "E-WSINDy":
        Phi, dPhi, ddPhi = Phi_m, dPhi_m, ddPhi_m
        s_use = 0.0
    elif method in ("mWSINDy-Debiased", "DPC-WSINDy"):
        Phi, dPhi, ddPhi = Phi_m, dPhi_m, ddPhi_m
        s_use = sigma_hat
    else:
        raise ValueError(f"Unknown method: {method}")

    H = [hermite_prob_scaled(n, x_obs, s_use) for n in range(6)]
    cols = [Phi @ H[q] for q in range(6)]
    cols += [-(dPhi @ H[p + 1]) / float(p + 1) for p in range(3)]
    cols += [-(Phi @ u)]
    G = np.column_stack(cols)
    b = -(ddPhi @ x_obs)

    if method == "E-WSINDy":
        th, _ = bagging_stlsq(
            G, b, rng,
            n_bags=30, subsample_frac=0.80, p_inc_thresh=0.50,
            threshold=threshold, ridge=1e-7,
        )
        return th, sigma_hat
    if method in ("WSINDy", "mWSINDy-Debiased"):
        return stlsq(G, b, threshold=threshold, ridge=1e-7), sigma_hat

    # DPC-WSINDy: enforce global coercivity & passivity
    bounds = [
        (None, None),   # k0
        (None, None),   # k1
        (None, None),   # k2
        (0.10, None),   # k3 >= 0.10 (coercive cubic restoring)
        (None, None),   # k4
        (0.0, None),    # k5 >= 0.0 (non-negative quintic -> no turnover blow-up)
        (0.005, None),  # c0 >= 0.005 (positive linear viscous damping)
        (None, None),   # c1
        (0.0, None),    # c2 >= 0.0 (non-negative quadratic damping)
        (None, None),   # g_u (forcing gain)
    ]
    th = pc_stqp(
        G, b,
        bounds=bounds,
        threshold=threshold,
        ridge=1e-7,
        protect_idx=[3, 6, 9],
    )
    return th, sigma_hat


def harmonic_sweep_bidirectional(
    restoring_fn,
    damping_fn,
    gu: float,
    f0: float,
    om_grid: np.ndarray,
    blow_thresh: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run forward (up) and backward (down) harmonic frequency sweeps with DOP853."""
    def run_dir(oms: np.ndarray) -> np.ndarray:
        s0 = [0.0, 0.0]
        amps = np.full(len(oms), np.nan, dtype=float)
        blown = False
        for i, om in enumerate(oms):
            if blown:
                amps[i] = np.nan
                continue
            T_per = 2.0 * np.pi / om
            t_end = max(180.0, 40.0 * T_per)

            def ode_h(ti, s, om_=om):
                x, v = s
                if abs(x) > blow_thresh or abs(v) > blow_thresh * 4.0:
                    return [0.0, 0.0]
                return [v, gu * f0 * np.cos(om_ * ti) - damping_fn(x) * v - restoring_fn(x)]

            def blow_event(ti, s):
                return blow_thresh - max(abs(s[0]), 0.25 * abs(s[1]))
            blow_event.terminal = True

            sol = solve_ivp(
                ode_h, (0.0, t_end), s0,
                method="DOP853", rtol=1e-7, atol=1e-9,
                max_step=T_per / 22.0, events=blow_event,
            )
            if (not sol.success) or (len(sol.t_events[0]) > 0) or (not np.all(np.isfinite(sol.y))) or (np.max(np.abs(sol.y[0])) >= blow_thresh * 0.99):
                amps[i] = np.nan
                # Reset from small IC for next frequency? No: mark blowup honestly for this freq
                s0 = [0.0, 0.0]
                continue
            tail = sol.t >= (t_end - 6.0 * T_per)
            if not np.any(tail):
                amps[i] = np.nan
                s0 = [0.0, 0.0]
                continue
            amps[i] = float(np.max(np.abs(sol.y[0, tail])))
            s0 = [float(sol.y[0, -1]), float(sol.y[1, -1])]
        return amps

    amp_up = run_dir(om_grid)
    amp_dn = run_dir(om_grid[::-1])[::-1]
    return amp_up, amp_dn


def find_jump_down_freq(om_grid: np.ndarray, amp_up: np.ndarray) -> float | None:
    """Locate jump-down bifurcation frequency as midpoint of steepest finite drop."""
    if not np.any(np.isfinite(amp_up)):
        return None
    diffs = np.diff(amp_up)
    valid = np.isfinite(diffs)
    if not np.any(valid):
        return None
    diffs_safe = np.where(valid, diffs, 0.0)
    idx = int(np.argmin(diffs_safe))
    if diffs_safe[idx] > -0.10:
        return None
    return float(0.5 * (om_grid[idx] + om_grid[idx + 1]))


def run_part_b_benchmark4_qzs():
    print("\n=== Part B: Benchmark IV — Non-Polynomial QZS Vibration Isolator (eta=25%, N_MC=50) ===")
    k1_eff = 1.0 + 2.0 * ALPHA_H_QZS * (1.0 - 1.0 / GAMMA_QZS)
    k3_eff = ALPHA_H_QZS / (GAMMA_QZS**3)
    k5_eff = -3.0 * ALPHA_H_QZS / (4.0 * GAMMA_QZS**5)
    print(f"  Exact Taylor terms: k1_eff={k1_eff:.6f}, k3_eff={k3_eff:.6f}, k5_eff={k5_eff:.6f}, c0=2*zeta={C0_QZS:.4f}")

    dt = 0.02
    t = np.arange(0.0, 120.0, dt)
    u_train = 0.055 * (np.cos(0.45 * t) + 0.8 * np.cos(0.78 * t) + 0.6 * np.sin(1.15 * t))

    def ode_train(ti, s):
        x, v = s
        u_t = 0.055 * (np.cos(0.45 * ti) + 0.8 * np.cos(0.78 * ti) + 0.6 * np.sin(1.15 * ti))
        return [v, u_t - C0_QZS * v - f_qzs_exact(x)]

    sol_tr = solve_ivp(ode_train, (t[0], t[-1]), [0.0, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    x_true = sol_tr.y[0]
    std_x = float(np.std(x_true))
    max_x = float(np.max(np.abs(x_true)))
    nl = 0.25
    sig = nl * std_x
    print(f"  Training: N={len(t)}, dt={dt}, max(|x|)={max_x:.4f}, std(x)={std_x:.4f}, sigma(25%)={sig:.5f}")

    # Precompute test functions once
    hw_s = [max(25, int(round(1.20 / dt)))]
    hw_m = [
        max(16, int(round(0.70 / dt))),
        max(30, int(round(1.40 / dt))),
        max(50, int(round(2.40 / dt))),
    ]
    Phi_s, dPhi_s, ddPhi_s = build_test_functions(t, hw_s, p=5, n_centers_per_scale=60, deriv_norm=2)
    Phi_m, dPhi_m, ddPhi_m = build_test_functions(t, hw_m, p=5, n_centers_per_scale=60, deriv_norm=2)

    # Restoring-force evaluation grids
    x_eval_in = np.linspace(-0.45, 0.45, 401)
    f_eval_in = f_qzs_exact(x_eval_in)
    norm_f_in = float(np.linalg.norm(f_eval_in))
    x_eval_ext = np.linspace(-0.65, 0.65, 501)
    f_eval_ext = f_qzs_exact(x_eval_ext)

    # Best theoretical polynomial fits on |x| <= 0.45 (for discussion)
    A5 = np.column_stack([x_eval_in, x_eval_in**3, x_eval_in**5])
    ls5 = np.linalg.lstsq(A5, f_eval_in, rcond=None)[0]
    err_ls5 = float(np.linalg.norm(A5 @ ls5 - f_eval_in) / norm_f_in)
    A3 = np.column_stack([x_eval_in, x_eval_in**3])
    ls3 = np.linalg.lstsq(A3, f_eval_in, rcond=None)[0]
    err_ls3 = float(np.linalg.norm(A3 @ ls3 - f_eval_in) / norm_f_in)
    f_taylor5 = k1_eff * x_eval_in + k3_eff * x_eval_in**3 + k5_eff * x_eval_in**5
    err_taylor5 = float(np.linalg.norm(f_taylor5 - f_eval_in) / norm_f_in)
    print(f"  Reference fits on |x|<=0.45: Taylor5={err_taylor5*100:.2f}%, LS5={err_ls5*100:.2f}% (k5={ls5[2]:.3f}), LS3={err_ls3*100:.2f}% (k3={ls3[1]:.3f})")

    n_mc = 50
    rng = np.random.default_rng(2026)
    all_thetas = {m: np.zeros((n_mc, 10), dtype=float) for m in METHODS_5}
    f_errs_in = {m: np.zeros(n_mc, dtype=float) for m in METHODS_5}
    f_errs_ext = {m: np.zeros(n_mc, dtype=float) for m in METHODS_5}
    norm_f_ext = float(np.linalg.norm(f_eval_ext))

    x_obs_trial0 = None
    for trial in range(n_mc):
        x_obs = x_true + rng.normal(0.0, sig, size=len(x_true))
        if trial == 0:
            x_obs_trial0 = x_obs.copy()
        for m in METHODS_5:
            th, _ = fit_qzs_surrogate(
                t, x_obs, u_train, m, rng,
                Phi_s=Phi_s, dPhi_s=dPhi_s, ddPhi_s=ddPhi_s,
                Phi_m=Phi_m, dPhi_m=dPhi_m, ddPhi_m=ddPhi_m,
                threshold=0.025, sg_window=39,
            )
            all_thetas[m][trial] = th
            f_in = f_poly_surrogate(th, x_eval_in)
            f_ex = f_poly_surrogate(th, x_eval_ext)
            f_errs_in[m][trial] = min(float(np.linalg.norm(f_in - f_eval_in) / norm_f_in), 10.0)
            f_errs_ext[m][trial] = min(float(np.linalg.norm(f_ex - f_eval_ext) / norm_f_ext), 10.0)

    # 64-IC Large-Shock Rollout Boundedness Rate (RBR) on RTX 3050 FP64
    # Box: |x0| <= 1.2, |v0| <= 1.2, t in [0, 60], dt = 0.01, blow_thresh = 40.0
    g1d = np.linspace(-1.2, 1.2, 8)
    xx, vv = np.meshgrid(g1d, g1d)
    ics_64 = np.column_stack([xx.ravel(), vv.ravel()])

    stacked_th10 = []
    for m in METHODS_5:
        th_m = all_thetas[m]
        # Map [k0..k5, c0, c1, c2, g_u] -> [k0..k5, c0, c1, c2, c3=0]
        stacked_th10.append(np.column_stack([th_m[:, :9], np.zeros(n_mc, dtype=float)]))
    stacked_th10 = np.vstack(stacked_th10)
    bdd_mat, gpu_ms = gpu_accel.lienard_rbr(stacked_th10, ics_64, t_end=60.0, dt=0.01, blow_thresh=40.0)
    print(f"  GPU 64-IC Large-Shock RBR (5x50x64 = 16,000 FP64 rollouts, t in [0,60]): {gpu_ms:.1f} ms")

    rbr_mean = {}
    rbr_trial_all_bdd = {}
    rep_trial_idx = {}
    for mi, m in enumerate(METHODS_5):
        sub = bdd_mat[mi * n_mc : (mi + 1) * n_mc, :]
        rbr_mean[m] = float(np.mean(sub))
        rbr_trial_all_bdd[m] = float(np.mean(np.all(sub == 1, axis=1)))
        # Select strictly representative median-error trial for sweep curves
        med_val = float(np.median(f_errs_in[m]))
        rep_trial_idx[m] = int(np.argmin(np.abs(f_errs_in[m] - med_val)))

    # Print 50-trial summary table
    for m in METHODS_5:
        th = all_thetas[m]
        neg_k5 = int(np.sum(th[:, 5] < -1e-9))
        print(
            f"  {m:17s} | f_err(|x|<=0.45)={np.mean(f_errs_in[m])*100:6.2f}%±{np.std(f_errs_in[m])*100:5.2f}% "
            f"(med={np.median(f_errs_in[m])*100:5.2f}%) | "
            f"k1={np.mean(th[:,1]):+.3f}, k3={np.mean(th[:,3]):+.3f}, k5={np.mean(th[:,5]):+.2f} (neg={neg_k5}/50), "
            f"c0={np.mean(th[:,6]):+.3f}, gu={np.mean(th[:,9]):.3f} | "
            f"RBR={rbr_mean[m]*100:5.1f}% (100%-IC trials={rbr_trial_all_bdd[m]*100:4.0f}%)"
        )

    # Also verify true non-polynomial QZS RBR on same 64 ICs (should be 100%)
    true_bdd = 0
    for x0, v0 in ics_64:
        s_t = solve_ivp(lambda ti, s: [s[1], -C0_QZS * s[1] - f_qzs_exact(s[0])], (0.0, 60.0), [x0, v0], method="RK45", max_step=0.05)
        if s_t.success and np.all(np.isfinite(s_t.y)) and np.max(np.abs(s_t.y)) < 40.0:
            true_bdd += 1
    print(f"  True QZS 64-IC RBR: {true_bdd}/64 ({true_bdd/64*100:.1f}%)")

    # Bidirectional harmonic frequency sweep (f0 = 0.030, Omega in [0.20, 1.50])
    f0 = 0.030
    om_grid = np.linspace(0.20, 1.50, 66)  # step 0.02
    print(f"\n  Running bidirectional DOP853 harmonic sweep (f0={f0:.3f}, Omega in [0.20, 1.50], 66 freqs)...")
    true_up, true_dn = harmonic_sweep_bidirectional(f_qzs_exact, lambda x: C0_QZS, 1.0, f0, om_grid)
    om_jd_true = find_jump_down_freq(om_grid, true_up)
    td_true_dn = true_dn / f0
    # Find exact isolation crossing where T_d < 1 on upper-frequency branch (Omega > 0.75)
    iso_idx = np.where((om_grid > 0.75) & (td_true_dn < 1.0))[0]
    om_iso_cross = float(om_grid[iso_idx[0]]) if len(iso_idx) > 0 else None
    print(
        f"  True sweep: peak_up={np.nanmax(true_up):.3f}@Om={om_grid[int(np.nanargmax(true_up))]:.2f}, "
        f"Om_jump={om_jd_true:.3f}, T_d(1.0)={np.interp(1.0, om_grid, td_true_dn):.3f}, "
        f"T_d(1.5)={np.interp(1.5, om_grid, td_true_dn):.3f}, T_d<1 starts at Om={om_iso_cross:.2f}"
    )

    sweep_cache = {"qzs_om": om_grid, "qzs_true_up": true_up, "qzs_true_dn": true_dn}
    sweep_stats = {}
    rep_thetas = {}

    for m in METHODS_5:
        ri = rep_trial_idx[m]
        th = all_thetas[m][ri]
        rep_thetas[m] = th.copy()
        rf = lambda x, t_=th: f_poly_surrogate(t_, x)
        df = lambda x, t_=th: t_[6] + t_[7] * x + t_[8] * x**2
        up, dn = harmonic_sweep_bidirectional(rf, df, float(th[9]), f0, om_grid, blow_thresh=10.0)
        sweep_cache[f"qzs_{m}_up"] = up
        sweep_cache[f"qzs_{m}_dn"] = dn

        both_up = np.isfinite(up) & np.isfinite(true_up)
        both_dn = np.isfinite(dn) & np.isfinite(true_dn)
        both_all = np.concatenate([both_up, both_dn])
        diff_all = np.concatenate([up - true_up, dn - true_dn])
        if np.any(both_all):
            xss_rmse = float(np.sqrt(np.mean(diff_all[both_all] ** 2)))
            td_rmse = xss_rmse / f0
        else:
            xss_rmse = None
            td_rmse = None
        n_blow_pts = int(np.sum(~np.isfinite(up)) + np.sum(~np.isfinite(dn)))
        om_jd = find_jump_down_freq(om_grid, up)
        jd_err = (abs(om_jd - om_jd_true) if (om_jd is not None and om_jd_true is not None) else None)
        sweep_stats[m] = {
            "rep_trial_idx": ri,
            "rep_f_err_in": float(f_errs_in[m][ri]),
            "xss_rmse": xss_rmse,
            "td_rmse": td_rmse,
            "n_blowup_freqs": n_blow_pts,
            "total_freqs": 2 * len(om_grid),
            "om_jump": om_jd,
            "om_jump_err": jd_err,
        }
        jd_str = f"{om_jd:.3f} (err={jd_err:.3f})" if om_jd is not None else "N/A"
        td_str = f"{td_rmse:.3f}" if td_rmse is not None else "blowup"
        print(f"  Sweep[{m:17s}, trial={ri:2d}] | T_d RMSE={td_str} | Om_jump={jd_str} | blowup_pts={n_blow_pts}/{2*len(om_grid)}")

    metrics_b4 = {
        "params": {
            "gamma": GAMMA_QZS,
            "alpha_h": ALPHA_H_QZS,
            "zeta": C0_QZS / 2.0,
            "two_zeta": C0_QZS,
            "k1_eff_taylor": k1_eff,
            "k3_eff_taylor": k3_eff,
            "k5_eff_taylor": k5_eff,
            "f0_sweep": f0,
            "noise_level": nl,
            "sigma_noise": sig,
            "t_end_train": 120.0,
            "dt_train": dt,
            "N_train": len(t),
            "max_abs_x_train": max_x,
            "std_x_train": std_x,
            "n_mc": n_mc,
            "n_ic_rbr": 64,
            "rbr_box": [-1.2, 1.2],
            "rbr_t_end": 60.0,
            "threshold": 0.025,
            "sg_window": 39,
        },
        "reference_poly_fits_045": {
            "taylor5_err_in": err_taylor5,
            "ls5_coef_k1k3k5": ls5.tolist(),
            "ls5_err_in": err_ls5,
            "ls3_coef_k1k3": ls3.tolist(),
            "ls3_err_in": err_ls3,
        },
        "true_sweep": {
            "om_jump": om_jd_true,
            "peak_up": float(np.nanmax(true_up)),
            "peak_om": float(om_grid[int(np.nanargmax(true_up))]),
            "td_at_080": float(np.interp(0.80, om_grid, td_true_dn)),
            "td_at_100": float(np.interp(1.00, om_grid, td_true_dn)),
            "td_at_150": float(np.interp(1.50, om_grid, td_true_dn)),
            "om_td_lt_1_start": om_iso_cross,
            "true_64ic_rbr": float(true_bdd / 64.0),
        },
        "gpu_rbr_ms": round(gpu_ms, 2),
        "param_names": ["k0", "k1", "k2", "k3", "k4", "k5", "c0", "c1", "c2", "g_u"],
        "methods": {
            m: {
                "f_err_in_mean": float(np.mean(f_errs_in[m])),
                "f_err_in_std": float(np.std(f_errs_in[m])),
                "f_err_in_median": float(np.median(f_errs_in[m])),
                "f_err_ext_mean": float(np.mean(f_errs_ext[m])),
                "f_err_ext_std": float(np.std(f_errs_ext[m])),
                "rbr_mean": rbr_mean[m],
                "rbr_all_ic_trial_rate": rbr_trial_all_bdd[m],
                "neg_k5_count": int(np.sum(all_thetas[m][:, 5] < -1e-9)),
                "param_mean": np.mean(all_thetas[m], axis=0).tolist(),
                "param_std": np.std(all_thetas[m], axis=0).tolist(),
                "rep_theta": rep_thetas[m].tolist(),
                "sweep": sweep_stats[m],
            }
            for m in METHODS_5
        },
    }

    cache_b4 = {
        "qzs_t_train": t,
        "qzs_x_true": x_true,
        "qzs_x_obs_trial0": x_obs_trial0,
        "qzs_x_eval_ext": x_eval_ext,
        "qzs_f_eval_ext": f_eval_ext,
        **{f"qzs_f_{m}_ext": f_poly_surrogate(rep_thetas[m], x_eval_ext) for m in METHODS_5},
        **sweep_cache,
    }
    return metrics_b4, cache_b4


# ---------------------------------------------------------------------------
# Figure 8: 2x2 Publication-Quality Figure (Publication-quality double-column)
# ---------------------------------------------------------------------------
def generate_fig8(metrics: dict, cache: dict):
    print("\n=== Generating Figure 8 (fig8_qzs_and_esindy.pdf & .png, 600 DPI) ===")
    pa = metrics["part_a_ewsindy_benchmark1"]
    b4 = metrics["part_b_benchmark4_qzs"]

    fig = plt.figure(figsize=(W_DOUBLE, 5.15))
    gs = gridspec.GridSpec(
        2, 2, hspace=0.40, wspace=0.29,
        left=0.08, right=0.985, top=0.875, bottom=0.095,
    )

    # Shared top legend (all 5 methods + True)
    leg_handles = [
        Line2D([0], [0], color=COL["True"], ls="-", lw=1.6, label="True"),
        Line2D([0], [0], color=COL["DPC-WSINDy"], ls=LS["DPC-WSINDy"], marker=MKR["DPC-WSINDy"], lw=1.4, ms=4.0, label="DPC-WSINDy"),
        Line2D([0], [0], color=COL["mWSINDy-Debiased"], ls=LS["mWSINDy-Debiased"], marker=MKR["mWSINDy-Debiased"], lw=1.35, ms=3.8, label="mWSINDy-Deb."),
        Line2D([0], [0], color=COL["E-WSINDy"], ls=LS["E-WSINDy"], marker=MKR["E-WSINDy"], lw=1.35, ms=4.0, label="E-WSINDy (B=30)"),
        Line2D([0], [0], color=COL["WSINDy"], ls=LS["WSINDy"], marker=MKR["WSINDy"], lw=1.35, ms=4.0, label="WSINDy"),
        Line2D([0], [0], color=COL["SINDy"], ls=LS["SINDy"], marker=MKR["SINDy"], lw=1.3, ms=3.6, label="SINDy"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.985),
        ncol=6, fontsize=6.2, handlelength=1.8, columnspacing=0.9, borderpad=0.35,
    )

    # Panel a: Benchmark I head-to-head E_xi (%) comparing WSINDy, E-WSINDy, mWSINDy-Debiased, DPC-WSINDy
    ax = fig.add_subplot(gs[0, 0])
    style_open_axes(ax)
    nl = np.array(pa["noise_levels"]) * 100.0
    comp = pa["comparison_from_benchmark_metrics_json"]
    series_a = [
        ("WSINDy", comp["WSINDy"]["err_mean"], comp["WSINDy"]["err_std"]),
        ("E-WSINDy", pa["E-WSINDy"]["err_mean"], pa["E-WSINDy"]["err_std"]),
        ("mWSINDy-Debiased", comp["mWSINDy-Debiased"]["err_mean"], comp["mWSINDy-Debiased"]["err_std"]),
        ("DPC-WSINDy", comp["DPC-WSINDy"]["err_mean"], comp["DPC-WSINDy"]["err_std"]),
    ]
    for m, mu_l, sd_l in series_a:
        mu = np.array(mu_l) * 100.0
        sd = np.array(sd_l) * 100.0
        ax.plot(nl, np.maximum(mu, 0.01), color=COL[m], ls=LS[m], marker=MKR[m], lw=1.4, ms=4.0)
        ax.fill_between(nl, np.maximum(mu - sd, 0.008), mu + sd, color=COL[m], alpha=0.09, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(-1, 41)
    ax.set_ylim(0.05, 220)
    ax.set_xlabel(r"Displacement noise level $\eta$ (%)")
    ax.set_ylabel(r"Relative error $E_\xi$ (%)")
    ax.set_title(r"Benchmark I: E-WSINDy vs. Hermite debiasing")
    ax.grid(True, which="major")
    ax.annotate(
        r"$3\sigma^2 x$ EIV bias" "\npersists under bagging",
        xy=(30.0, pa["E-WSINDy"]["err_mean"][4] * 100.0),
        xytext=(12.0, 95.0),
        arrowprops=dict(arrowstyle="->", color=COL["E-WSINDy"], lw=0.75),
        fontsize=6.0, color=COL["E-WSINDy"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAF5FF", edgecolor="#D6BCFA", lw=0.55),
    )
    panel_tag(ax, "a", dx=-0.17, dy=1.04)

    # Panel b: Benchmark IV QZS exact non-polynomial restoring force vs surrogates on [-0.65, 0.65]
    ax = fig.add_subplot(gs[0, 1])
    style_open_axes(ax)
    xg = cache["qzs_x_eval_ext"]
    fg = cache["qzs_f_eval_ext"]
    ax.axvspan(-0.45, 0.45, color="#F1F5F9", alpha=0.9, zorder=0, label=r"Training band $|x|\leq 0.45$")
    ax.axvline(-0.45, color="#94A3B8", ls=":", lw=0.7, zorder=1)
    ax.axvline(0.45, color="#94A3B8", ls=":", lw=0.7, zorder=1)
    ax.plot(xg, fg, color=COL["True"], ls="-", lw=1.75, zorder=5)
    for m, lw in [("SINDy", 1.05), ("WSINDy", 1.15), ("E-WSINDy", 1.25), ("mWSINDy-Debiased", 1.3), ("DPC-WSINDy", 1.45)]:
        fy = cache[f"qzs_f_{m}_ext"]
        ax.plot(xg, fy, color=COL[m], ls=LS[m], lw=lw, alpha=0.92, zorder=4 if m == "DPC-WSINDy" else 3)
    ax.axhline(0, color="#666666", lw=0.5)
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(-0.72, 0.72)
    ax.set_xlabel(r"Displacement $x$")
    ax.set_ylabel(r"Restoring force $f(x)$")
    ax.set_title(r"Benchmark IV: QZS force ($\eta=25\%$, median trial)")
    ax.grid(True)
    # Callout highlighting negative k5 turnover vs coercive DPC-WSINDy
    y_mwd_edge = float(cache["qzs_f_mWSINDy-Debiased_ext"][-1])
    y_dpc_edge = float(cache["qzs_f_DPC-WSINDy_ext"][-1])
    ax.text(
        0.04, 0.94,
        "Shaded: training range\n"
        f"Neg. $k_5$: mW-Deb {b4['methods']['mWSINDy-Debiased']['neg_k5_count']}/50,\n"
        f"E-WS {b4['methods']['E-WSINDy']['neg_k5_count']}/50, DPC {b4['methods']['DPC-WSINDy']['neg_k5_count']}/50",
        transform=ax.transAxes, va="top", ha="left", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.55, alpha=0.94),
    )
    if y_mwd_edge < fg[-1] - 0.12:
        ax.annotate(
            r"$k_5<0$ turnover",
            xy=(0.64, y_mwd_edge),
            xytext=(0.30, -0.50),
            arrowprops=dict(arrowstyle="->", color=COL["mWSINDy-Debiased"], lw=0.7),
            fontsize=5.8, color=COL["mWSINDy-Debiased"],
        )
    panel_tag(ax, "b", dx=-0.16, dy=1.04)

    # Panel c: Benchmark IV steady-state forward & backward frequency sweep
    ax = fig.add_subplot(gs[1, 0])
    style_open_axes(ax)
    om = cache["qzs_om"]
    f0 = b4["params"]["f0_sweep"]
    tu, td = cache["qzs_true_up"], cache["qzs_true_dn"]
    # Shade isolation band where true T_d = X_ss/f0 < 1 (for Omega >= om_iso_cross)
    om_iso = b4["true_sweep"]["om_td_lt_1_start"]
    if om_iso is not None:
        ax.axvspan(om_iso, 1.50, color="#ECFDF5", alpha=0.85, zorder=0)
        ax.text(0.5 * (om_iso + 1.50), 0.56, "Isolation\n" r"$T_d<1$", ha="center", va="top",
                fontsize=5.7, color="#047857")
    ax.axhline(f0, color="#64748B", ls=":", lw=0.75)
    ax.text(0.22, f0 + 0.015, r"$T_d = 1$ ($X_{\mathrm{ss}}=f_0$)", fontsize=5.6, color="#475569")

    # Plot True (up solid, down thin dashed or same solid with arrow)
    ax.plot(om, tu, color=COL["True"], ls="-", lw=1.7, zorder=5)
    ax.plot(om, td, color=COL["True"], ls="-", lw=1.05, alpha=0.65, zorder=4)
    for m, lw in [("DPC-WSINDy", 1.35), ("mWSINDy-Debiased", 1.15), ("E-WSINDy", 1.15), ("WSINDy", 1.05)]:
        up_m = cache[f"qzs_{m}_up"]
        dn_m = cache[f"qzs_{m}_dn"]
        ax.plot(om, up_m, color=COL[m], ls=LS[m], lw=lw, alpha=0.92, zorder=4 if m == "DPC-WSINDy" else 3)
        ax.plot(om, dn_m, color=COL[m], ls=LS[m], lw=lw * 0.72, alpha=0.55, zorder=2)

    om_jd = b4["true_sweep"]["om_jump"]
    if om_jd is not None:
        ax.axvline(om_jd, color="#334155", ls="--", lw=0.65, alpha=0.75)
        ax.annotate(
            f"Jump-down\n" r"$\Omega_j \approx$" f" {om_jd:.2f}",
            xy=(om_jd, float(np.nanmax(tu))),
            xytext=(om_jd + 0.10, 0.50),
            arrowprops=dict(arrowstyle="->", color="#334155", lw=0.7),
            fontsize=5.8, color="#1E293B",
        )
    ax.set_xlim(0.20, 1.50)
    ax.set_ylim(0.0, 0.62)
    ax.set_xlabel(r"Excitation frequency $\Omega$")
    ax.set_ylabel(r"Steady-state amplitude $X_{\mathrm{ss}}(\Omega)$")
    ax.set_title(rf"QZS forward/backward sweep ($f_0={f0:.3f}$)")
    ax.grid(True)
    panel_tag(ax, "c", dx=-0.17, dy=1.04)

    # Panel d: Benchmark IV 50-trial summary — Restoring-force L2 error vs 64-IC Large-Shock RBR
    ax = fig.add_subplot(gs[1, 1])
    style_open_axes(ax)
    # Twin axis for RBR (%) vs Force L2 error (%)
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.tick_params(top=False, colors="#005AB5")

    short_names = ["SINDy", "WSINDy", "E-WS", "mW-\nDeb.", "DPC-\nWSINDy"]
    xp = np.arange(len(METHODS_5))
    w = 0.36
    ferrs = [b4["methods"][m]["f_err_in_mean"] * 100.0 for m in METHODS_5]
    rbrs = [b4["methods"][m]["rbr_mean"] * 100.0 for m in METHODS_5]

    bars_e = ax.bar(xp - w / 2, ferrs, width=w, color="#CBD5E1", edgecolor="#334155", lw=0.45)
    bars_r = ax_r.bar(xp + w / 2, rbrs, width=w, color=[COL[m] for m in METHODS_5], edgecolor="#111111", lw=0.35, alpha=0.92)

    # Direct labels with clean headroom above all bars
    ymax_e = 98.0
    for bar, val in zip(bars_e, ferrs):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + ymax_e * 0.015, f"{val:.1f}",
                ha="center", va="bottom", fontsize=5.6, color="#1E293B")
    for bar, val in zip(bars_r, rbrs):
        ax_r.text(bar.get_x() + bar.get_width() / 2.0, val + 2.0, f"{val:.0f}%",
                  ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#111111")

    ax.set_xticks(xp)
    ax.set_xticklabels(short_names, fontsize=6.6)
    ax.set_ylim(0, ymax_e)
    ax_r.set_ylim(0, 125)
    ax.set_ylabel(r"Restoring-force $L_2$ error (%)", color="#334155")
    ax_r.set_ylabel(r"Large-shock RBR (%)", color="#005AB5")
    ax.set_title(r"Benchmark IV summary ($N_{\mathrm{MC}}=50$, $|x_0|,|\dot{x}_0|\leq 1.2$)")
    ax.grid(True, axis="y")

    d_leg = [
        Patch(facecolor="#CBD5E1", edgecolor="#334155", lw=0.45, label=r"Force $L_2$ err. (%, left axis)"),
        Patch(facecolor=COL["DPC-WSINDy"], edgecolor="#111111", lw=0.35, label="64-IC RBR (%, right axis)"),
    ]
    ax.legend(handles=d_leg, loc="upper center", bbox_to_anchor=(0.48, 0.985),
              fontsize=5.6, borderpad=0.30, handlelength=1.4)
    panel_tag(ax, "d", dx=-0.16, dy=1.04)

    out_pdf = os.path.join(FIG_DIR, "fig8_qzs_and_esindy.pdf")
    out_png = os.path.join(FIG_DIR, "fig8_qzs_and_esindy.png")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_pdf}")
    print(f"  Saved {out_png} (600 DPI)")


def main():
    out_json = os.path.join(RESULTS_DIR, "benchmark4_metrics.json")
    out_npz = os.path.join(RESULTS_DIR, "benchmark4_cache.npz")
    if "--plot-only" in sys.argv:
        with open(out_json) as f:
            out_metrics = json.load(f)
        cache_b4 = dict(np.load(out_npz))
        generate_fig8(out_metrics, cache_b4)
        return

    t0 = time.time()
    ginfo = gpu_accel.device_info()
    print(f"Active GPU: {ginfo['name']} ({ginfo['sm_count']} SMs, {ginfo['mem_mb']} MiB)")

    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json")) as f:
        base_metrics = json.load(f)

    pa = run_part_a_ewsindy_benchmark1(base_metrics)
    b4, cache_b4 = run_part_b_benchmark4_qzs()

    out_metrics = {
        "seed": 2026,
        "gpu_device": ginfo,
        "runtime_sec": round(time.time() - t0, 2),
        "part_a_ewsindy_benchmark1": pa,
        "part_b_benchmark4_qzs": b4,
    }
    with open(out_json, "w") as f:
        json.dump(out_metrics, f, indent=2)
    np.savez_compressed(out_npz, **cache_b4)

    generate_fig8(out_metrics, cache_b4)

    print(f"\nALL DONE in {time.time() - t0:.1f}s")
    print(f"  Metrics: {out_json}")
    print(f"  Cache:   {out_npz}")


if __name__ == "__main__":
    main()
