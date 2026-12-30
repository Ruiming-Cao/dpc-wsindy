"""Round-2 Factorial Ablation & Matched-Threshold Fairness Audit for DPC-WSINDy.

Strictly read-only with respect to existing codebase files; writes ONLY:
  - results/ablation_fairness_metrics.json
  - results/ablation_fairness_cache.npz
  - manuscript/figures/figS2_factorial_ablation.pdf
  - manuscript/figures/figS2_factorial_ablation.png

Experiments:
  A1. Full factorial ablation on Benchmark I (Duffing-Van der Pol, displacement-only,
      eta in {0.10, 0.20, 0.30, 0.40}, N_MC=50, seed=2026) comparing 6 variants:
      WSINDy, mWSINDy-Raw, sWSINDy-Debiased, mWSINDy-Debiased, DPC-WSINDy,
      and DPC-WSINDy-Strict (k4=0, c3=0, k5>=0, k3>=0.05, c2>=0.02).
  A2. Factorial ablation on Benchmark III (3D smooth cubic memristive Chua,
      eta in {0.05, 0.10, 0.20, 0.30, 0.40}, N_MC=50, seed=2026) comparing 4 core
      variants (WSINDy, mWSINDy-Raw-Std, mWSINDy-Debiased, DPC-WSINDy) plus 2
      diagnostic attribution variants (sWSINDy-Raw-Std, mWSINDy-Deb-NoStd).
  A3. Matched-threshold fairness audit on Benchmark II (2-DOF host-NES, eta=0.25,
      N_MC=50, seed=2026) evaluating WSINDy, mWSINDy-Raw, mWSINDy-Debiased, and
      DPC-WSINDy (all decoupled host momentum + NES block, NO hidden threshold
      floor) at BOTH tau=0.015 and tau=0.12, plus mWSINDy-Debiased-IV diagnostic.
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
import numpy as np
from scipy.integrate import solve_ivp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "src")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Read-only imports of existing core solvers and benchmark helpers
from dpc_wsindy import (
    build_test_functions,
    estimate_sigma_mad,
    hermite_prob_scaled,
    pc_stqp,
    pc_stqp_gram,
    poly3_features,
    stlsq,
)
from run_benchmarks import compute_f1_support, extract_isola_stats

warnings.filterwarnings("ignore")

# Publication-quality double-column figure styling (matches generate_figures.py)
MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 174.0 * MM_TO_IN  # 6.8504 in

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.8,
    "axes.titlesize": 8.2,
    "axes.titleweight": "regular",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#333333",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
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

# Exact palette specified for manuscript
PAL = {
    "True": "#1A1A1A",
    "DPC-WSINDy": "#005AB5",
    "mWSINDy-Debiased": "#009E73",
    "WSINDy": "#D9822B",
    "mWSINDy-Raw": "#C53030",
    "DPC-WSINDy-Strict": "#6B46C1",
    "sWSINDy-Debiased": "#1A1A1A",
}


# ---------------------------------------------------------------------------
# Benchmark I Helpers (Experiment A1)
# ---------------------------------------------------------------------------
def fit_lienard_variant(
    t: np.ndarray,
    x_obs: np.ndarray,
    u_cos: np.ndarray,
    u_sin: np.ndarray,
    variant: str,
    threshold: float = 0.06,
) -> tuple[np.ndarray, float]:
    """Fit Duffing-Van der Pol oscillator under exact factorial ablation variant."""
    dt = float(t[1] - t[0])
    sigma_hat = estimate_sigma_mad(x_obs)

    hw_1 = [max(18, int(round(0.9 / dt)))]
    hw_3 = [
        max(12, int(round(0.55 / dt))),
        max(22, int(round(1.10 / dt))),
        max(36, int(round(1.85 / dt))),
    ]

    if variant == "WSINDy":
        half_widths, debias, mode = hw_1, False, "free"
    elif variant == "mWSINDy-Raw":
        half_widths, debias, mode = hw_3, False, "free"
    elif variant == "sWSINDy-Debiased":
        half_widths, debias, mode = hw_1, True, "free"
    elif variant == "mWSINDy-Debiased":
        half_widths, debias, mode = hw_3, True, "free"
    elif variant == "DPC-WSINDy":
        half_widths, debias, mode = hw_3, True, "collocation"
    elif variant == "DPC-WSINDy-Strict":
        half_widths, debias, mode = hw_3, True, "strict"
    else:
        raise ValueError(f"Unknown Benchmark I variant: {variant}")

    Phi, dPhi, ddPhi = build_test_functions(t, half_widths, p=5, n_centers_per_scale=55, deriv_norm=2)
    s_use = sigma_hat if debias else 0.0
    H = [hermite_prob_scaled(n, x_obs, s_use) for n in range(6)]

    cols = [Phi @ H[q] for q in range(6)]
    cols += [-(dPhi @ H[p + 1]) / float(p + 1) for p in range(4)]
    cols += [-(Phi @ u_cos), -(Phi @ u_sin)]
    G = np.column_stack(cols)
    b = -(ddPhi @ x_obs)

    if mode == "free":
        xi = stlsq(G, b, threshold=threshold, ridge=1e-7)
        return xi, sigma_hat

    if mode == "collocation":
        bounds = [
            (None, None),  # k0
            (None, None),  # k1
            (None, None),  # k2
            (0.05, None),  # k3 >= 0.05
            (None, None),  # k4 free
            (0.0, None),   # k5 >= 0
            (None, None),  # c0
            (None, None),  # c1
            (0.02, None),  # c2 >= 0.02
            (None, None),  # c3 free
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
        xi = pc_stqp(
            G, b,
            bounds=bounds,
            ineq_A=np.vstack(rows_A),
            ineq_rhs=np.array(rows_r),
            threshold=threshold,
            ridge=1e-7,
            protect_idx=[3, 8],
        )
        return xi, sigma_hat

    # mode == "strict": Theorem 2 / Corollary 1 global coercivity & dissipativity
    # Enforce k4 = 0 and c3 = 0 identically by dropping columns [4, 9] from the QP,
    # and enforce k3 >= 0.05, k5 >= 0, c2 >= 0.02 so c(x) -> +inf as |x| -> inf and
    # V(x) -> +inf as |x| -> inf unconditionally (zero global sign flip possible).
    keep_idx = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11]  # maps [k0,k1,k2,k3,k5, c0,c1,c2, f1,f2]
    G_sub = G[:, keep_idx]
    bounds_sub = [
        (None, None),  # 0: k0
        (None, None),  # 1: k1
        (None, None),  # 2: k2
        (0.05, None),  # 3: k3 >= 0.05
        (0.0, None),   # 4: k5 >= 0
        (None, None),  # 5: c0
        (None, None),  # 6: c1
        (0.02, None),  # 7: c2 >= 0.02
        (None, None),  # 8: f1
        (None, None),  # 9: f2
    ]
    rows_A_sub, rows_r_sub = [], []
    for xv in (-3.5, 3.5):
        r_d = np.zeros(len(keep_idx))
        r_d[5:8] = [-1.0, -xv, -xv**2]
        rows_A_sub.append(r_d)
        rows_r_sub.append(-0.1)
        r_k = np.zeros(len(keep_idx))
        # k1, k2, k3, k5 at indices 1, 2, 3, 4
        r_k[1:5] = [-1.0, -xv, -xv**2, -xv**4]
        rows_A_sub.append(r_k)
        rows_r_sub.append(-0.2)
    xi_sub = pc_stqp(
        G_sub, b,
        bounds=bounds_sub,
        ineq_A=np.vstack(rows_A_sub),
        ineq_rhs=np.array(rows_r_sub),
        threshold=threshold,
        ridge=1e-7,
        protect_idx=[3, 7],  # protect k3, c2
    )
    xi = np.zeros(12, dtype=float)
    xi[keep_idx] = xi_sub
    return xi, sigma_hat


def check_lienard_global_properties(th: np.ndarray, tol: float = 1e-12) -> tuple[bool, bool, bool]:
    """Check global asymptotic coercivity (V->+inf) & dissipativity (c->+inf).

    Returns (glob_coercive, glob_dissipative, strict_thm2).
    """
    k0, k1, k2, k3, k4, k5 = th[0:6]
    c0, c1, c2, c3 = th[6:10]

    # Leading nonzero restoring term must be odd and strictly positive
    k_coeffs = [k0, k1, k2, k3, k4, k5]
    k_deg = -1
    for q in range(5, -1, -1):
        if abs(k_coeffs[q]) > tol:
            k_deg = q
            break
    glob_coercive = (k_deg in (1, 3, 5)) and (k_coeffs[k_deg] > 0.0)

    # Leading nonzero damping term must be even and strictly positive
    c_coeffs = [c0, c1, c2, c3]
    c_deg = -1
    for p in range(3, -1, -1):
        if abs(c_coeffs[p]) > tol:
            c_deg = p
            break
    glob_dissipative = (c_deg in (0, 2)) and (c_coeffs[c_deg] > 0.0)

    # Explicit Corollary 1 structural condition
    strict_thm2 = (
        (abs(k4) <= tol)
        and (abs(c3) <= tol)
        and (k5 >= -tol)
        and (k3 >= 0.05 - 1e-6)
        and (c2 >= 0.02 - 1e-6)
    )
    return bool(glob_coercive), bool(glob_dissipative), bool(strict_thm2)


def find_damping_real_roots(c_coeffs: np.ndarray) -> list[float]:
    """Find sorted real roots of c(x) = c0 + c1*x + c2*x^2 + c3*x^3."""
    poly = np.array([c_coeffs[3], c_coeffs[2], c_coeffs[1], c_coeffs[0]], dtype=float)
    # Trim leading near-zeros
    while len(poly) > 1 and abs(poly[0]) < 1e-14:
        poly = poly[1:]
    if len(poly) <= 1:
        return []
    rts = np.roots(poly)
    real_rts = sorted([float(r.real) for r in rts if abs(r.imag) < 1e-8])
    return real_rts


def run_experiment_a1() -> tuple[dict, dict]:
    print("\n=================================================================")
    print("Experiment A1: Benchmark I Full Factorial Ablation (N_MC=50)")
    print("=================================================================")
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
    norm_true = float(np.linalg.norm(theta_true))

    noise_levels = [0.10, 0.20, 0.30, 0.40]
    n_mc = 50
    variants = [
        "WSINDy",
        "mWSINDy-Raw",
        "sWSINDy-Debiased",
        "mWSINDy-Debiased",
        "DPC-WSINDy",
        "DPC-WSINDy-Strict",
    ]
    rng = np.random.default_rng(2026)

    res = {
        v: {
            "err_mean": [],
            "err_std": [],
            "f1_mean": [],
            "f1_std": [],
            "glob_coercive_pct": [],
            "glob_dissipative_pct": [],
            "glob_both_pct": [],
            "strict_thm2_pct": [],
        }
        for v in variants
    }

    for nl in noise_levels:
        sig = nl * std_x
        errs = {v: [] for v in variants}
        f1s = {v: [] for v in variants}
        gco = {v: 0 for v in variants}
        gdi = {v: 0 for v in variants}
        gbo = {v: 0 for v in variants}
        sth = {v: 0 for v in variants}

        for _ in range(n_mc):
            x_obs = x_true + rng.normal(0.0, sig, size=len(x_true))
            for v in variants:
                th_hat, _ = fit_lienard_variant(t, x_obs, u_cos, u_sin, variant=v, threshold=0.06)
                errs[v].append(min(float(np.linalg.norm(th_hat - theta_true) / norm_true), 10.0))
                f1s[v].append(compute_f1_support(th_hat, theta_true, tol=1e-2))
                c_ok, d_ok, s_ok = check_lienard_global_properties(th_hat)
                gco[v] += int(c_ok)
                gdi[v] += int(d_ok)
                gbo[v] += int(c_ok and d_ok)
                sth[v] += int(s_ok)

        print(f"\n  eta = {int(nl*100):2d}%:")
        for v in variants:
            em = float(np.mean(errs[v]))
            es = float(np.std(errs[v]))
            fm = float(np.mean(f1s[v]))
            fs = float(np.std(f1s[v]))
            cp = 100.0 * gco[v] / n_mc
            dp = 100.0 * gdi[v] / n_mc
            bp = 100.0 * gbo[v] / n_mc
            sp = 100.0 * sth[v] / n_mc
            res[v]["err_mean"].append(em)
            res[v]["err_std"].append(es)
            res[v]["f1_mean"].append(fm)
            res[v]["f1_std"].append(fs)
            res[v]["glob_coercive_pct"].append(cp)
            res[v]["glob_dissipative_pct"].append(dp)
            res[v]["glob_both_pct"].append(bp)
            res[v]["strict_thm2_pct"].append(sp)
            print(
                f"    {v:18s} | E_xi={em*100:5.2f}% +/- {es*100:5.2f}% | "
                f"F1={fm:.3f} +/- {fs:.3f} | Coerc&Diss={bp:5.1f}% (C={cp:5.1f}%, D={dp:5.1f}%, Strict={sp:5.1f}%)"
            )

    # Verify trial-0 (eta=30%) damping curve on the exact paper signal b1_x_obs_30
    plot_cache = np.load(os.path.join(RESULTS_DIR, "plot_cache.npz"))
    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json"), "r") as f:
        paper_metrics = json.load(f)

    x_obs_30_paper = plot_cache["b1_x_obs_30"]
    th_colloc_paper = np.array(paper_metrics["benchmark_1_duffing_vdp"]["rep_30_thetas"]["DPC-WSINDy"], dtype=float)
    th_colloc_repro, _ = fit_lienard_variant(t, x_obs_30_paper, u_cos, u_sin, variant="DPC-WSINDy", threshold=0.06)
    th_strict_trial0, _ = fit_lienard_variant(t, x_obs_30_paper, u_cos, u_sin, variant="DPC-WSINDy-Strict", threshold=0.06)

    max_repro_diff = float(np.max(np.abs(th_colloc_repro - th_colloc_paper)))
    roots_true = find_damping_real_roots(theta_true[6:10])
    roots_colloc = find_damping_real_roots(th_colloc_repro[6:10])
    roots_strict = find_damping_real_roots(th_strict_trial0[6:10])

    # Evaluate c(x) on [-6, 6]
    x_grid = np.linspace(-6.0, 6.0, 1201)
    def eval_c(th, x):
        return th[6] + th[7] * x + th[8] * x**2 + th[9] * x**3

    c_true = eval_c(theta_true, x_grid)
    c_colloc = eval_c(th_colloc_repro, x_grid)
    c_strict = eval_c(th_strict_trial0, x_grid)

    # Check exact sign-flip root below -3.5 for collocation
    neg_flip_roots = [r for r in roots_colloc if r < -1.0]
    c_colloc_min_neg6 = float(eval_c(th_colloc_repro, -6.0))
    c_strict_min_all = float(np.min(c_strict))
    c_strict_neg6 = float(eval_c(th_strict_trial0, -6.0))
    c_strict_pos6 = float(eval_c(th_strict_trial0, 6.0))

    print("\n  Trial-0 (eta=30%) Damping Curve Verification (on exact plot_cache b1_x_obs_30):")
    print(f"    Max diff vs paper benchmark_metrics.json DPC-WSINDy: {max_repro_diff:.3e}")
    print(f"    Collocation c=[c0,c1,c2,c3]: {np.round(th_colloc_repro[6:10], 6)}")
    print(f"    Collocation real roots: {[round(r, 4) for r in roots_colloc]} | c(-6)={c_colloc_min_neg6:.3f}")
    print(f"    Strict      c=[c0,c1,c2,c3]: {np.round(th_strict_trial0[6:10], 6)}")
    print(f"    Strict      k=[k0..k5]:      {np.round(th_strict_trial0[0:6], 6)}")
    print(f"    Strict      real roots: {[round(r, 4) for r in roots_strict]} | min(c)={c_strict_min_all:.3f} | c(-6)={c_strict_neg6:.3f}, c(+6)={c_strict_pos6:.3f}")
    print(f"    Strict E_xi={np.linalg.norm(th_strict_trial0 - theta_true)/norm_true*100:.2f}% vs Colloc E_xi={np.linalg.norm(th_colloc_repro - theta_true)/norm_true*100:.2f}%")

    metrics = {
        "noise_levels": noise_levels,
        "n_mc": n_mc,
        "seed": 2026,
        "threshold": 0.06,
        "variants": variants,
        "theta_true": theta_true.tolist(),
        "results": res,
        "trial0_30pct_damping_check": {
            "source": "results/plot_cache.npz:b1_x_obs_30",
            "max_diff_vs_paper_colloc": max_repro_diff,
            "colloc_theta": th_colloc_repro.tolist(),
            "strict_theta": th_strict_trial0.tolist(),
            "colloc_err": float(np.linalg.norm(th_colloc_repro - theta_true) / norm_true),
            "strict_err": float(np.linalg.norm(th_strict_trial0 - theta_true) / norm_true),
            "colloc_c_roots": roots_colloc,
            "strict_c_roots": roots_strict,
            "true_c_roots": roots_true,
            "colloc_neg_sign_flip_x": neg_flip_roots[0] if neg_flip_roots else None,
            "colloc_c_at_neg6": c_colloc_min_neg6,
            "strict_c_min": c_strict_min_all,
            "strict_c_at_neg6": c_strict_neg6,
            "strict_c_at_pos6": c_strict_pos6,
        },
    }
    cache = {
        "a1_x_grid": x_grid,
        "a1_c_true": c_true,
        "a1_c_colloc": c_colloc,
        "a1_c_strict": c_strict,
        "a1_th_colloc": th_colloc_repro,
        "a1_th_strict": th_strict_trial0,
    }
    return metrics, cache


# ---------------------------------------------------------------------------
# Benchmark III Helpers (Experiment A2)
# ---------------------------------------------------------------------------
def fit_chua_variant(
    t: np.ndarray,
    X_obs: np.ndarray,
    variant: str,
    threshold_raw: float = 0.18,
    thr_u: float = 0.35,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Fit 3D smooth cubic memristive Chua under exact ablation variant."""
    dt = float(t[1] - t[0])
    sigmas = np.array([estimate_sigma_mad(X_obs[:, j]) for j in range(3)])

    hw_1 = [max(10, int(round(0.28 / dt)))]
    hw_3 = [
        max(10, int(round(0.21 / dt))),
        max(18, int(round(0.36 / dt))),
        max(28, int(round(0.56 / dt))),
    ]

    if variant == "WSINDy":
        half_widths, debias, standardize, constrained = hw_1, False, False, False
    elif variant == "mWSINDy-Raw-Std":
        half_widths, debias, standardize, constrained = hw_3, False, True, False
    elif variant == "mWSINDy-Debiased":
        half_widths, debias, standardize, constrained = hw_3, True, True, False
    elif variant == "DPC-WSINDy":
        half_widths, debias, standardize, constrained = hw_3, True, True, True
    elif variant == "sWSINDy-Raw-Std":
        half_widths, debias, standardize, constrained = hw_1, False, True, False
    elif variant == "mWSINDy-Deb-NoStd":
        half_widths, debias, standardize, constrained = hw_3, True, False, False
    else:
        raise ValueError(f"Unknown Benchmark III variant: {variant}")

    Phi, dPhi, _ = build_test_functions(t, half_widths, p=5, n_centers_per_scale=90, deriv_norm=1)

    if not standardize:
        s_use = sigmas if debias else np.zeros(3)
        Theta, exps = poly3_features(X_obs, sigmas=s_use)
        G = Phi @ Theta
        Xi = np.zeros((len(exps), 3), dtype=float)
        for j in range(3):
            b = -(dPhi @ X_obs[:, j])
            Xi[:, j] = stlsq(G, b, threshold=threshold_raw, ridge=1e-7)
        return Xi, exps

    # Blind debiased channel standardization (identical to dpc_wsindy.py)
    var_obs = np.var(X_obs, axis=0)
    sc = np.sqrt(np.maximum(var_obs - sigmas**2, 0.05 * var_obs))
    sc = np.maximum(sc, 1e-6)
    U_obs = X_obs / sc[None, :]
    s_u = (sigmas / sc) if debias else np.zeros(3)
    Theta_u, exps = poly3_features(U_obs, sigmas=s_u)
    idx_map = {e: i for i, e in enumerate(exps)}
    G_u = Phi @ Theta_u
    pow_scale = np.array([(sc[0] ** a) * (sc[1] ** b) * (sc[2] ** c) for (a, b, c) in exps], dtype=float)
    Xi = np.zeros((len(exps), 3), dtype=float)

    for j in range(3):
        b_u = -(dPhi @ U_obs[:, j])
        if not constrained:
            xi_u = stlsq(G_u, b_u, threshold=thr_u, ridge=1e-6)
        else:
            bounds_u = [(None, None)] * len(exps)
            protect: list[int] = []
            if j == 0:
                bounds_u[idx_map[(3, 0, 0)]] = (None, -0.05)
                bounds_u[idx_map[(0, 3, 0)]] = (None, 0.0)
                bounds_u[idx_map[(0, 0, 3)]] = (None, 0.0)
                protect = [idx_map[(3, 0, 0)], idx_map[(0, 1, 0)], idx_map[(1, 0, 0)]]
            elif j == 1:
                bounds_u[idx_map[(0, 1, 0)]] = (None, -0.05)
                bounds_u[idx_map[(0, 3, 0)]] = (None, 0.0)
                bounds_u[idx_map[(3, 0, 0)]] = (None, 0.0)
                bounds_u[idx_map[(0, 0, 3)]] = (None, 0.0)
                protect = [idx_map[(1, 0, 0)], idx_map[(0, 1, 0)], idx_map[(0, 0, 1)]]
            else:
                bounds_u[idx_map[(0, 0, 1)]] = (None, 0.0)
                bounds_u[idx_map[(0, 0, 3)]] = (None, 0.0)
                bounds_u[idx_map[(3, 0, 0)]] = (None, 0.0)
                bounds_u[idx_map[(0, 3, 0)]] = (None, 0.0)
                protect = [idx_map[(0, 1, 0)]]
            xi_u = pc_stqp(G_u, b_u, bounds=bounds_u, threshold=thr_u, ridge=1e-6, protect_idx=protect)
        Xi[:, j] = xi_u * sc[j] / pow_scale
    return Xi, exps


def run_experiment_a2() -> dict:
    print("\n=================================================================")
    print("Experiment A2: Benchmark III Chua Factorial Ablation (N_MC=50)")
    print("=================================================================")
    alpha, beta, m1, m3 = 10.0, 16.0, -1.27, 0.068

    def true_ode(ti, s):
        x, y, z = s
        return [alpha * (y - (1.0 + m1) * x - m3 * x**3), x - y + z, -beta * y]

    dt = 0.015
    t = np.arange(0, 60.0, dt)
    sol = solve_ivp(true_ode, (t[0], t[-1]), [0.1, 0.0, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    X_true = sol.y.T
    stds = X_true.std(axis=0)

    _, exps = poly3_features(X_true[:2], sigmas=None)
    idx_map = {e: i for i, e in enumerate(exps)}
    Xi_true = np.zeros((len(exps), 3), dtype=float)
    Xi_true[idx_map[(0, 1, 0)], 0] = alpha
    Xi_true[idx_map[(1, 0, 0)], 0] = -alpha * (1.0 + m1)
    Xi_true[idx_map[(3, 0, 0)], 0] = -alpha * m3
    Xi_true[idx_map[(1, 0, 0)], 1] = 1.0
    Xi_true[idx_map[(0, 1, 0)], 1] = -1.0
    Xi_true[idx_map[(0, 0, 1)], 1] = 1.0
    Xi_true[idx_map[(0, 1, 0)], 2] = -beta
    norm_true = float(np.linalg.norm(Xi_true))

    noise_levels = [0.05, 0.10, 0.20, 0.30, 0.40]
    n_mc = 50
    core_variants = ["WSINDy", "mWSINDy-Raw-Std", "mWSINDy-Debiased", "DPC-WSINDy"]
    diag_variants = ["sWSINDy-Raw-Std", "mWSINDy-Deb-NoStd"]
    all_variants = core_variants + diag_variants
    rng = np.random.default_rng(2026)

    res = {
        v: {"err_mean": [], "err_std": [], "f1_mean": [], "f1_std": []}
        for v in all_variants
    }

    for nl in noise_levels:
        errs = {v: [] for v in all_variants}
        f1s = {v: [] for v in all_variants}
        for _ in range(n_mc):
            X_obs = X_true + rng.normal(0.0, 1.0, size=X_true.shape) * (nl * stds[None, :])
            for v in all_variants:
                Xi_hat, _ = fit_chua_variant(t, X_obs, variant=v, threshold_raw=0.18, thr_u=0.35)
                errs[v].append(min(float(np.linalg.norm(Xi_hat - Xi_true) / norm_true), 5.0))
                f1s[v].append(compute_f1_support(Xi_hat, Xi_true, tol=1e-2))

        print(f"\n  eta = {int(nl*100):2d}%:")
        for v in all_variants:
            em = float(np.mean(errs[v]))
            es = float(np.std(errs[v]))
            fm = float(np.mean(f1s[v]))
            fs = float(np.std(f1s[v]))
            res[v]["err_mean"].append(em)
            res[v]["err_std"].append(es)
            res[v]["f1_mean"].append(fm)
            res[v]["f1_std"].append(fs)
            tag = " [diag]" if v in diag_variants else ""
            print(f"    {v:18s}{tag:7s} | E_xi={em*100:6.2f}% +/- {es*100:5.2f}% | F1={fm:.3f} +/- {fs:.3f}")

    # Quantitative attribution summary (drop as % of total drop from WSINDy to DPC-WSINDy)
    attribution = {}
    for i, nl in enumerate(noise_levels):
        e_ws = res["WSINDy"]["err_mean"][i]
        e_sr = res["sWSINDy-Raw-Std"]["err_mean"][i]
        e_mr = res["mWSINDy-Raw-Std"]["err_mean"][i]
        e_md = res["mWSINDy-Debiased"]["err_mean"][i]
        e_dp = res["DPC-WSINDy"]["err_mean"][i]
        tot = max(e_ws - e_dp, 1e-12)
        attribution[f"{int(nl*100)}pct"] = {
            "total_drop_pp": (e_ws - e_dp) * 100.0,
            "std_1scale_drop_pp": (e_ws - e_sr) * 100.0,
            "std_1scale_share_pct": 100.0 * (e_ws - e_sr) / tot,
            "multiscale_after_std_drop_pp": (e_sr - e_mr) * 100.0,
            "multiscale_after_std_share_pct": 100.0 * (e_sr - e_mr) / tot,
            "std_plus_multiscale_drop_pp": (e_ws - e_mr) * 100.0,
            "std_plus_multiscale_share_pct": 100.0 * (e_ws - e_mr) / tot,
            "hermite_drop_pp": (e_mr - e_md) * 100.0,
            "hermite_share_pct": 100.0 * (e_mr - e_md) / tot,
            "passivity_drop_pp": (e_md - e_dp) * 100.0,
            "passivity_share_pct": 100.0 * (e_md - e_dp) / tot,
        }

    return {
        "noise_levels": noise_levels,
        "n_mc": n_mc,
        "seed": 2026,
        "threshold_unstd": 0.18,
        "thr_u_std": 0.35,
        "core_variants": core_variants,
        "diagnostic_variants": diag_variants,
        "results": {v: res[v] for v in core_variants},
        "diagnostic_extra": {v: res[v] for v in diag_variants},
        "attribution": attribution,
    }


# ---------------------------------------------------------------------------
# Benchmark II Helpers (Experiment A3: Matched-Threshold Fairness Audit)
# ---------------------------------------------------------------------------
def fit_nes_decoupled(
    t: np.ndarray,
    x1_obs: np.ndarray,
    x2_obs: np.ndarray,
    u_cos: np.ndarray,
    eps: float,
    variant: str,
    tau: float,
) -> np.ndarray:
    """Decoupled host momentum balance + NES force balance with EXACT threshold tau.

    NO hidden floor max(tau, 0.12) is applied to any variant.
    Variants:
      - WSINDy:            1-scale, raw, single-grid STLSQ
      - mWSINDy-Raw:       3-scale, raw, single-grid STLSQ
      - mWSINDy-Debiased:  3-scale, Hermite (sigma_w), single-grid STLSQ
      - mWSINDy-Deb-IV:    3-scale, Hermite (sigma_w), odd-even cross-Gram IV, unconstrained
      - DPC-WSINDy:        3-scale, Hermite (sigma_w), odd-even cross-Gram IV, passivity PC-STQP
    """
    dt = float(t[1] - t[0])
    s1 = estimate_sigma_mad(x1_obs)
    s2 = estimate_sigma_mad(x2_obs)
    sw = float(np.sqrt(s1**2 + s2**2))
    w_obs = x1_obs - x2_obs

    hw_1 = [max(16, int(round(1.0 / dt)))]
    hw_3 = [
        max(12, int(round(0.65 / dt))),
        max(20, int(round(1.25 / dt))),
        max(34, int(round(2.10 / dt))),
    ]

    if variant == "WSINDy":
        half_widths, debias, use_iv, use_passivity = hw_1, False, False, False
    elif variant == "mWSINDy-Raw":
        half_widths, debias, use_iv, use_passivity = hw_3, False, False, False
    elif variant == "mWSINDy-Debiased":
        half_widths, debias, use_iv, use_passivity = hw_3, True, False, False
    elif variant == "mWSINDy-Deb-IV":
        half_widths, debias, use_iv, use_passivity = hw_3, True, True, False
    elif variant == "DPC-WSINDy":
        half_widths, debias, use_iv, use_passivity = hw_3, True, True, True
    else:
        raise ValueError(f"Unknown Benchmark II variant: {variant}")

    sw_use = sw if debias else 0.0

    if not use_iv:
        Phi, dPhi, ddPhi = build_test_functions(t, half_widths, p=5, n_centers_per_scale=65, deriv_norm=2)
        # Host momentum balance (eliminates internal NES force identically)
        G_h = np.column_stack([-(dPhi @ x1_obs), Phi @ x1_obs, -(Phi @ u_cos)])
        b_h = -(ddPhi @ (x1_obs + eps * x2_obs))
        th_h = stlsq(G_h, b_h, threshold=0.0, ridge=1e-8, protect_idx=[0, 1, 2])

        # NES force balance: x2'' = cn*w' + kn1*w + kn2*w^2 + kn3*w^3 + kn5*w^5
        H1 = hermite_prob_scaled(1, w_obs, sw_use)
        H2 = hermite_prob_scaled(2, w_obs, sw_use)
        H3 = hermite_prob_scaled(3, w_obs, sw_use)
        H5 = hermite_prob_scaled(5, w_obs, sw_use)
        G_n = np.column_stack([dPhi @ H1, -(Phi @ H1), -(Phi @ H2), -(Phi @ H3), -(Phi @ H5)])
        b_n = -(ddPhi @ x2_obs)
        th_n = stlsq(G_n, b_n, threshold=tau, ridge=1e-7)
        return np.concatenate([th_h, th_n])

    # Odd-Even Cross-Gram IV branch (matches dpc_wsindy.py structure exactly)
    hw_iv = [max(6, h // 2) for h in half_widths]
    Phi_e, dPhi_e, ddPhi_e = build_test_functions(t[::2], hw_iv, p=5, n_centers_per_scale=65, deriv_norm=2)
    Phi_o, dPhi_o, ddPhi_o = build_test_functions(t[1::2], hw_iv, p=5, n_centers_per_scale=65, deriv_norm=2)

    # Host momentum balance
    Ge_h = np.column_stack([-(dPhi_e @ x1_obs[::2]), Phi_e @ x1_obs[::2], -(Phi_e @ u_cos[::2])])
    Go_h = np.column_stack([-(dPhi_o @ x1_obs[1::2]), Phi_o @ x1_obs[1::2], -(Phi_o @ u_cos[1::2])])
    be_h = -(ddPhi_e @ (x1_obs[::2] + eps * x2_obs[::2]))
    bo_h = -(ddPhi_o @ (x1_obs[1::2] + eps * x2_obs[1::2]))
    Hh_raw = 0.90 * 0.5 * (Ge_h.T @ Go_h + Go_h.T @ Ge_h) + 0.10 * 0.5 * (Ge_h.T @ Ge_h + Go_h.T @ Go_h)
    gh = 0.5 * (Ge_h.T @ bo_h + Go_h.T @ be_h)
    cn_h = np.sqrt(0.5 * (np.sum(Ge_h**2, axis=0) + np.sum(Go_h**2, axis=0)))

    if use_passivity:
        th_h = pc_stqp_gram(
            Hh_raw, gh, cn_h,
            bounds=[(0.0, None), (0.1, None), (0.0, None)],
            threshold=0.0, ridge=1e-8, protect_idx=[0, 1, 2],
        )
    else:
        th_h = pc_stqp_gram(
            Hh_raw, gh, cn_h,
            bounds=None,
            threshold=0.0, ridge=1e-8, protect_idx=[0, 1, 2],
        )

    def _nes_Gb(Pp, dPp, ddPp, wv, x2v):
        H1 = hermite_prob_scaled(1, wv, sw_use)
        H2 = hermite_prob_scaled(2, wv, sw_use)
        H3 = hermite_prob_scaled(3, wv, sw_use)
        H5 = hermite_prob_scaled(5, wv, sw_use)
        return np.column_stack([dPp @ H1, -(Pp @ H1), -(Pp @ H2), -(Pp @ H3), -(Pp @ H5)]), -(ddPp @ x2v)

    Ge_n, be_n = _nes_Gb(Phi_e, dPhi_e, ddPhi_e, w_obs[::2], x2_obs[::2])
    Go_n, bo_n = _nes_Gb(Phi_o, dPhi_o, ddPhi_o, w_obs[1::2], x2_obs[1::2])
    Hn_raw = 0.90 * 0.5 * (Ge_n.T @ Go_n + Go_n.T @ Ge_n) + 0.10 * 0.5 * (Ge_n.T @ Ge_n + Go_n.T @ Go_n)
    gn = 0.5 * (Ge_n.T @ bo_n + Go_n.T @ be_n)
    cn_n = np.sqrt(0.5 * (np.sum(Ge_n**2, axis=0) + np.sum(Go_n**2, axis=0)))

    if use_passivity:
        bounds_n = [
            (0.0, None),   # cn >= 0
            (None, None),  # kn1 free
            (None, None),  # kn2 free
            (0.05, None),  # kn3 >= 0.05
            (0.0, None),   # kn5 >= 0
        ]
        th_n = pc_stqp_gram(
            Hn_raw, gn, cn_n,
            bounds=bounds_n,
            threshold=tau, ridge=1e-7, protect_idx=[0, 3],
        )
    else:
        th_n = pc_stqp_gram(
            Hn_raw, gn, cn_n,
            bounds=None,
            threshold=tau, ridge=1e-7, protect_idx=None,
        )

    return np.concatenate([th_h, th_n])


def run_experiment_a3() -> dict:
    print("\n=================================================================")
    print("Experiment A3: Benchmark II Matched-Threshold Fairness (eta=25%)")
    print("=================================================================")
    eps = 0.05
    c1, k1, f0, cn, kn1, kn2, kn3, kn5 = 0.005, 1.0, 0.050, 0.20, 0.0, 0.0, 1.0, 0.0
    theta_true = np.array([c1, k1, f0, cn, kn1, kn2, kn3, kn5])
    th_compare = theta_true.copy()
    th_compare[2] = 1.0
    norm_cmp = float(np.linalg.norm(th_compare))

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
    x1_true, x2_true = sol.y[0], sol.y[2]
    std1, std2 = float(np.std(x1_true)), float(np.std(x2_true))

    om_grid = np.linspace(0.82, 1.15, 320)
    a_grid = np.linspace(0.0, 2.8, 520)
    true_isola = extract_isola_stats(theta_true, eps, om_grid, a_grid)

    nl = 0.25
    n_mc = 50
    taus = [0.015, 0.12]
    core_variants = ["WSINDy", "mWSINDy-Raw", "mWSINDy-Debiased", "DPC-WSINDy"]
    diag_variants = ["mWSINDy-Deb-IV"]
    all_variants = core_variants + diag_variants

    # Pre-generate 50 identical noise realizations so tau=0.015 and tau=0.12 share exact trials
    rng = np.random.default_rng(2026)
    noise_x1 = rng.normal(0.0, nl * std1, size=(n_mc, len(t)))
    noise_x2 = rng.normal(0.0, nl * std2, size=(n_mc, len(t)))

    out_by_tau = {}
    for tau in taus:
        tau_key = f"tau_{tau:.3f}"
        print(f"\n  Matched threshold tau = {tau:.3f} (no hidden floor):")
        tau_res = {}
        for v in all_variants:
            errs, f1s, om_errs, aw_errs = [], [], [], []
            hits = 0
            any_isola = 0
            kn5_nz = 0
            for trial in range(n_mc):
                x1_obs = x1_true + noise_x1[trial]
                x2_obs = x2_true + noise_x2[trial]
                th_hat = fit_nes_decoupled(t, x1_obs, x2_obs, u_train, eps=eps, variant=v, tau=tau)
                errs.append(min(float(np.linalg.norm(th_hat - th_compare) / norm_cmp), 5.0))
                f1s.append(compute_f1_support(th_hat, th_compare, tol=5e-3))
                if abs(th_hat[7]) > 5e-3:
                    kn5_nz += 1
                th_frc = th_hat.copy()
                th_frc[2] = f0
                ist = extract_isola_stats(th_frc, eps, om_grid, a_grid)
                if ist["has_isola"]:
                    any_isola += 1
                    om_err = abs(ist["peak_om"] - true_isola["peak_om"])
                    aw_err = abs(ist["peak_aw"] - true_isola["peak_aw"]) / true_isola["peak_aw"]
                    if om_err < 0.08 and aw_err < 0.45 and ist["aw_min"] > 0.70:
                        hits += 1
                        om_errs.append(om_err)
                        aw_errs.append(aw_err)

            tag = " [diag]" if v in diag_variants else ""
            d_om = float(np.mean(om_errs)) if om_errs else None
            d_om_s = float(np.std(om_errs)) if om_errs else None
            d_aw = float(np.mean(aw_errs)) if aw_errs else None
            tau_res[v] = {
                "err_mean": float(np.mean(errs)),
                "err_std": float(np.std(errs)),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s)),
                "isola_rate_pct": 100.0 * hits / n_mc,
                "isola_hits": int(hits),
                "any_isola_pct": 100.0 * any_isola / n_mc,
                "kn5_nonzero_pct": 100.0 * kn5_nz / n_mc,
                "delta_om_peak_mean": d_om,
                "delta_om_peak_std": d_om_s,
                "delta_aw_peak_rel_mean": d_aw,
            }
            dom_str = f"{d_om:.4f}" if d_om is not None else "   N/A"
            print(
                f"    {v:18s}{tag:7s} | E_xi={np.mean(errs)*100:5.2f}% +/- {np.std(errs)*100:5.2f}% | "
                f"F1={np.mean(f1s):.3f} | Isola={100.0*hits/n_mc:5.1f}% ({hits:2d}/{n_mc}) | "
                f"dOm={dom_str} | kn5!=0: {100.0*kn5_nz/n_mc:5.1f}%"
            )
        out_by_tau[tau_key] = tau_res

    return {
        "noise_level": nl,
        "n_mc": n_mc,
        "seed": 2026,
        "eps": eps,
        "theta_true": theta_true.tolist(),
        "true_isola": true_isola,
        "taus": taus,
        "core_variants": core_variants,
        "diagnostic_variants": diag_variants,
        "results_by_tau": out_by_tau,
    }


# ---------------------------------------------------------------------------
# Figure S2: 2x2 Publication-Quality Factorial Ablation & Fairness Figure
# ---------------------------------------------------------------------------
def make_figure_s2(a1: dict, a1_cache: dict, a2: dict, a3: dict) -> None:
    fig = plt.figure(figsize=(W_DOUBLE, 5.05), dpi=150)
    gs = gridspec.GridSpec(
        2, 2,
        left=0.085, right=0.985, top=0.920, bottom=0.095,
        wspace=0.28, hspace=0.41,
    )

    def tag_panel(ax, letter):
        ax.text(
            -0.145, 1.055, letter,
            transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#1A1A1A",
        )

    def clean_axes(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="-", alpha=0.65)

    # ------------------------------------------------------------------
    # Panel a: Benchmark I Full Factorial Ablation (log y-axis)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    clean_axes(ax_a)
    tag_panel(ax_a, "a")

    eta1 = np.array(a1["noise_levels"]) * 100.0
    style_a1 = [
        ("WSINDy", "WSINDy (1-sc, raw)", PAL["WSINDy"], "--", "^", 1.25),
        ("mWSINDy-Raw", "mWSINDy-Raw (3-sc, raw)", PAL["mWSINDy-Raw"], ":", "s", 1.25),
        ("sWSINDy-Debiased", "sWSINDy-Deb (1-sc, He)", PAL["sWSINDy-Debiased"], "-.", "v", 1.15),
        ("mWSINDy-Debiased", "mWSINDy-Deb (3-sc, He)", PAL["mWSINDy-Debiased"], "-.", "D", 1.25),
        ("DPC-WSINDy", "DPC-WSINDy (colloc.)", PAL["DPC-WSINDy"], "-", "o", 1.45),
        ("DPC-WSINDy-Strict", "DPC-WSINDy-Strict", PAL["DPC-WSINDy-Strict"], "-", "P", 1.35),
    ]
    for key, lbl, col, ls, mkr, lw in style_a1:
        y = np.array(a1["results"][key]["err_mean"]) * 100.0
        ax_a.plot(eta1, y, label=lbl, color=col, linestyle=ls, marker=mkr,
                  markersize=3.8, linewidth=lw, markeredgewidth=0.4, markeredgecolor="#FFFFFF")
    ax_a.set_yscale("log")
    ax_a.set_xticks(eta1)
    ax_a.set_xticklabels([f"{int(e)}%" for e in eta1])
    ax_a.set_xlim(8.5, 41.5)
    ax_a.set_ylim(1.5, 360.0)
    ax_a.set_yticks([2, 5, 10, 20, 50, 100, 200])
    ax_a.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"])
    ax_a.set_xlabel(r"Displacement noise level $\eta$")
    ax_a.set_ylabel(r"Relative error $E_\xi$ (%)")
    ax_a.set_title("Benchmark I: full factorial ablation", pad=5)
    ax_a.legend(loc="upper left", ncol=2, fontsize=5.35, handlelength=1.6,
                columnspacing=0.85, labelspacing=0.25, borderpad=0.32)

    # ------------------------------------------------------------------
    # Panel b: Benchmark III Chua Decomposition (log y-axis)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    clean_axes(ax_b)
    tag_panel(ax_b, "b")

    eta2 = np.array(a2["noise_levels"]) * 100.0
    style_a2 = [
        ("WSINDy", "WSINDy (1-sc, raw, no std)", PAL["WSINDy"], "--", "^", 1.3),
        ("mWSINDy-Raw-Std", "mWSINDy-Raw-Std (3-sc, std)", PAL["mWSINDy-Raw"], ":", "s", 1.3),
        ("mWSINDy-Debiased", "mWSINDy-Deb (3-sc, std, He)", PAL["mWSINDy-Debiased"], "-.", "D", 1.35),
        ("DPC-WSINDy", "DPC-WSINDy (passivity)", PAL["DPC-WSINDy"], "-", "o", 1.5),
    ]
    for key, lbl, col, ls, mkr, lw in style_a2:
        y = np.array(a2["results"][key]["err_mean"]) * 100.0
        ax_b.plot(eta2, y, label=lbl, color=col, linestyle=ls, marker=mkr,
                  markersize=4.0, linewidth=lw, markeredgewidth=0.4, markeredgecolor="#FFFFFF")
    ax_b.set_yscale("log")
    ax_b.set_xticks(eta2)
    ax_b.set_xticklabels([f"{int(e)}%" for e in eta2])
    ax_b.set_xlim(3.5, 41.5)
    ax_b.set_ylim(0.3, 280.0)
    ax_b.set_yticks([0.5, 1, 5, 10, 50, 100])
    ax_b.set_yticklabels(["0.5", "1", "5", "10", "50", "100"])
    ax_b.set_xlabel(r"Measurement noise level $\eta$")
    ax_b.set_ylabel(r"Relative error $E_\xi$ (%)")
    ax_b.set_title("Benchmark III (Chua): component ablation", pad=5)
    ax_b.legend(loc="lower right", ncol=1, fontsize=5.85, handlelength=2.0,
                labelspacing=0.25, borderpad=0.35)

    # ------------------------------------------------------------------
    # Panel c: Benchmark II Matched-Threshold Fairness Grouped Bars
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    clean_axes(ax_c)
    ax_c.grid(True, axis="y", alpha=0.65)
    ax_c.grid(False, axis="x")
    tag_panel(ax_c, "c")

    c_vars = ["WSINDy", "mWSINDy-Raw", "mWSINDy-Debiased", "DPC-WSINDy"]
    c_lbls = ["WSINDy", "mWSINDy\nRaw", "mWSINDy\nDebiased", "DPC-\nWSINDy"]
    x_pos = np.arange(len(c_vars))
    bw = 0.36

    r_lo = a3["results_by_tau"]["tau_0.015"]
    r_hi = a3["results_by_tau"]["tau_0.120"]

    y_lo = [r_lo[v]["isola_rate_pct"] for v in c_vars]
    y_hi = [r_hi[v]["isola_rate_pct"] for v in c_vars]
    f1_lo = [r_lo[v]["f1_mean"] for v in c_vars]
    f1_hi = [r_hi[v]["f1_mean"] for v in c_vars]

    bars_lo = ax_c.bar(x_pos - bw / 2, y_lo, bw, color=PAL["WSINDy"], edgecolor="#333333",
                       linewidth=0.45, label=r"$\tau = 0.015$")
    bars_hi = ax_c.bar(x_pos + bw / 2, y_hi, bw, color=PAL["DPC-WSINDy"], edgecolor="#333333",
                       linewidth=0.45, label=r"$\tau = 0.12$")

    for rect, val, f1v in zip(bars_lo, y_lo, f1_lo):
        cx = rect.get_x() + rect.get_width() / 2.0
        ax_c.text(cx, val + 2.2, f"{val:.0f}%\n({f1v:.2f})", ha="center", va="bottom",
                  fontsize=5.45, color="#1A1A1A", linespacing=0.98)
    for rect, val, f1v in zip(bars_hi, y_hi, f1_hi):
        cx = rect.get_x() + rect.get_width() / 2.0
        ax_c.text(cx, val + 2.2, f"{val:.0f}%\n({f1v:.2f})", ha="center", va="bottom",
                  fontsize=5.45, color="#00448A", linespacing=0.98)

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(c_lbls, fontsize=6.7)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylim(0, 134)
    ax_c.set_ylabel("Detached isola preservation (%)")
    ax_c.set_title(r"Benchmark II: matched-$\tau$ audit ($\eta=25\%$)", pad=5)
    ax_c.legend(loc="upper left", ncol=2, fontsize=6.0, handlelength=1.3,
                columnspacing=0.9, borderpad=0.30)

    ax_c.text(0.985, 0.965, "Labels: rate% (mean $F_1$)", transform=ax_c.transAxes,
              ha="right", va="top", fontsize=5.35, color="#475569",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.45))

    # ------------------------------------------------------------------
    # Panel d: Trial-0 (eta=30%) Damping Polynomial c(x) Comparison
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    clean_axes(ax_d)
    tag_panel(ax_d, "d")

    xg = a1_cache["a1_x_grid"]
    ct = a1_cache["a1_c_true"]
    cc = a1_cache["a1_c_colloc"]
    cs = a1_cache["a1_c_strict"]

    ax_d.axhline(0.0, color="#64748B", linewidth=0.75, linestyle=":")
    ax_d.axvspan(-3.5, 3.5, color="#E2E8F0", alpha=0.38, linewidth=0, label=r"Colloc. $[-3.5,3.5]$")

    ax_d.plot(xg, ct, color=PAL["True"], linewidth=1.55, linestyle="-",
              label=r"True $c(x)=-0.25+0.5x^2$")
    c3_val = float(a1["trial0_30pct_damping_check"]["colloc_theta"][9])
    ax_d.plot(xg, cc, color=PAL["DPC-WSINDy"], linewidth=1.35, linestyle="--",
              label=rf"Colloc. DPC ($c_3={c3_val:+.3f}$)")
    ax_d.plot(xg, cs, color=PAL["DPC-WSINDy-Strict"], linewidth=1.45, linestyle="-",
              label=r"Strict DPC ($c_3=0$)")

    # Highlight sign flip root for collocation curve
    x_flip = a1["trial0_30pct_damping_check"]["colloc_neg_sign_flip_x"]
    if x_flip is not None:
        ax_d.fill_between(xg, cc, 0.0, where=(cc < 0.0) & (xg < -1.0),
                          color=PAL["mWSINDy-Raw"], alpha=0.22, linewidth=0)
        ax_d.scatter([x_flip], [0.0], color=PAL["mWSINDy-Raw"], s=30, zorder=5,
                     edgecolor="#FFFFFF", linewidth=0.55)
        ax_d.annotate(
            rf"Sign flip: $x={x_flip:.3f}$",
            xy=(x_flip, 0.0),
            xytext=(-3.85, -10.8),
            ha="center", va="center",
            fontsize=5.95, color=PAL["mWSINDy-Raw"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#E2A4A4", linewidth=0.55),
            arrowprops=dict(arrowstyle="->", color=PAL["mWSINDy-Raw"], lw=0.85,
                            connectionstyle="arc3,rad=-0.12"),
        )

    ax_d.set_xlim(-6.0, 6.0)
    ax_d.set_ylim(-15.5, 44.0)
    ax_d.set_xlabel(r"Displacement $x$")
    ax_d.set_ylabel(r"Effective damping $c(x)$")
    ax_d.set_title(r"Trial-0 ($\eta=30\%$): asymptotic damping sign", pad=5)
    ax_d.legend(loc="upper center", fontsize=5.8, handlelength=1.7,
                labelspacing=0.22, borderpad=0.32)

    out_pdf = os.path.join(FIG_DIR, "figS2_factorial_ablation.pdf")
    out_png = os.path.join(FIG_DIR, "figS2_factorial_ablation.png")
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=600)
    plt.close(fig)
    print(f"\nSaved Figure S2:\n  {out_pdf}\n  {out_png}")


def main():
    out_json = os.path.join(RESULTS_DIR, "ablation_fairness_metrics.json")
    out_npz = os.path.join(RESULTS_DIR, "ablation_fairness_cache.npz")

    if "--plot-only" in sys.argv:
        with open(out_json, "r") as f:
            all_out = json.load(f)
        a1_cache = dict(np.load(out_npz))
        make_figure_s2(
            all_out["experiment_a1_benchmark1_factorial"],
            a1_cache,
            all_out["experiment_a2_benchmark3_chua_ablation"],
            all_out["experiment_a3_benchmark2_matched_tau_fairness"],
        )
        return

    t0 = time.time()
    a1, a1_cache = run_experiment_a1()
    a2 = run_experiment_a2()
    a3 = run_experiment_a3()

    all_out = {
        "runtime_sec": round(time.time() - t0, 2),
        "experiment_a1_benchmark1_factorial": a1,
        "experiment_a2_benchmark3_chua_ablation": a2,
        "experiment_a3_benchmark2_matched_tau_fairness": a3,
    }
    with open(out_json, "w") as f:
        json.dump(all_out, f, indent=2)

    np.savez_compressed(out_npz, **a1_cache)

    make_figure_s2(a1, a1_cache, a2, a3)

    print(f"\nDONE in {time.time() - t0:.1f}s")
    print(f"Saved JSON:  {out_json}")
    print(f"Saved cache: {out_npz}")


if __name__ == "__main__":
    main()
