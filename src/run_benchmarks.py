"""Run all three nonlinear dynamics benchmarks with RTX 3050 CUDA acceleration.

Benchmarks:
  I.   Asymmetric bistable Duffing-Van der Pol oscillator (displacement-only, 0%-40% noise, N_MC=50)
       + GPU 64-IC global rollout boundedness (RBR).
  II.  Coupled 2-DOF host-NES system (detached isola FRC + impulse TET fidelity, 25% noise, N_MC=50)
       + GPU 220x220 (48,400-trajectory) FP64 global basins of attraction at Omega=0.93.
  III. Smooth cubic memristive Chua chaotic oscillator (double scroll, LLE, bifurcation, 0%-40%, N_MC=50)
       + GPU 64-IC global RBR + GPU 600-slice high-resolution period-doubling bifurcation diagram.

Outputs:
  results/benchmark_metrics.json
  results/plot_cache.npz
"""

from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import label

import gpu_accel
from dpc_wsindy import (
    build_test_functions,
    estimate_sigma_mad,
    fit_chua_memristive,
    fit_lienard_oscillator,
    fit_nes_2dof,
    hermite_prob_scaled,
    poly3_features,
)

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

METHODS = ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]


# ---------------------------------------------------------------------------
# Helpers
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


def compute_poly3_rhs_and_jac(Xi: np.ndarray, exps: list[tuple[int, int, int]]):
    terms = [(a, b, c, Xi[i, :].copy()) for i, (a, b, c) in enumerate(exps) if np.any(Xi[i, :] != 0.0)]

    def rhs(s):
        x, y, z = s
        out = np.zeros(3, dtype=float)
        for a, b, c, r in terms:
            out += r * ((x**a) * (y**b) * (z**c))
        return out

    def jac(s):
        x, y, z = s
        J = np.zeros((3, 3), dtype=float)
        for a, b, c, r in terms:
            if a > 0:
                J[:, 0] += r * (a * (x ** (a - 1)) * (y**b) * (z**c))
            if b > 0:
                J[:, 1] += r * ((x**a) * b * (y ** (b - 1)) * (z**c))
            if c > 0:
                J[:, 2] += r * ((x**a) * (y**b) * c * (z ** (c - 1)))
        return J

    return rhs, jac


def benettin_lle(rhs, jac, s0, dt=0.01, t_trans=25.0, t_eval=120.0, clip=100.0):
    s = np.array(s0, dtype=float)
    for _ in range(int(round(t_trans / dt))):
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * dt * k1)
        k3 = rhs(s + 0.5 * dt * k2)
        k4 = rhs(s + dt * k3)
        s = s + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        if not np.all(np.isfinite(s)) or np.max(np.abs(s)) > clip:
            return np.nan, None, None

    v = np.array([1.0, 0.0, 0.0], dtype=float)
    n_steps = int(round(t_eval / dt))
    lsum = 0.0
    t_hist, l_hist = [], []
    rec = max(1, n_steps // 200)
    for k in range(1, n_steps + 1):
        k1, l1 = rhs(s), jac(s) @ v
        k2, l2 = rhs(s + 0.5 * dt * k1), jac(s + 0.5 * dt * k1) @ (v + 0.5 * dt * l1)
        k3, l3 = rhs(s + 0.5 * dt * k2), jac(s + 0.5 * dt * k2) @ (v + 0.5 * dt * l2)
        k4, l4 = rhs(s + dt * k3), jac(s + dt * k3) @ (v + dt * l3)
        s = s + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        v = v + dt * (l1 + 2.0 * l2 + 2.0 * l3 + l4) / 6.0
        if not np.all(np.isfinite(s)) or not np.all(np.isfinite(v)) or np.max(np.abs(s)) > clip:
            return np.nan, None, None
        nrm = float(np.linalg.norm(v))
        if nrm == 0.0 or not np.isfinite(nrm):
            return np.nan, None, None
        lsum += np.log(nrm)
        v /= nrm
        if k % rec == 0:
            t_hist.append(k * dt)
            l_hist.append(lsum / (k * dt))
    return float(lsum / (n_steps * dt)), np.array(t_hist), np.array(l_hist)


# ---------------------------------------------------------------------------
# Diagnostics: Theorem 1 Bias & Blind MAD Noise Estimator
# ---------------------------------------------------------------------------
def run_bias_diagnostics(rng: np.random.Generator):
    print("\n--- Diagnostics: Theorem 1 Bias & MAD Noise Estimator ---")
    dt = 0.01
    t = np.arange(0, 40.0, dt)
    x = 1.2 * np.sin(0.9 * t) + 0.7 * np.cos(1.7 * t)
    Phi, _, _ = build_test_functions(t, [80], p=5, n_centers_per_scale=80, deriv_norm=0)
    b_true = Phi @ (x**3)
    b_norm = float(np.linalg.norm(b_true))

    sig_fracs = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    raw_err_mean, deb_err_mean, theory_bias, mad_est, mad_true = [], [], [], [], []
    std_x = float(np.std(x))
    n_mc = 50
    for frac in sig_fracs:
        sig = frac * std_x
        r_errs, d_errs, m_hats = [], [], []
        for _ in range(n_mc):
            y = x + rng.normal(0.0, sig, size=len(x))
            sh = estimate_sigma_mad(y)
            m_hats.append(sh)
            r_errs.append(float(np.linalg.norm(Phi @ (y**3) - b_true) / b_norm))
            d_errs.append(float(np.linalg.norm(Phi @ hermite_prob_scaled(3, y, sh) - b_true) / b_norm))
        th = float(np.linalg.norm(Phi @ (3.0 * (sig**2) * x)) / b_norm)
        raw_err_mean.append(float(np.mean(r_errs)))
        deb_err_mean.append(float(np.mean(d_errs)))
        theory_bias.append(th)
        mad_est.append(float(np.mean(m_hats)))
        mad_true.append(sig)
        print(f"  noise={int(frac*100):2d}% | sigma={sig:.4f}, hat={np.mean(m_hats):.4f} | raw={np.mean(r_errs)*100:5.2f}% (th={th*100:5.2f}%) | hermite={np.mean(d_errs)*100:5.2f}%")
    return {
        "noise_levels": sig_fracs,
        "sigma_true": mad_true,
        "sigma_hat_mean": mad_est,
        "raw_cubic_err": raw_err_mean,
        "hermite_cubic_err": deb_err_mean,
        "theory_cubic_bias": theory_bias,
    }


# ---------------------------------------------------------------------------
# Benchmark I: Asymmetric Bistable Duffing-Van der Pol (Displacement-Only)
# ---------------------------------------------------------------------------
def run_benchmark_1(rng: np.random.Generator):
    print("\n--- Benchmark I: Asymmetric Bistable Duffing-Van der Pol (N_MC=50, GPU 64-IC RBR) ---")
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
        k = theta_true[1]*x + theta_true[2]*x**2 + theta_true[3]*x**3
        c = theta_true[6] + theta_true[8]*x**2
        return [v, theta_true[10]*np.cos(w1*ti) + theta_true[11]*np.sin(w2*ti) - c*v - k]

    sol = solve_ivp(true_ode, (t[0], t[-1]), [0.4, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    x_true, v_true = sol.y[0], sol.y[1]
    std_x = float(np.std(x_true))

    # 8x8 = 64 initial conditions grid for GPU RBR evaluation
    g1d = np.linspace(-2.5, 2.5, 8)
    xx, vv = np.meshgrid(g1d, g1d)
    ics_64 = np.column_stack([xx.ravel(), vv.ravel()])

    noise_levels = [0.00, 0.05, 0.10, 0.20, 0.30, 0.40]
    n_mc = 50
    sg_map = {0.00: 11, 0.05: 21, 0.10: 27, 0.20: 35, 0.30: 41, 0.40: 47}
    results = {m: {"err_mean": [], "err_std": [], "f1_mean": [], "rbr": []} for m in METHODS}
    cache_rep = {}
    gpu_ms_total = 0.0

    for nl in noise_levels:
        sig = nl * std_x
        sg_w = sg_map[nl]
        errs = {m: [] for m in METHODS}
        f1s = {m: [] for m in METHODS}
        thetas_10 = {m: [] for m in METHODS}
        for trial in range(n_mc):
            x_obs = x_true + (rng.normal(0.0, sig, size=len(x_true)) if sig > 0 else 0.0)
            if trial == 0 and nl == 0.30:
                cache_rep["x_obs_30"] = x_obs.copy()
                cache_rep["thetas_30"] = {}
            for m in METHODS:
                th_hat, _ = fit_lienard_oscillator(t, x_obs, u_cos, u_sin, method=m, threshold=0.06, sg_window=sg_w)
                errs[m].append(min(float(np.linalg.norm(th_hat - theta_true) / np.linalg.norm(theta_true)), 10.0))
                f1s[m].append(compute_f1_support(th_hat, theta_true, tol=1e-2))
                thetas_10[m].append(th_hat[:10])
                if trial == 0 and nl == 0.30:
                    cache_rep["thetas_30"][m] = th_hat.copy()

        # Batch all 4 * n_mc * 64 rollouts on RTX 3050 in one call!
        all_th10 = np.vstack([np.array(thetas_10[m]) for m in METHODS])
        bdd_mat, ms = gpu_accel.lienard_rbr(all_th10, ics_64, t_end=80.0, dt=0.01, blow_thresh=40.0)
        gpu_ms_total += ms
        for mi, m in enumerate(METHODS):
            sub = bdd_mat[mi * n_mc : (mi + 1) * n_mc, :]
            results[m]["err_mean"].append(float(np.mean(errs[m])))
            results[m]["err_std"].append(float(np.std(errs[m])))
            results[m]["f1_mean"].append(float(np.mean(f1s[m])))
            results[m]["rbr"].append(float(np.mean(sub)))

        print(f"  Noise {int(nl*100):2d}% | " + " | ".join(
            f"{m[:6]}={results[m]['err_mean'][-1]*100:5.2f}% (F1={results[m]['f1_mean'][-1]:.2f}, RBR={results[m]['rbr'][-1]*100:4.1f}%)"
            for m in METHODS
        ) + f" | GPU={ms:.1f}ms")

    # Representative autonomous limit cycles at 30% noise
    def make_free_ode(th):
        def f(ti, s):
            x, v = s
            k = sum(th[q] * (x**q) for q in range(6))
            c = sum(th[6 + p] * (x**p) for p in range(4))
            return [v, -c * v - k]
        return f

    sol_lc_true = solve_ivp(make_free_ode(theta_true), (0, 80), [0.3, 0.0], method="DOP853", max_step=0.05, rtol=1e-9, atol=1e-11)
    idx_lc = sol_lc_true.t >= 45.0
    lcs = {"b1_lc_true_x": sol_lc_true.y[0, idx_lc], "b1_lc_true_v": sol_lc_true.y[1, idx_lc]}
    for m, th in cache_rep["thetas_30"].items():
        sol_m = solve_ivp(make_free_ode(th), (0, 80), [0.3, 0.0], method="RK45", max_step=0.05, rtol=1e-7, atol=1e-9)
        if sol_m.success and np.all(np.isfinite(sol_m.y)) and np.max(np.abs(sol_m.y)) < 40.0:
            idx = sol_m.t >= 45.0
            lcs[f"b1_lc_{m}_x"] = sol_m.y[0, idx]
            lcs[f"b1_lc_{m}_v"] = sol_m.y[1, idx]
        else:
            lcs[f"b1_lc_{m}_x"] = np.array([np.nan])
            lcs[f"b1_lc_{m}_v"] = np.array([np.nan])

    metrics = {
        "theta_true": theta_true.tolist(),
        "param_names": ["k0", "k1", "k2", "k3", "k4", "k5", "c0", "c1", "c2", "c3", "f1", "f2"],
        "noise_levels": noise_levels,
        "n_mc": n_mc,
        "n_ic_rbr": 64,
        "gpu_rbr_ms": round(gpu_ms_total, 2),
        "methods": results,
        "rep_30_thetas": {m: v.tolist() for m, v in cache_rep["thetas_30"].items()},
    }
    cache = {
        "b1_t": t, "b1_x_true": x_true, "b1_v_true": v_true, "b1_x_obs_30": cache_rep["x_obs_30"],
        **lcs,
    }
    return metrics, cache


# ---------------------------------------------------------------------------
# Benchmark II: 2-DOF Host-NES (Detached Isola, 220x220 GPU Basins & TET)
# ---------------------------------------------------------------------------
def run_benchmark_2(rng: np.random.Generator):
    print("\n--- Benchmark II: 2-DOF Host-NES (N_MC=50, 25% noise, GPU 220x220 Basins) ---")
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
    x1_true, x2_true = sol.y[0], sol.y[2]
    std1, std2 = float(np.std(x1_true)), float(np.std(x2_true))

    nl = 0.25
    n_mc = 50
    errs = {m: [] for m in METHODS}
    f1s = {m: [] for m in METHODS}
    isola_hits = {m: 0 for m in METHODS}
    isola_om_errs = {m: [] for m in METHODS}
    isola_aw_errs = {m: [] for m in METHODS}
    rep_thetas = {}

    om_grid = np.linspace(0.82, 1.15, 320)
    a_grid = np.linspace(0.0, 2.8, 520)
    true_isola = extract_isola_stats(theta_true, eps, om_grid, a_grid)
    print(f"  True Detached Isola: peak_om={true_isola['peak_om']:.3f}, peak_aw={true_isola['peak_aw']:.3f}, Om=[{true_isola['om_min']:.3f},{true_isola['om_max']:.3f}]")

    th_compare = theta_true.copy()
    th_compare[2] = 1.0
    for trial in range(n_mc):
        x1_obs = x1_true + rng.normal(0.0, nl * std1, size=len(x1_true))
        x2_obs = x2_true + rng.normal(0.0, nl * std2, size=len(x2_true))
        for m in METHODS:
            th_hat, _, _ = fit_nes_2dof(t, x1_obs, x2_obs, u_train, eps=eps, method=m, threshold=0.015, sg_window=29)
            errs[m].append(min(float(np.linalg.norm(th_hat - th_compare) / np.linalg.norm(th_compare)), 5.0))
            f1s[m].append(compute_f1_support(th_hat, th_compare, tol=5e-3))
            th_frc = th_hat.copy()
            th_frc[2] = f0
            ist = extract_isola_stats(th_frc, eps, om_grid, a_grid)
            if ist["has_isola"]:
                om_err = abs(ist["peak_om"] - true_isola["peak_om"])
                aw_err = abs(ist["peak_aw"] - true_isola["peak_aw"]) / true_isola["peak_aw"]
                if om_err < 0.08 and aw_err < 0.45 and ist["aw_min"] > 0.70:
                    isola_hits[m] += 1
                    isola_om_errs[m].append(om_err)
                    isola_aw_errs[m].append(aw_err)
            if trial == 0:
                rep_thetas[m] = th_frc.copy()

    for m in METHODS:
        print(f"  {m:17s} | err={np.mean(errs[m])*100:6.2f}%±{np.std(errs[m])*100:5.2f}% | F1={np.mean(f1s[m]):.2f} | isola={isola_hits[m]}/{n_mc} | rep={np.round(rep_thetas[m], 3)}")

    # Pick a median-representative DPC-WSINDy trial that preserves the isola if trial 0 happened not to
    # Wait: keep trial 0 strictly unbiased, report exact trial-0 parameters!
    print("  Computing 220x220 (48,400-traj) FP64 basins of attraction at Omega=0.93 on RTX 3050...")
    nx, ny = 220, 220
    basin_true, ms_bt = gpu_accel.nes_basin_2d(theta_true, eps, Om=0.93, nx=nx, ny=ny)
    basin_dpc, ms_bd = gpu_accel.nes_basin_2d(rep_thetas["DPC-WSINDy"], eps, Om=0.93, nx=nx, ny=ny)
    basin_ws, ms_bw = gpu_accel.nes_basin_2d(rep_thetas["WSINDy"], eps, Om=0.93, nx=nx, ny=ny)

    # Binary classification: 0 = main branch (A_w < 0.90), 1 = high-amplitude isola (A_w >= 0.90), -1 = blowup
    def cls_basin(B):
        C = np.full(B.shape, -1, dtype=np.int8)
        C[(B >= 0.0) & (B < 0.90)] = 0
        C[B >= 0.90] = 1
        return C

    ct, cd, cw = cls_basin(basin_true), cls_basin(basin_dpc), cls_basin(basin_ws)
    area_true = float(np.mean(ct == 1)) * 100.0
    area_dpc = float(np.mean(cd == 1)) * 100.0
    area_ws = float(np.mean(cw == 1)) * 100.0
    acc_dpc = float(np.mean(cd == ct)) * 100.0
    acc_ws = float(np.mean(cw == ct)) * 100.0
    print(f"  Basin (GPU {ms_bt+ms_bd+ms_bw:.1f}ms total) | Isola area: True={area_true:.1f}%, DPC={area_dpc:.1f}% (acc={acc_dpc:.1f}%), WSINDy={area_ws:.1f}% (acc={acc_ws:.1f}%)")

    # Direct ODE verification points on True FRC
    verif_om_main = np.linspace(0.85, 1.12, 12)
    verif_aw_main = []
    for om in verif_om_main:
        def f_h(ti, s, om_=om):
            x1, v1, x2, v2 = s
            w = x1 - x2
            fnl = cn * (v1 - v2) + kn1 * w + kn3 * w**3
            return [v1, f0 * np.cos(om_ * ti) - c1 * v1 - k1 * x1 - eps * fnl, v2, fnl]
        s_v = solve_ivp(f_h, (0, 500), [0.05, 0.0, 0.05, 0.0], method="RK45", max_step=0.08, rtol=1e-7, atol=1e-9)
        idx = s_v.t > 380
        verif_aw_main.append(float(np.max(np.abs(s_v.y[0, idx] - s_v.y[2, idx]))))

    verif_om_iso = np.linspace(0.895, 0.960, 7)
    verif_aw_iso = []
    for om in verif_om_iso:
        def f_h(ti, s, om_=om):
            x1, v1, x2, v2 = s
            w = x1 - x2
            fnl = cn * (v1 - v2) + kn1 * w + kn3 * w**3
            return [v1, f0 * np.cos(om_ * ti) - c1 * v1 - k1 * x1 - eps * fnl, v2, fnl]
        s_v = solve_ivp(f_h, (0, 500), [0.1, 0.0, -1.65, 0.0], method="RK45", max_step=0.08, rtol=1e-7, atol=1e-9)
        idx = s_v.t > 380
        verif_aw_iso.append(float(np.max(np.abs(s_v.y[0, idx] - s_v.y[2, idx]))))

    # Impulse Targeted Energy Transfer (TET) efficiency curves
    I_grid = np.linspace(0.05, 1.35, 18)
    t_imp = np.arange(0, 120.0, 0.05)

    def eval_tet(th, I_vals):
        c1_, k1_, _, cn_, kn1_, kn2_, kn3_, kn5_ = th
        effs = []
        for I0 in I_vals:
            def f_i(ti, s):
                x1, v1, x2, v2 = s
                w = x1 - x2
                fnl = cn_ * (v1 - v2) + kn1_ * w + kn2_ * w**2 + kn3_ * w**3 + kn5_ * w**5
                return [v1, -c1_ * v1 - k1_ * x1 - eps * fnl, v2, fnl]
            s_i = solve_ivp(f_i, (0, 120.0), [0.0, I0, 0.0, 0.0], method="RK45", max_step=0.08, rtol=1e-6, atol=1e-8)
            if not s_i.success or not np.all(np.isfinite(s_i.y)) or np.max(np.abs(s_i.y)) > 40.0:
                effs.append(np.nan)
                continue
            v1i = np.interp(t_imp, s_i.t, s_i.y[1])
            v2i = np.interp(t_imp, s_i.t, s_i.y[3])
            e_nes = float(np.trapz(eps * max(cn_, 0.0) * (v1i - v2i) ** 2, t_imp))
            effs.append(100.0 * e_nes / (0.5 * I0**2))
        return np.array(effs)

    tet_true = eval_tet(theta_true, I_grid)
    tet_dpc = eval_tet(rep_thetas["DPC-WSINDy"], I_grid)
    tet_ws = eval_tet(rep_thetas["WSINDy"], I_grid)
    idx_opt = int(np.nanargmax(tet_true))
    I_opt = float(I_grid[idx_opt])
    print(f"  Optimal TET at I_opt={I_opt:.3f}: True={tet_true[idx_opt]:.1f}%, DPC={tet_dpc[idx_opt]:.1f}%, WSINDy={tet_ws[idx_opt]:.1f}%")

    def sim_imp(th, I0):
        c1_, k1_, _, cn_, kn1_, kn2_, kn3_, kn5_ = th
        def f_i(ti, s):
            x1, v1, x2, v2 = s
            w = x1 - x2
            fnl = cn_ * (v1 - v2) + kn1_ * w + kn2_ * w**2 + kn3_ * w**3 + kn5_ * w**5
            return [v1, -c1_ * v1 - k1_ * x1 - eps * fnl, v2, fnl]
        s_i = solve_ivp(f_i, (0, 100.0), [0.0, I0, 0.0, 0.0], t_eval=np.arange(0, 100.0, 0.05), method="DOP853", rtol=1e-9, atol=1e-11)
        return s_i.t, s_i.y[0], s_i.y[2]

    t_tr, x1_tr, x2_tr = sim_imp(theta_true, I_opt)
    t_dp, x1_dp, x2_dp = sim_imp(rep_thetas["DPC-WSINDy"], I_opt)

    OO, AA = np.meshgrid(om_grid, a_grid)
    R_true = hbm_residual_nes(OO, AA, *theta_true[:2], eps, theta_true[3], theta_true[4], theta_true[6], theta_true[2], theta_true[5], theta_true[7])
    R_dpc = hbm_residual_nes(OO, AA, *rep_thetas["DPC-WSINDy"][:2], eps, rep_thetas["DPC-WSINDy"][3], rep_thetas["DPC-WSINDy"][4], rep_thetas["DPC-WSINDy"][6], rep_thetas["DPC-WSINDy"][2], rep_thetas["DPC-WSINDy"][5], rep_thetas["DPC-WSINDy"][7])
    R_ws = hbm_residual_nes(OO, AA, *rep_thetas["WSINDy"][:2], eps, rep_thetas["WSINDy"][3], rep_thetas["WSINDy"][4], rep_thetas["WSINDy"][6], rep_thetas["WSINDy"][2], rep_thetas["WSINDy"][5], rep_thetas["WSINDy"][7])

    metrics = {
        "eps": eps,
        "theta_true": theta_true.tolist(),
        "param_names": ["c1", "k1", "f0", "cn", "kn1", "kn2", "kn3", "kn5"],
        "noise_level": nl,
        "n_mc": n_mc,
        "true_isola": true_isola,
        "gpu_basin": {
            "grid": [nx, ny],
            "trajectories_per_basin": nx * ny,
            "ms_true": round(ms_bt, 2),
            "ms_dpc": round(ms_bd, 2),
            "ms_wsindy": round(ms_bw, 2),
            "isola_area_true_pct": round(area_true, 2),
            "isola_area_dpc_pct": round(area_dpc, 2),
            "isola_area_wsindy_pct": round(area_ws, 2),
            "acc_dpc_pct": round(acc_dpc, 2),
            "acc_wsindy_pct": round(acc_ws, 2),
        },
        "methods": {
            m: {
                "err_mean": float(np.mean(errs[m])),
                "err_std": float(np.std(errs[m])),
                "f1_mean": float(np.mean(f1s[m])),
                "isola_rate": float(isola_hits[m] / n_mc),
                "isola_om_err_mean": float(np.mean(isola_om_errs[m])) if isola_om_errs[m] else None,
                "isola_aw_err_mean": float(np.mean(isola_aw_errs[m])) if isola_aw_errs[m] else None,
                "rep_theta": rep_thetas[m].tolist(),
            }
            for m in METHODS
        },
        "tet": {
            "I_opt": I_opt,
            "max_true": float(tet_true[idx_opt]),
            "dpc_at_Iopt": float(tet_dpc[idx_opt]),
            "wsindy_at_Iopt": float(tet_ws[idx_opt]),
            "mae_dpc_pct_pt": float(np.nanmean(np.abs(tet_dpc - tet_true))),
            "mae_wsindy_pct_pt": float(np.nanmean(np.abs(tet_ws - tet_true))),
        },
    }
    cache = {
        "b2_om_grid": om_grid, "b2_a_grid": a_grid,
        "b2_R_true": R_true, "b2_R_dpc": R_dpc, "b2_R_ws": R_ws,
        "b2_verif_om_main": verif_om_main, "b2_verif_aw_main": np.array(verif_aw_main),
        "b2_verif_om_iso": verif_om_iso, "b2_verif_aw_iso": np.array(verif_aw_iso),
        "b2_basin_true": basin_true, "b2_basin_dpc": basin_dpc, "b2_basin_ws": basin_ws,
        "b2_I_grid": I_grid, "b2_tet_true": tet_true, "b2_tet_dpc": tet_dpc, "b2_tet_ws": tet_ws,
        "b2_t_imp": t_tr, "b2_x1_true": x1_tr, "b2_x1_dpc": x1_dp, "b2_w_dpc": x1_dp - x2_dp,
    }
    return metrics, cache


# ---------------------------------------------------------------------------
# Benchmark III: 3D Smooth Cubic Memristive Chua Chaotic Oscillator
# ---------------------------------------------------------------------------
def run_benchmark_3(rng: np.random.Generator):
    print("\n--- Benchmark III: 3D Memristive Chua Chaos (N_MC=50, GPU 64-IC RBR & 600-slice Bifurcation) ---")
    alpha, beta, m1, m3 = 10.0, 16.0, -1.27, 0.068

    def true_ode(t, s):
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

    rhs_t, jac_t = compute_poly3_rhs_and_jac(Xi_true, exps)
    lle_true, lle_t, lle_hist_true = benettin_lle(rhs_t, jac_t, [0.5, 0.0, 0.0], dt=0.01, t_trans=25.0, t_eval=120.0)
    print(f"  True largest Lyapunov exponent: {lle_true:.4f}")

    # 4x4x4 = 64 initial conditions grid for GPU RBR
    g1 = np.linspace(-2.2, 2.2, 4)
    g2 = np.linspace(-0.4, 0.4, 4)
    g3 = np.linspace(-2.8, 2.8, 4)
    xx, yy, zz = np.meshgrid(g1, g2, g3)
    ics_64 = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    noise_levels = [0.00, 0.05, 0.10, 0.20, 0.30, 0.40]
    n_mc = 50
    sg_map = {0.00: 9, 0.05: 13, 0.10: 17, 0.20: 21, 0.30: 25, 0.40: 29}
    results = {m: {"err_mean": [], "err_std": [], "f1_mean": [], "rbr": []} for m in METHODS}
    rep_xis = {}
    gpu_rbr_ms = 0.0

    for nl in noise_levels:
        sg_w = sg_map[nl]
        errs = {m: [] for m in METHODS}
        f1s = {m: [] for m in METHODS}
        xis = {m: [] for m in METHODS}
        for trial in range(n_mc):
            X_obs = X_true + (rng.normal(0.0, 1.0, size=X_true.shape) * (nl * stds[None, :]) if nl > 0 else 0.0)
            for m in METHODS:
                Xi_hat, _, _ = fit_chua_memristive(t, X_obs, method=m, threshold=0.18, sg_window=sg_w)
                errs[m].append(min(float(np.linalg.norm(Xi_hat - Xi_true) / np.linalg.norm(Xi_true)), 5.0))
                f1s[m].append(compute_f1_support(Xi_hat, Xi_true, tol=1e-2))
                xis[m].append(Xi_hat)
                if trial == 0 and nl == 0.20:
                    rep_xis[m] = Xi_hat.copy()

        all_xi = np.stack([np.stack(xis[m], axis=0) for m in METHODS], axis=0).reshape(len(METHODS) * n_mc, 20, 3)
        bdd_mat, ms = gpu_accel.poly3_rbr(all_xi, ics_64, t_end=100.0, dt=0.01, blow_thresh=40.0)
        gpu_rbr_ms += ms
        for mi, m in enumerate(METHODS):
            sub = bdd_mat[mi * n_mc : (mi + 1) * n_mc, :]
            results[m]["err_mean"].append(float(np.mean(errs[m])))
            results[m]["err_std"].append(float(np.std(errs[m])))
            results[m]["f1_mean"].append(float(np.mean(f1s[m])))
            results[m]["rbr"].append(float(np.mean(sub)))

        print(f"  Noise {int(nl*100):2d}% | " + " | ".join(
            f"{m[:6]}={results[m]['err_mean'][-1]*100:5.2f}% (F1={results[m]['f1_mean'][-1]:.2f}, RBR={results[m]['rbr'][-1]*100:4.1f}%)"
            for m in METHODS
        ) + f" | GPU={ms:.1f}ms")

    # Representative 20% noise double-scroll trajectories & LLE
    attr_cache = {"b3_lle_t": lle_t, "b3_lle_true": lle_hist_true}
    lle_stats = {"true": float(lle_true)}
    sol_ta = solve_ivp(true_ode, (0, 120.0), [0.1, 0.0, 0.0], t_eval=np.arange(0, 120.0, 0.02), method="DOP853", rtol=1e-9, atol=1e-11)
    attr_cache["b3_true_xyz"] = sol_ta.y[:, 1000:]

    for m in METHODS:
        rhs_h, jac_h = compute_poly3_rhs_and_jac(rep_xis[m], exps)
        sol_m = solve_ivp(lambda ti, s, f=rhs_h: f(s), (0, 120.0), [0.1, 0.0, 0.0], t_eval=np.arange(0, 120.0, 0.02), method="RK45", max_step=0.04, rtol=1e-7, atol=1e-9)
        if sol_m.success and np.all(np.isfinite(sol_m.y)) and np.max(np.abs(sol_m.y)) < 40.0:
            attr_cache[f"b3_{m}_xyz"] = sol_m.y[:, 1000:]
        else:
            attr_cache[f"b3_{m}_xyz"] = np.full((3, 1), np.nan)
        lv, _, lh = benettin_lle(rhs_h, jac_h, [0.5, 0.0, 0.0], dt=0.01, t_trans=25.0, t_eval=120.0)
        lle_stats[m] = None if (lv is None or not np.isfinite(lv)) else float(lv)
        attr_cache[f"b3_lle_{m}"] = lh if lh is not None else np.full_like(lle_hist_true, np.nan)
        print(f"  Rep 20% LLE[{m:17s}] = {lle_stats[m]}")

    # High-resolution 600-slice bifurcation diagram on RTX 3050!
    n_alpha = 600
    scales = np.linspace(0.77, 1.07, n_alpha)
    pk_t, cnt_t, ms_bt = gpu_accel.poly3_bifurcation(Xi_true, scales, max_peaks=48, t_end=260.0, t_trans=160.0, dt=0.005)
    pk_d, cnt_d, ms_bd = gpu_accel.poly3_bifurcation(rep_xis["DPC-WSINDy"], scales, max_peaks=48, t_end=260.0, t_trans=160.0, dt=0.005)
    print(f"  Bifurcation (600 slices x 52,000 steps) GPU time: True={ms_bt:.1f}ms, DPC={ms_bd:.1f}ms")

    def flatten_bif(pks, cnts):
        oa, ox = [], []
        for i in range(len(scales)):
            c = int(cnts[i])
            if c > 0:
                oa.extend([float(alpha * scales[i])] * c)
                ox.extend(pks[i, :c].tolist())
        return np.array(oa), np.array(ox)

    bta, btx = flatten_bif(pk_t, cnt_t)
    bda, bdx = flatten_bif(pk_d, cnt_d)

    metrics = {
        "params_true": {"alpha": alpha, "beta": beta, "m1": m1, "m3": m3},
        "noise_levels": noise_levels,
        "n_mc": n_mc,
        "n_ic_rbr": 64,
        "gpu_rbr_ms": round(gpu_rbr_ms, 2),
        "gpu_bif_slices": n_alpha,
        "gpu_bif_ms": round(ms_bt + ms_bd, 2),
        "methods": results,
        "rep_20_lle": lle_stats,
    }
    attr_cache["b3_bif_true_a"] = bta
    attr_cache["b3_bif_true_x"] = btx
    attr_cache["b3_bif_dpc_a"] = bda
    attr_cache["b3_bif_dpc_x"] = bdx
    return metrics, attr_cache


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    ginfo = gpu_accel.device_info()
    print(f"Active GPU: {ginfo['name']} ({ginfo['sm_count']} SMs, {ginfo['mem_mb']} MiB)")

    diag = run_bias_diagnostics(rng)
    m1, c1 = run_benchmark_1(rng)
    m2, c2 = run_benchmark_2(rng)
    m3, c3 = run_benchmark_3(rng)

    all_metrics = {
        "seed": 2026,
        "gpu_device": ginfo,
        "runtime_sec": round(time.time() - t0, 2),
        "diagnostics": diag,
        "benchmark_1_duffing_vdp": m1,
        "benchmark_2_nes_2dof": m2,
        "benchmark_3_chua_memristive": m3,
    }
    out_json = os.path.join(RESULTS_DIR, "benchmark_metrics.json")
    with open(out_json, "w") as f:
        json.dump(all_metrics, f, indent=2)
    out_npz = os.path.join(RESULTS_DIR, "plot_cache.npz")
    np.savez_compressed(out_npz, **c1, **c2, **c3)

    print(f"\nALL GPU-ACCELERATED BENCHMARKS COMPLETE in {time.time() - t0:.1f}s")
    print("Saved:", out_json)
    print("Saved:", out_npz)


if __name__ == "__main__":
    main()
