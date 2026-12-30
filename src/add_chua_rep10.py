"""Generate eta=10% (20 dB SNR) representative Chua double-scroll attractor, LLE,
and 600-slice RTX 3050 GPU bifurcation diagram cache without altering N_MC=50 tables.
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_accel
from dpc_wsindy import fit_chua_memristive, poly3_features
from run_benchmarks import benettin_lle, compute_poly3_rhs_and_jac

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")


def main():
    alpha, beta, m1, m3 = 10.0, 16.0, -1.27, 0.068

    def true_ode(t, s):
        x, y, z = s
        return [alpha * (y - (1.0 + m1) * x - m3 * x**3), x - y + z, -beta * y]

    dt = 0.015
    t = np.arange(0, 60.0, dt)
    sol = solve_ivp(true_ode, (t[0], t[-1]), [0.1, 0.0, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    X_true = sol.y.T
    stds = X_true.std(axis=0)

    # Independent seed matching eta=10% representative observation (20 dB SNR)
    rng = np.random.default_rng(202610)
    X_obs = X_true + rng.normal(0.0, 1.0, size=X_true.shape) * (0.10 * stds[None, :])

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

    cache = dict(np.load(os.path.join(RESULTS_DIR, "plot_cache.npz")))
    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json")) as f:
        metrics = json.load(f)

    lle10 = {"true": metrics["benchmark_3_chua_memristive"]["rep_20_lle"]["true"]}
    rep_xis = {}
    for m in ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]:
        Xi_h, _, _ = fit_chua_memristive(t, X_obs, method=m, threshold=0.18, sg_window=17)
        rep_xis[m] = Xi_h
        err = float(np.linalg.norm(Xi_h - Xi_true) / np.linalg.norm(Xi_true)) * 100.0
        rhs_h, jac_h = compute_poly3_rhs_and_jac(Xi_h, exps)
        s_m = solve_ivp(lambda ti, s, f=rhs_h: f(s), (0, 120.0), [0.1, 0.0, 0.0],
                        t_eval=np.arange(0, 120.0, 0.02), method="RK45", max_step=0.04, rtol=1e-7, atol=1e-9)
        if s_m.success and np.all(np.isfinite(s_m.y)) and np.max(np.abs(s_m.y)) < 40.0:
            cache[f"b3_10_{m}_xyz"] = s_m.y[:, 1000:]
        else:
            cache[f"b3_10_{m}_xyz"] = np.full((3, 1), np.nan)
        lv, _, lh = benettin_lle(rhs_h, jac_h, [0.5, 0.0, 0.0], dt=0.01, t_trans=25.0, t_eval=120.0)
        lle10[m] = None if (lv is None or not np.isfinite(lv)) else float(lv)
        cache[f"b3_10_lle_{m}"] = lh if lh is not None else np.full_like(cache["b3_lle_true"], np.nan)
        print(f"  eta=10% | {m:17s} | err={err:6.2f}% | LLE={lle10[m]}")

    # 600-slice high-resolution bifurcation diagram on RTX 3050 for DPC-WSINDy (eta=10%)
    n_alpha = 600
    scales = np.linspace(0.77, 1.07, n_alpha)
    pk_d, cnt_d, ms_bd = gpu_accel.poly3_bifurcation(rep_xis["DPC-WSINDy"], scales, max_peaks=48, t_end=260.0, t_trans=160.0, dt=0.005)
    oa, ox = [], []
    for i in range(n_alpha):
        c = int(cnt_d[i])
        if c > 0:
            oa.extend([float(alpha * scales[i])] * c)
            ox.extend(pk_d[i, :c].tolist())
    cache["b3_10_bif_dpc_a"] = np.array(oa)
    cache["b3_10_bif_dpc_x"] = np.array(ox)
    print(f"  GPU bifurcation (eta=10%, 600 slices): {ms_bd:.1f} ms, total points={len(oa)}")

    metrics["benchmark_3_chua_memristive"]["rep_10_lle"] = lle10
    metrics["benchmark_3_chua_memristive"]["rep_10_gpu_bif_ms"] = round(ms_bd, 2)
    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    np.savez_compressed(os.path.join(RESULTS_DIR, "plot_cache.npz"), **cache)
    print("Updated plot_cache.npz and benchmark_metrics.json.")


if __name__ == "__main__":
    main()
