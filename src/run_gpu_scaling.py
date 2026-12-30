"""Supplementary GPU Atlas & Scaling Benchmarks for DPC-WSINDy manuscript.

Executes on local NVIDIA GeForce RTX 3050 (sm_86) via libdpc_ext_cuda.so:
  1. 100x100 (10,000-point) 2D (alpha, beta) variational Benettin LLE stability atlas
     for both True Chua and eta=10% DPC-WSINDy Chua (chua_rep10).
  2. CPU (NumPy vectorized FP64 RK4) vs. RTX 3050 FP64 CUDA scaling benchmark on the
     forced Lienard (Duffing-VdP) oscillator across N_traj in {100, 500, 2000, 10000, 48400}.
  3. Single-trial DPC-WSINDy CPU identification latency on Benchmark I across
     signal lengths N in {1000, 3000, 6000, 12000} (cold-start vs. cached test matrices).
  4. Generates publication-quality Figure S1:
       manuscript/figures/figS1_lyapunov_chart_and_scaling.{pdf,png}

Outputs (strictly isolated files):
  results/gpu_scaling_metrics.json
  results/lyapunov_chart_cache.npz
  manuscript/figures/figS1_lyapunov_chart_and_scaling.{pdf,png}
"""

from __future__ import annotations

import argparse
import ctypes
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

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "src")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, SRC_DIR)
import dpc_wsindy
from dpc_wsindy import fit_chua_memristive, fit_lienard_oscillator, poly3_features
from run_benchmarks import benettin_lle, compute_poly3_rhs_and_jac

# ---------------------------------------------------------------------------
# Load libdpc_ext_cuda.so
# ---------------------------------------------------------------------------
_libcuda = ctypes.CDLL("/usr/lib/wsl/lib/libcuda.so", mode=ctypes.RTLD_GLOBAL)
_libcudart = ctypes.CDLL("/usr/local/cuda-12.4/lib64/libcudart.so", mode=ctypes.RTLD_GLOBAL)
_lib = ctypes.CDLL(os.path.join(SRC_DIR, "libdpc_ext_cuda.so"))

_DPTR = ctypes.POINTER(ctypes.c_double)
_IPTR = ctypes.POINTER(ctypes.c_int)

_lib.cuda_ext_device_info.argtypes = [ctypes.c_char_p, ctypes.c_int, _IPTR, _IPTR]
_lib.cuda_ext_device_info.restype = ctypes.c_int

_lib.cuda_poly3_lle_2d_grid.argtypes = [
    _DPTR, _DPTR, _DPTR,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    _DPTR, _DPTR, _DPTR,
]
_lib.cuda_poly3_lle_2d_grid.restype = ctypes.c_int

_lib.cuda_lienard_scaling_bench.argtypes = [
    _DPTR, _DPTR,
    ctypes.c_int, ctypes.c_int, ctypes.c_double,
    _DPTR, ctypes.c_int,
    _DPTR, _DPTR, _DPTR, _DPTR,
]
_lib.cuda_lienard_scaling_bench.restype = ctypes.c_int


def get_device_info() -> dict:
    buf = ctypes.create_string_buffer(256)
    sm = ctypes.c_int(0)
    mem = ctypes.c_int(0)
    rc = _lib.cuda_ext_device_info(buf, 256, ctypes.byref(sm), ctypes.byref(mem))
    if rc != 0:
        raise RuntimeError(f"cuda_ext_device_info failed rc={rc}")
    return {"name": buf.value.decode("utf-8"), "sm_count": int(sm.value), "mem_mb": int(mem.value)}


def gpu_lle_2d_grid(
    xi_base: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    alpha0: float = 10.0,
    beta0: float = 16.0,
    t_trans: float = 25.0,
    t_eval: float = 100.0,
    dt: float = 0.01,
    s0: tuple[float, float, float] = (0.5, 0.0, 0.0),
    clip: float = 100.0,
    do_warmup: bool = True,
) -> tuple[np.ndarray, float, float]:
    xb = np.ascontiguousarray(xi_base, dtype=np.float64)
    al = np.ascontiguousarray(alphas, dtype=np.float64)
    be = np.ascontiguousarray(betas, dtype=np.float64)
    n_a, n_b = len(al), len(be)
    n_trans = int(round(t_trans / dt))
    n_eval = int(round(t_eval / dt))
    out = np.full((n_b, n_a), np.nan, dtype=np.float64)
    kms = ctypes.c_double(0.0)
    ems = ctypes.c_double(0.0)
    rc = _lib.cuda_poly3_lle_2d_grid(
        xb.ctypes.data_as(_DPTR),
        al.ctypes.data_as(_DPTR),
        be.ctypes.data_as(_DPTR),
        n_a, n_b, float(alpha0), float(beta0),
        n_trans, n_eval, float(dt),
        float(s0[0]), float(s0[1]), float(s0[2]),
        float(clip), int(do_warmup),
        out.ctypes.data_as(_DPTR),
        ctypes.byref(kms), ctypes.byref(ems),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_poly3_lle_2d_grid failed rc={rc}")
    return out, float(kms.value), float(ems.value)


def gpu_lienard_bench(
    x0: np.ndarray,
    v0: np.ndarray,
    params14: np.ndarray,
    n_steps: int = 4000,
    dt: float = 0.02,
    do_warmup: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    x0c = np.ascontiguousarray(x0, dtype=np.float64)
    v0c = np.ascontiguousarray(v0, dtype=np.float64)
    pc = np.ascontiguousarray(params14, dtype=np.float64)
    n_traj = int(len(x0c))
    xo = np.zeros(n_traj, dtype=np.float64)
    vo = np.zeros(n_traj, dtype=np.float64)
    kms = ctypes.c_double(0.0)
    ems = ctypes.c_double(0.0)
    rc = _lib.cuda_lienard_scaling_bench(
        x0c.ctypes.data_as(_DPTR),
        v0c.ctypes.data_as(_DPTR),
        n_traj, int(n_steps), float(dt),
        pc.ctypes.data_as(_DPTR),
        int(do_warmup),
        xo.ctypes.data_as(_DPTR),
        vo.ctypes.data_as(_DPTR),
        ctypes.byref(kms), ctypes.byref(ems),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_lienard_scaling_bench failed rc={rc}")
    return xo, vo, float(kms.value), float(ems.value)


def cpu_lienard_rk4(
    x0: np.ndarray,
    v0: np.ndarray,
    params14: np.ndarray,
    n_steps: int = 4000,
    dt: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure vectorized NumPy FP64 RK4 integrator for forced Lienard oscillator."""
    k0, k1, k2, k3, k4, k5, c0, c1, c2, c3, f1, f2, w1, w2 = [float(p) for p in params14]
    x = x0.astype(np.float64, copy=True)
    v = v0.astype(np.float64, copy=True)
    h2 = 0.5 * dt
    h6 = dt / 6.0
    # Precompute forcing scalars
    s_arr = np.arange(n_steps, dtype=np.float64) * dt
    u0 = f1 * np.cos(w1 * s_arr) + f2 * np.sin(w2 * s_arr)
    um = f1 * np.cos(w1 * (s_arr + h2)) + f2 * np.sin(w2 * (s_arr + h2))
    u1 = f1 * np.cos(w1 * (s_arr + dt)) + f2 * np.sin(w2 * (s_arr + dt))

    for s in range(n_steps):
        f_0 = u0[s]
        f_m = um[s]
        f_1 = u1[s]

        k = k0 + x * (k1 + x * (k2 + x * (k3 + x * (k4 + x * k5))))
        c = c0 + x * (c1 + x * (c2 + x * c3))
        k1x = v
        k1v = f_0 - c * v - k

        xm = x + h2 * k1x
        vm = v + h2 * k1v
        k = k0 + xm * (k1 + xm * (k2 + xm * (k3 + xm * (k4 + xm * k5))))
        c = c0 + xm * (c1 + xm * (c2 + xm * c3))
        k2x = vm
        k2v = f_m - c * vm - k

        xm = x + h2 * k2x
        vm = v + h2 * k2v
        k = k0 + xm * (k1 + xm * (k2 + xm * (k3 + xm * (k4 + xm * k5))))
        c = c0 + xm * (c1 + xm * (c2 + xm * c3))
        k3x = vm
        k3v = f_m - c * vm - k

        xe = x + dt * k3x
        ve = v + dt * k3v
        k = k0 + xe * (k1 + xe * (k2 + xe * (k3 + xe * (k4 + xe * k5))))
        c = c0 + xe * (c1 + xe * (c2 + xe * c3))
        k4x = ve
        k4v = f_1 - c * ve - k

        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        v += h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return x, v


# ---------------------------------------------------------------------------
# 1. Reconstruct chua_rep10 exactly as in src/add_chua_rep10.py
# ---------------------------------------------------------------------------
def reconstruct_chua_rep10():
    alpha, beta, m1, m3 = 10.0, 16.0, -1.27, 0.068

    def true_ode(t, s):
        x, y, z = s
        return [alpha * (y - (1.0 + m1) * x - m3 * x**3), x - y + z, -beta * y]

    dt = 0.015
    t = np.arange(0, 60.0, dt)
    sol = solve_ivp(true_ode, (t[0], t[-1]), [0.1, 0.0, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    X_true = sol.y.T
    stds = X_true.std(axis=0)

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

    Xi_dpc, _, _ = fit_chua_memristive(t, X_obs, method="DPC-WSINDy", threshold=0.18, sg_window=17)
    rel_err_pct = float(np.linalg.norm(Xi_dpc - Xi_true) / np.linalg.norm(Xi_true)) * 100.0
    return Xi_true, Xi_dpc, exps, rel_err_pct


def run_lle_atlas():
    print("\n=== [1] 100x100 2D (alpha, beta) Variational Benettin LLE Atlas ===")
    Xi_true, Xi_dpc, exps, rel_err_pct = reconstruct_chua_rep10()
    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json")) as f:
        bm = json.load(f)
    ref_lle10 = bm["benchmark_3_chua_memristive"]["rep_10_lle"]
    print(f"Reconstructed chua_rep10 DPC-WSINDy Xi rel_err = {rel_err_pct:.4f}%")

    # Cross-check single nominal point GPU vs CPU (exact same t_trans=25, t_eval=100, dt=0.01)
    rhs_t, jac_t = compute_poly3_rhs_and_jac(Xi_true, exps)
    rhs_d, jac_d = compute_poly3_rhs_and_jac(Xi_dpc, exps)
    cpu_t, _, _ = benettin_lle(rhs_t, jac_t, [0.5, 0.0, 0.0], dt=0.01, t_trans=25.0, t_eval=100.0, clip=100.0)
    cpu_d, _, _ = benettin_lle(rhs_d, jac_d, [0.5, 0.0, 0.0], dt=0.01, t_trans=25.0, t_eval=100.0, clip=100.0)
    gpu_t_nom, _, _ = gpu_lle_2d_grid(Xi_true, np.array([10.0]), np.array([16.0]), t_trans=25.0, t_eval=100.0, dt=0.01, do_warmup=True)
    gpu_d_nom, _, _ = gpu_lle_2d_grid(Xi_dpc, np.array([10.0]), np.array([16.0]), t_trans=25.0, t_eval=100.0, dt=0.01, do_warmup=False)
    diff_t = abs(float(gpu_t_nom[0, 0]) - float(cpu_t))
    diff_d = abs(float(gpu_d_nom[0, 0]) - float(cpu_d))
    print(f"Nominal (10,16) True: CPU={cpu_t:.6f}, GPU={float(gpu_t_nom[0,0]):.6f}, |diff|={diff_t:.2e} (ref t_eval=120: {ref_lle10['true']:.6f})")
    print(f"Nominal (10,16) DPC : CPU={cpu_d:.6f}, GPU={float(gpu_d_nom[0,0]):.6f}, |diff|={diff_d:.2e} (ref t_eval=120: {ref_lle10['DPC-WSINDy']:.6f})")

    # 100 x 100 = 10,000-point atlas
    n_alpha, n_beta = 100, 100
    alphas = np.linspace(7.0, 12.5, n_alpha)
    betas = np.linspace(11.0, 21.0, n_beta)

    t0 = time.perf_counter()
    lle_true, kms_t, ems_t = gpu_lle_2d_grid(
        Xi_true, alphas, betas, alpha0=10.0, beta0=16.0,
        t_trans=25.0, t_eval=100.0, dt=0.01, s0=(0.5, 0.0, 0.0), clip=100.0, do_warmup=True,
    )
    wall_t_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    lle_dpc, kms_d, ems_d = gpu_lle_2d_grid(
        Xi_dpc, alphas, betas, alpha0=10.0, beta0=16.0,
        t_trans=25.0, t_eval=100.0, dt=0.01, s0=(0.5, 0.0, 0.0), clip=100.0, do_warmup=False,
    )
    wall_d_ms = (time.perf_counter() - t0) * 1000.0

    # Metrics
    b_true = np.isfinite(lle_true)
    b_dpc = np.isfinite(lle_dpc)
    b_both = b_true & b_dpc
    n_grid = n_alpha * n_beta

    thresh = 0.02
    ch_true_all = b_true & (lle_true > thresh)
    ch_dpc_all = b_dpc & (lle_dpc > thresh)

    # All-grid 2-class (chaotic vs non-chaotic/diverged)
    acc_all = float(np.mean(ch_true_all == ch_dpc_all))
    # Jointly bounded 2-class (chaotic vs regular)
    ch_true_jb = lle_true[b_both] > thresh
    ch_dpc_jb = lle_dpc[b_both] > thresh
    acc_jb = float(np.mean(ch_true_jb == ch_dpc_jb)) if np.any(b_both) else float("nan")

    # 3-class (chaotic, regular-bounded, diverged)
    cls_true = np.where(~b_true, 2, np.where(lle_true > thresh, 1, 0))
    cls_dpc = np.where(~b_dpc, 2, np.where(lle_dpc > thresh, 1, 0))
    acc_3cls = float(np.mean(cls_true == cls_dpc))

    # IoU (Jaccard index) for chaotic region
    inter_all = int(np.sum(ch_true_all & ch_dpc_all))
    union_all = int(np.sum(ch_true_all | ch_dpc_all))
    iou_all = float(inter_all / union_all) if union_all > 0 else float("nan")

    inter_jb = int(np.sum(ch_true_jb & ch_dpc_jb))
    union_jb = int(np.sum(ch_true_jb | ch_dpc_jb))
    iou_jb = float(inter_jb / union_jb) if union_jb > 0 else float("nan")

    # Error statistics over jointly bounded points
    err = lle_dpc[b_both] - lle_true[b_both]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    med_ae = float(np.median(np.abs(err)))

    metrics = {
        "n_alpha": n_alpha,
        "n_beta": n_beta,
        "n_grid": n_grid,
        "alpha_range": [7.0, 12.5],
        "beta_range": [11.0, 21.0],
        "alpha0": 10.0,
        "beta0": 16.0,
        "dt": 0.01,
        "t_trans": 25.0,
        "t_eval": 100.0,
        "clip": 100.0,
        "chaos_threshold": thresh,
        "s0": [0.5, 0.0, 0.0],
        "chua_rep10_xi_rel_err_pct": rel_err_pct,
        "nominal_crosscheck": {
            "true_cpu_teval100": float(cpu_t),
            "true_gpu_teval100": float(gpu_t_nom[0, 0]),
            "true_abs_diff": float(diff_t),
            "dpc_cpu_teval100": float(cpu_d),
            "dpc_gpu_teval100": float(gpu_d_nom[0, 0]),
            "dpc_abs_diff": float(diff_d),
            "ref_true_teval120": float(ref_lle10["true"]),
            "ref_dpc_teval120": float(ref_lle10["DPC-WSINDy"]),
        },
        "bounded_count_true": int(np.sum(b_true)),
        "bounded_count_dpc": int(np.sum(b_dpc)),
        "bounded_count_both": int(np.sum(b_both)),
        "bounded_frac_true": float(np.mean(b_true)),
        "bounded_frac_dpc": float(np.mean(b_dpc)),
        "bounded_frac_both": float(np.mean(b_both)),
        "diverged_count_true": int(n_grid - np.sum(b_true)),
        "diverged_count_dpc": int(n_grid - np.sum(b_dpc)),
        "chaotic_count_true": int(np.sum(ch_true_all)),
        "chaotic_count_dpc": int(np.sum(ch_dpc_all)),
        "chaotic_frac_true_of_all": float(np.mean(ch_true_all)),
        "chaotic_frac_dpc_of_all": float(np.mean(ch_dpc_all)),
        "chaotic_accuracy_all_grid": acc_all,
        "chaotic_accuracy_jointly_bounded": acc_jb,
        "three_class_accuracy": acc_3cls,
        "chaotic_iou_all_grid": iou_all,
        "chaotic_iou_jointly_bounded": iou_jb,
        "lle_mae_jointly_bounded": mae,
        "lle_rmse_jointly_bounded": rmse,
        "lle_median_ae_jointly_bounded": med_ae,
        "gpu_runtime_true_kernel_ms": kms_t,
        "gpu_runtime_true_e2e_ms": ems_t,
        "gpu_runtime_true_wall_ms": wall_t_ms,
        "gpu_runtime_dpc_kernel_ms": kms_d,
        "gpu_runtime_dpc_e2e_ms": ems_d,
        "gpu_runtime_dpc_wall_ms": wall_d_ms,
    }

    np.savez_compressed(
        os.path.join(RESULTS_DIR, "lyapunov_chart_cache.npz"),
        alphas=alphas,
        betas=betas,
        lle_true=lle_true,
        lle_dpc=lle_dpc,
        Xi_true=Xi_true,
        Xi_dpc=Xi_dpc,
    )

    print(f"Bounded: True={metrics['bounded_frac_true']*100:.2f}% ({metrics['bounded_count_true']}/{n_grid}), "
          f"DPC={metrics['bounded_frac_dpc']*100:.2f}% ({metrics['bounded_count_dpc']}/{n_grid}), "
          f"Both={metrics['bounded_frac_both']*100:.2f}%")
    print(f"Chaotic (lambda_max > 0.02): True={metrics['chaotic_count_true']}, DPC={metrics['chaotic_count_dpc']}")
    print(f"Accuracy (all): {acc_all*100:.2f}% | Accuracy (jointly bounded): {acc_jb*100:.2f}% | 3-class acc: {acc_3cls*100:.2f}%")
    print(f"IoU (all): {iou_all:.4f} | IoU (jointly bounded): {iou_jb:.4f}")
    print(f"LLE MAE={mae:.4f}, RMSE={rmse:.4f}, MedAE={med_ae:.4f}")
    print(f"GPU time (10k pts): True kernel={kms_t:.1f} ms (e2e={ems_t:.1f} ms), DPC kernel={kms_d:.1f} ms (e2e={ems_d:.1f} ms)")
    return metrics


# ---------------------------------------------------------------------------
# 2. CPU vs. RTX 3050 FP64 RK4 Scaling Benchmark
# ---------------------------------------------------------------------------
def run_lienard_scaling():
    print("\n=== [2] CPU vs. RTX 3050 FP64 RK4 Scaling Benchmark (Forced Lienard) ===")
    # Exact Benchmark I parameters: [k0..k5, c0..c3, f1, f2, w1, w2]
    params14 = np.array([
        0.0, -1.00, 0.25, 1.00, 0.0, 0.0,
        -0.25, 0.0, 0.50, 0.0,
        0.45, 0.35, 0.85, 1.37,
    ], dtype=np.float64)
    t_end = 80.0
    dt = 0.02
    n_steps = int(round(t_end / dt))  # 4000 steps
    n_list = [100, 500, 2000, 10000, 48400]
    rng = np.random.default_rng(42)

    rows = []
    for n_traj in n_list:
        x0 = rng.uniform(-2.0, 2.0, size=n_traj)
        v0 = rng.uniform(-2.0, 2.0, size=n_traj)

        # GPU timing (1 explicit warmup + 3 timed runs, take median)
        xg, vg, _, _ = gpu_lienard_bench(x0, v0, params14, n_steps=n_steps, dt=dt, do_warmup=True)
        kms_list, ems_list = [], []
        for _ in range(3):
            xg, vg, kms, ems = gpu_lienard_bench(x0, v0, params14, n_steps=n_steps, dt=dt, do_warmup=False)
            kms_list.append(kms)
            ems_list.append(ems)
        gpu_kernel_ms = float(np.median(kms_list))
        gpu_e2e_ms = float(np.median(ems_list))

        # CPU vectorized NumPy FP64 RK4 (3 repeats for N<=2000, 1 repeat for N>=10000)
        cpu_reps = 3 if n_traj <= 2000 else 1
        cpu_times = []
        for _ in range(cpu_reps):
            t0 = time.perf_counter()
            xc, vc = cpu_lienard_rk4(x0, v0, params14, n_steps=n_steps, dt=dt)
            cpu_times.append((time.perf_counter() - t0) * 1000.0)
        cpu_ms = float(np.median(cpu_times))

        max_diff_x = float(np.max(np.abs(xg - xc)))
        max_diff_v = float(np.max(np.abs(vg - vc)))
        speedup_kernel = cpu_ms / gpu_kernel_ms
        speedup_e2e = cpu_ms / gpu_e2e_ms

        rows.append({
            "n_traj": int(n_traj),
            "cpu_ms": cpu_ms,
            "gpu_kernel_ms": gpu_kernel_ms,
            "gpu_e2e_ms": gpu_e2e_ms,
            "speedup_kernel": speedup_kernel,
            "speedup_e2e": speedup_e2e,
            "max_abs_diff_x": max_diff_x,
            "max_abs_diff_v": max_diff_v,
        })
        print(f"  N={n_traj:5d} | CPU={cpu_ms:8.2f} ms | GPU kernel={gpu_kernel_ms:6.2f} ms (e2e={gpu_e2e_ms:6.2f} ms) | "
              f"Speedup={speedup_kernel:6.1f}x (e2e {speedup_e2e:5.1f}x) | max|dx|={max_diff_x:.2e}, max|dv|={max_diff_v:.2e}")

    return {
        "system": "forced_lienard_duffing_vdp",
        "t_end": t_end,
        "dt": dt,
        "n_steps": n_steps,
        "precision": "FP64",
        "n_traj_list": n_list,
        "results": rows,
    }


# ---------------------------------------------------------------------------
# 3. Single-trial DPC-WSINDy CPU identification latency vs. signal length N
# ---------------------------------------------------------------------------
def run_cpu_dpc_latency():
    print("\n=== [3] Single-Trial DPC-WSINDy CPU Identification Latency (Benchmark I) ===")
    theta_true = np.array([
        0.0, -1.00, 0.25, 1.00, 0.0, 0.0,
        -0.25, 0.0, 0.50, 0.0,
        0.45, 0.35,
    ])
    w1, w2 = 0.85, 1.37
    dt = 0.02
    n_list = [1000, 3000, 6000, 12000]
    n_reps = 5
    rng = np.random.default_rng(202604)

    def true_ode(ti, s):
        x, v = s
        k = theta_true[1] * x + theta_true[2] * x**2 + theta_true[3] * x**3
        c = theta_true[6] + theta_true[8] * x**2
        return [v, theta_true[10] * np.cos(w1 * ti) + theta_true[11] * np.sin(w2 * ti) - c * v - k]

    rows = []
    for N in n_list:
        t = np.arange(N, dtype=np.float64) * dt
        u_cos = np.cos(w1 * t)
        u_sin = np.sin(w2 * t)
        sol = solve_ivp(true_ode, (t[0], t[-1]), [0.4, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
        x_true = sol.y[0]
        sig = 0.20 * float(np.std(x_true))
        x_obs = x_true + rng.normal(0.0, sig, size=N)

        # Cold-start timings (clear test-function cache before each run)
        cold_ms = []
        errs = []
        for _ in range(n_reps):
            dpc_wsindy._TEST_FN_CACHE.clear()
            t0 = time.perf_counter()
            th_hat, _ = fit_lienard_oscillator(t, x_obs, u_cos, u_sin, method="DPC-WSINDy", threshold=0.06, sg_window=35)
            cold_ms.append((time.perf_counter() - t0) * 1000.0)
            errs.append(float(np.linalg.norm(th_hat - theta_true) / np.linalg.norm(theta_true)) * 100.0)

        # Warm/cached timings (test-function cache already populated for this N)
        warm_ms = []
        for _ in range(n_reps):
            t0 = time.perf_counter()
            th_hat, _ = fit_lienard_oscillator(t, x_obs, u_cos, u_sin, method="DPC-WSINDy", threshold=0.06, sg_window=35)
            warm_ms.append((time.perf_counter() - t0) * 1000.0)

        row = {
            "N": int(N),
            "T_sec": float(N * dt),
            "dt": dt,
            "noise_eta": 0.20,
            "n_reps": n_reps,
            "cold_median_ms": float(np.median(cold_ms)),
            "cold_mean_ms": float(np.mean(cold_ms)),
            "cold_std_ms": float(np.std(cold_ms)),
            "warm_median_ms": float(np.median(warm_ms)),
            "warm_mean_ms": float(np.mean(warm_ms)),
            "warm_std_ms": float(np.std(warm_ms)),
            "rel_err_pct": float(np.mean(errs)),
        }
        rows.append(row)
        print(f"  N={N:5d} (T={N*dt:5.0f}s) | cold={row['cold_median_ms']:6.2f} ms (sd {row['cold_std_ms']:4.2f}) | "
              f"warm={row['warm_median_ms']:5.2f} ms (sd {row['warm_std_ms']:4.2f}) | err={row['rel_err_pct']:.2f}%")

    return {
        "benchmark": "benchmark_1_duffing_vdp",
        "method": "DPC-WSINDy",
        "dt": dt,
        "noise_eta": 0.20,
        "n_reps": n_reps,
        "results": rows,
    }


# ---------------------------------------------------------------------------
# 4. Figure S1 (Publication-quality double-column standards)
# ---------------------------------------------------------------------------
def make_figure_s1(metrics: dict):
    print("\n=== [4] Generating Figure S1 ===")
    MM_TO_IN = 1.0 / 25.4
    W_DOUBLE = 174.0 * MM_TO_IN  # 6.85 in exact journal double-column width

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.titleweight": "regular",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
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

    def style_open_axes(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(top=False, right=False)

    def panel_tag(ax, letter: str, dx: float = -0.17, dy: float = 1.05):
        ax.text(dx, dy, letter, transform=ax.transAxes,
                fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111")

    cache = np.load(os.path.join(RESULTS_DIR, "lyapunov_chart_cache.npz"))
    alphas = cache["alphas"]
    betas = cache["betas"]
    lle_true = cache["lle_true"]
    lle_dpc = cache["lle_dpc"]
    am = metrics["lle_atlas"]
    sc = metrics["lienard_gpu_scaling"]["results"]
    lat = metrics["dpc_cpu_latency"]["results"]

    # Diverging colormap centered at 0, gray for NaN/diverged
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#CBD5E1")

    # Symmetric or clipped bounds centered at 0
    finite_vals = np.concatenate([lle_true[np.isfinite(lle_true)], lle_dpc[np.isfinite(lle_dpc)]])
    vabs = float(np.percentile(np.abs(finite_vals), 99.0))
    vabs = max(0.35, min(0.55, round(vabs, 2)))
    vmin, vmax = -vabs, vabs

    fig = plt.figure(figsize=(W_DOUBLE, 5.15))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.12, 0.95],
        hspace=0.40, wspace=0.28,
        left=0.085, right=0.90, top=0.93, bottom=0.095,
    )

    extent = [float(alphas[0]), float(alphas[-1]), float(betas[0]), float(betas[-1])]
    AA, BB = np.meshgrid(alphas, betas)

    # Panel a: True Chua 2D (alpha, beta) LLE atlas
    ax_a = fig.add_subplot(gs[0, 0])
    im_a = ax_a.imshow(
        np.ma.masked_invalid(lle_true),
        origin="lower", extent=extent, aspect="auto",
        cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
    )
    ax_a.contour(AA, BB, np.where(np.isfinite(lle_true), lle_true, -999.0),
                 levels=[0.02], colors=["#111111"], linewidths=0.75, linestyles="-")
    ax_a.plot(10.0, 16.0, marker="*", markersize=7.5, color="#FDE047",
              markeredgecolor="#111111", markeredgewidth=0.65, zorder=5,
              label=r"Nominal $(\alpha_0,\beta_0)=(10,16)$")
    ax_a.set_xlabel(r"Parameter $\alpha$")
    ax_a.set_ylabel(r"Parameter $\beta$")
    ax_a.set_title(r"True Chua LLE atlas ($10^4$ pts, " + f"{am['gpu_runtime_true_kernel_ms']:.0f} ms)")
    ax_a.legend(loc="upper left", fontsize=6.0, handletextpad=0.35, borderpad=0.28)
    panel_tag(ax_a, "a", dx=-0.18, dy=1.04)

    # Panel b: DPC-WSINDy (eta=10%) 2D (alpha, beta) LLE atlas
    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(
        np.ma.masked_invalid(lle_dpc),
        origin="lower", extent=extent, aspect="auto",
        cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
    )
    ax_b.contour(AA, BB, np.where(np.isfinite(lle_dpc), lle_dpc, -999.0),
                 levels=[0.02], colors=["#111111"], linewidths=0.75, linestyles="-")
    ax_b.plot(10.0, 16.0, marker="*", markersize=7.5, color="#FDE047",
              markeredgecolor="#111111", markeredgewidth=0.65, zorder=5)
    ax_b.set_xlabel(r"Parameter $\alpha$")
    ax_b.set_ylabel(r"Parameter $\beta$")
    ax_b.set_title(r"DPC-WSINDy ($\eta=10\%$, " + f"{am['gpu_runtime_dpc_kernel_ms']:.0f} ms)")
    # Compact metric callout box
    callout = (
        f"Acc.: {am['chaotic_accuracy_all_grid']*100:.1f}%\n"
        f"IoU: {am['chaotic_iou_all_grid']:.3f}\n"
        f"MAE: {am['lle_mae_jointly_bounded']:.3f}"
    )
    ax_b.text(
        0.03, 0.96, callout, transform=ax_b.transAxes,
        fontsize=6.2, va="top", ha="left", color="#111111",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#94A3B8", alpha=0.92, lw=0.6),
    )
    panel_tag(ax_b, "b", dx=-0.18, dy=1.04)

    # Shared colorbar on the right of top row
    pos_b = ax_b.get_position()
    cax = fig.add_axes([pos_b.x1 + 0.016, pos_b.y0, 0.016, pos_b.height])
    cb = fig.colorbar(im_b, cax=cax)
    cb.set_label(r"Largest Lyapunov exponent $\lambda_{\max}$", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.8, length=2.5, width=0.55)
    cb.ax.axhline(0.02, color="#111111", lw=0.85)

    # Panel c: Log-log CPU vs RTX 3050 FP64 CUDA scaling
    ax_c = fig.add_subplot(gs[1, 0])
    style_open_axes(ax_c)
    nt = np.array([r["n_traj"] for r in sc], dtype=float)
    t_cpu = np.array([r["cpu_ms"] for r in sc], dtype=float)
    t_gk = np.array([r["gpu_kernel_ms"] for r in sc], dtype=float)
    t_ge = np.array([r["gpu_e2e_ms"] for r in sc], dtype=float)
    spk = np.array([r["speedup_kernel"] for r in sc], dtype=float)

    ax_c.loglog(nt, t_cpu, "-o", color="#1A1A1A", lw=1.45, ms=4.2, label="CPU NumPy FP64", zorder=4)
    ax_c.loglog(nt, t_ge, "--^", color="#009E73", lw=1.25, ms=5.8, markerfacecolor="none",
                markeredgewidth=1.05, label="RTX 3050 (end-to-end)", zorder=2)
    ax_c.loglog(nt, t_gk, "-s", color="#005AB5", lw=1.35, ms=3.3, label="RTX 3050 (kernel only)", zorder=3)

    # Annotate kernel speedups cleanly above CPU points
    offsets = [(0, 6), (0, 6), (0, 6), (0, 6), (-6, 6)]
    for x_i, y_i, s_i, (dx_pt, dy_pt) in zip(nt, t_cpu, spk, offsets):
        ax_c.annotate(
            f"{s_i:.0f}×" if s_i >= 10 else f"{s_i:.1f}×",
            xy=(x_i, y_i), xytext=(dx_pt, dy_pt),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=6.2, fontweight="bold", color="#005AB5",
        )

    ax_c.set_xlim(70, 75000)
    ax_c.set_ylim(min(t_gk.min(), t_cpu.min()) * 0.45, t_cpu.max() * 4.2)
    ax_c.set_xlabel(r"Number of trajectories $N_{\mathrm{traj}}$")
    ax_c.set_ylabel("Wall-clock time (ms)")
    ax_c.set_title(r"FP64 RK4 scaling ($t\in[0,80]$, $\Delta t=0.02$)")
    ax_c.grid(True, which="major")
    ax_c.legend(loc="upper left", fontsize=6.1, borderpad=0.3, handlelength=1.8)
    panel_tag(ax_c, "c", dx=-0.18, dy=1.05)

    # Panel d: Single-trial DPC-WSINDy CPU identification latency vs N
    ax_d = fig.add_subplot(gs[1, 1])
    style_open_axes(ax_d)
    ns = np.array([r["N"] for r in lat], dtype=float)
    c_med = np.array([r["cold_median_ms"] for r in lat], dtype=float)
    w_med = np.array([r["warm_median_ms"] for r in lat], dtype=float)
    xp = np.arange(len(lat))
    bw = 0.36

    b1 = ax_d.bar(xp - bw / 2, c_med, width=bw, color="#005AB5", edgecolor="#111111", lw=0.35, label="Cold-start (build test mat.)")
    b2 = ax_d.bar(xp + bw / 2, w_med, width=bw, color="#009E73", edgecolor="#111111", lw=0.35, label="Cached test matrix")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2.0, h + max(c_med) * 0.022,
                      f"{h:.1f}" if h < 100 else f"{h:.0f}",
                      ha="center", va="bottom", fontsize=5.9, color="#222222")

    ax_d.set_xticks(xp)
    ax_d.set_xticklabels([f"{int(n):,}" for n in ns], fontsize=7.0)
    ax_d.set_ylim(0, max(c_med) * 1.28)
    ax_d.set_xlabel(r"Signal length $N$ ($\Delta t=0.02$)")
    ax_d.set_ylabel("Median CPU latency (ms)")
    ax_d.set_title(r"DPC-WSINDy CPU latency (Bench. I, $\eta=20\%$)")
    ax_d.grid(True, axis="y")
    ax_d.legend(loc="upper left", fontsize=6.1, borderpad=0.3)
    panel_tag(ax_d, "d", dx=-0.18, dy=1.05)

    out_pdf = os.path.join(FIG_DIR, "figS1_lyapunov_chart_and_scaling.pdf")
    out_png = os.path.join(FIG_DIR, "figS1_lyapunov_chart_and_scaling.png")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")
    print(f"Saved {out_png} (600 DPI)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="Regenerate Figure S1 from saved JSON/NPZ.")
    args = parser.parse_args()

    metrics_path = os.path.join(RESULTS_DIR, "gpu_scaling_metrics.json")
    if args.plot_only:
        with open(metrics_path) as f:
            metrics = json.load(f)
        make_figure_s1(metrics)
        return

    dev = get_device_info()
    print(f"GPU Device: {dev['name']} ({dev['sm_count']} SMs, {dev['mem_mb']} MB)")

    lle_metrics = run_lle_atlas()
    scaling_metrics = run_lienard_scaling()
    latency_metrics = run_cpu_dpc_latency()

    metrics = {
        "gpu_device": dev,
        "lle_atlas": lle_metrics,
        "lienard_gpu_scaling": scaling_metrics,
        "dpc_cpu_latency": latency_metrics,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics to {metrics_path}")

    make_figure_s1(metrics)


if __name__ == "__main__":
    main()
