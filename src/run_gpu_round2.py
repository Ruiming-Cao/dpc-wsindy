"""Round 2 GPU verification on NVIDIA GeForce RTX 3050 (FP64 CUDA 12.4):
  1. 50-trial Benchmark III (memristive Chua) Benettin LLE distribution across
     eta in {5%, 10%, 20%} and 4 methods (600 models in parallel via CUDA).
  2. 50-trial double-scroll onset threshold alpha_c scan at eta=10% across
     True + WSINDy + mWSINDy-Debiased + DPC-WSINDy (151 x 100 = 15,100 slices).
  3. 220 x 220 (48,400-trajectory) FP64 basins of attraction for the non-polynomial
     QZS isolator at bistable overhang Omega=0.66, f0=0.030: True exact ODE vs.
     median-trial DPC-WSINDy vs. median-trial mWSINDy-Debiased (145,200 rollouts).

Strict file isolation: writes ONLY to
  results/gpu_round2_metrics.json
  results/gpu_round2_cache.npz
  manuscript/figures/figS4_chua_lle_and_qzs_basin.{pdf,png}
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.integrate import solve_ivp

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "src")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
sys.path.insert(0, SRC_DIR)

from dpc_wsindy import fit_chua_memristive, poly3_features

LIB_PATH = os.path.join(SRC_DIR, "libdpc_r2_cuda.so")
METHODS = ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]


# ---------------------------------------------------------------------------
# ctypes binding for libdpc_r2_cuda.so
# ---------------------------------------------------------------------------
def load_cuda_lib():
    lib = ctypes.CDLL(LIB_PATH)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)

    lib.cuda_r2_device_info.argtypes = [ctypes.c_char_p, ctypes.c_int, c_ip, c_ip]
    lib.cuda_r2_device_info.restype = ctypes.c_int

    lib.cuda_poly3_lle_batch.argtypes = [
        c_dp, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int,
        c_dp, c_dp, c_dp,
    ]
    lib.cuda_poly3_lle_batch.restype = ctypes.c_int

    lib.cuda_poly3_alpha_crit_batch.argtypes = [
        c_dp, c_dp, ctypes.c_int, ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        c_ip, c_dp, c_dp,
    ]
    lib.cuda_poly3_alpha_crit_batch.restype = ctypes.c_int

    lib.cuda_qzs_basin_2d.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        c_dp, c_ip, c_dp, c_dp,
    ]
    lib.cuda_qzs_basin_2d.restype = ctypes.c_int
    return lib


def get_device_info(lib) -> dict:
    buf = ctypes.create_string_buffer(256)
    sm = ctypes.c_int()
    mem = ctypes.c_int()
    rc = lib.cuda_r2_device_info(buf, 256, ctypes.byref(sm), ctypes.byref(mem))
    if rc != 0:
        raise RuntimeError(f"cuda_r2_device_info failed with code {rc}")
    return {
        "name": buf.value.decode("utf-8"),
        "sm_count": int(sm.value),
        "mem_mb": int(mem.value),
    }


def compute_f1_support(est: np.ndarray, true: np.ndarray, tol: float = 1e-2) -> float:
    p = np.abs(est) > tol
    g = np.abs(true) > tol
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 1.0


def run_lle_batch(lib, Xis: np.ndarray, dt=0.01, t_trans=25.0, t_eval=100.0,
                  s0=(0.5, 0.0, 0.0), clip=100.0, do_warmup=1):
    Xis_c = np.ascontiguousarray(Xis, dtype=np.float64)
    N = int(Xis_c.shape[0])
    out = np.empty(N, dtype=np.float64)
    kms = ctypes.c_double()
    ems = ctypes.c_double()
    rc = lib.cuda_poly3_lle_batch(
        Xis_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        N,
        int(round(t_trans / dt)),
        int(round(t_eval / dt)),
        float(dt),
        float(s0[0]), float(s0[1]), float(s0[2]),
        float(clip),
        int(do_warmup),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(kms),
        ctypes.byref(ems),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_poly3_lle_batch failed with code {rc}")
    return out, float(kms.value), float(ems.value)


def run_alpha_crit_batch(lib, Xis: np.ndarray, alphas: np.ndarray, alpha0=10.0,
                         dt=0.01, t_trans=60.0, t_eval=60.0,
                         s0=(0.5, 0.0, 0.0), clip=100.0, scroll_thresh=0.5):
    Xis_c = np.ascontiguousarray(Xis, dtype=np.float64)
    a_c = np.ascontiguousarray(alphas, dtype=np.float64)
    N_m = int(Xis_c.shape[0])
    N_a = int(a_c.shape[0])
    flags = np.empty((N_m, N_a), dtype=np.int32)
    kms = ctypes.c_double()
    ems = ctypes.c_double()
    rc = lib.cuda_poly3_alpha_crit_batch(
        Xis_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        a_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        N_m, N_a,
        float(alpha0),
        int(round(t_trans / dt)),
        int(round(t_eval / dt)),
        float(dt),
        float(s0[0]), float(s0[1]), float(s0[2]),
        float(clip), float(scroll_thresh),
        flags.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(kms),
        ctypes.byref(ems),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_poly3_alpha_crit_batch failed with code {rc}")
    return flags, float(kms.value), float(ems.value)


def run_qzs_basin(lib, is_exact: int, theta10: np.ndarray | None,
                  nx=220, ny=220, x_range=(-0.9, 0.9), v_range=(-0.9, 0.9),
                  zeta=0.04, alpha_h=0.85, gamma=0.65,
                  f0=0.030, Om=0.66, t_trans=120.0, t_eval=40.0, dt=0.01,
                  blow_thresh=40.0, upper_thresh=0.283):
    amp = np.empty((ny, nx), dtype=np.float64)
    cls = np.empty((ny, nx), dtype=np.int32)
    kms = ctypes.c_double()
    ems = ctypes.c_double()
    if theta10 is not None:
        th_c = np.ascontiguousarray(theta10, dtype=np.float64)
        th_ptr = th_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    else:
        th_ptr = ctypes.POINTER(ctypes.c_double)()

    rc = lib.cuda_qzs_basin_2d(
        int(nx), int(ny),
        float(x_range[0]), float(x_range[1]),
        float(v_range[0]), float(v_range[1]),
        int(is_exact),
        float(zeta), float(alpha_h), float(gamma),
        th_ptr,
        float(f0), float(Om),
        int(round(t_trans / dt)),
        int(round(t_eval / dt)),
        float(dt),
        float(blow_thresh), float(upper_thresh),
        amp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(kms),
        ctypes.byref(ems),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_qzs_basin_2d failed with code {rc}")
    return amp, cls, float(kms.value), float(ems.value)


def first_alpha_crit(alphas: np.ndarray, row_flags: np.ndarray) -> float | None:
    hits = np.where(row_flags == 1)[0]
    if len(hits) == 0:
        return None
    return float(alphas[int(hits[0])])


def sustained_alpha_crit(alphas: np.ndarray, row_flags: np.ndarray) -> float | None:
    n = len(row_flags)
    for i in range(n - 2):
        if row_flags[i] == 1 and int(np.sum(row_flags[i : i + 3] == 1)) >= 2:
            return float(alphas[i])
    return first_alpha_crit(alphas, row_flags)


def main():
    t0 = time.time()
    lib = load_cuda_lib()
    ginfo = get_device_info(lib)
    print(f"Active GPU: {ginfo['name']} ({ginfo['sm_count']} SMs, {ginfo['mem_mb']} MiB)")

    # =====================================================================
    # Part 1: Benchmark III 50-trial Identification + GPU Benettin LLE Batch
    # =====================================================================
    print("\n=== Part 1: 50-Trial Memristive Chua Identification + RTX 3050 LLE Batch ===")
    alpha, beta, m1, m3 = 10.0, 16.0, -1.27, 0.068

    def true_chua(ti, s):
        x, y, z = s
        return [alpha * (y - (1.0 + m1) * x - m3 * x**3), x - y + z, -beta * y]

    dt_id = 0.015
    t_id = np.arange(0.0, 60.0, dt_id)
    sol = solve_ivp(true_chua, (t_id[0], t_id[-1]), [0.1, 0.0, 0.0],
                    t_eval=t_id, method="DOP853", rtol=1e-10, atol=1e-12)
    X_true = sol.y.T
    stds = X_true.std(axis=0)

    _, exps = poly3_features(X_true[:2], sigmas=None)
    idx_map = {e: i for i, e in enumerate(exps)}
    Xi_true = np.zeros((20, 3), dtype=np.float64)
    Xi_true[idx_map[(0, 1, 0)], 0] = alpha
    Xi_true[idx_map[(1, 0, 0)], 0] = -alpha * (1.0 + m1)
    Xi_true[idx_map[(3, 0, 0)], 0] = -alpha * m3
    Xi_true[idx_map[(1, 0, 0)], 1] = 1.0
    Xi_true[idx_map[(0, 1, 0)], 1] = -1.0
    Xi_true[idx_map[(0, 0, 1)], 1] = 1.0
    Xi_true[idx_map[(0, 1, 0)], 2] = -beta

    noise_levels = [0.05, 0.10, 0.20]
    sg_map = {0.05: 13, 0.10: 17, 0.20: 21}
    n_mc = 50
    rng = np.random.default_rng(2026)

    xis_all = {}  # (nl, method) -> (50, 20, 3)
    id_stats = {}
    t_id_start = time.time()
    for nl in noise_levels:
        sg_w = sg_map[nl]
        for m in METHODS:
            xis_all[(nl, m)] = np.zeros((n_mc, 20, 3), dtype=np.float64)
            id_stats[(nl, m)] = {"errs": [], "f1s": []}
        for trial in range(n_mc):
            X_obs = X_true + rng.normal(0.0, 1.0, size=X_true.shape) * (nl * stds[None, :])
            for m in METHODS:
                Xi_hat, _, _ = fit_chua_memristive(t_id, X_obs, method=m, threshold=0.18, sg_window=sg_w)
                xis_all[(nl, m)][trial] = Xi_hat
                id_stats[(nl, m)]["errs"].append(
                    min(float(np.linalg.norm(Xi_hat - Xi_true) / np.linalg.norm(Xi_true)), 5.0)
                )
                id_stats[(nl, m)]["f1s"].append(compute_f1_support(Xi_hat, Xi_true, tol=1e-2))
        print(f"  ID eta={int(nl*100):2d}% | " + " | ".join(
            f"{m[:6]}={np.mean(id_stats[(nl,m)]['errs'])*100:5.2f}% (F1={np.mean(id_stats[(nl,m)]['f1s']):.2f})"
            for m in METHODS
        ))
    id_elapsed = time.time() - t_id_start
    print(f"  Total 600-model identification time (cached test fns): {id_elapsed:.2f} s")

    # Stack True + 3 * 4 * 50 = 601 models for single GPU batch LLE
    batch_list = [Xi_true[None, :, :]]
    meta = [("true", "True")]
    for nl in noise_levels:
        for m in METHODS:
            batch_list.append(xis_all[(nl, m)])
            meta.append((nl, m))
    Xis_batch = np.concatenate(batch_list, axis=0)  # (601, 20, 3)

    lles_batch, lle_kms, lle_ems = run_lle_batch(
        lib, Xis_batch, dt=0.01, t_trans=25.0, t_eval=100.0,
        s0=(0.5, 0.0, 0.0), clip=100.0, do_warmup=1,
    )
    lle_true_gpu = float(lles_batch[0])
    print(f"  GPU Benettin LLE batch (601 models, dt=0.01, t_trans=25, t_eval=100): "
          f"kernel={lle_kms:.2f} ms, e2e={lle_ems:.2f} ms | True LLE={lle_true_gpu:.5f}")

    # Cross-check True LLE against CPU numpy implementation
    # (Quick check on identical dt=0.01, t_trans=25, t_eval=100)
    from run_benchmarks import benettin_lle, compute_poly3_rhs_and_jac
    rhs_t, jac_t = compute_poly3_rhs_and_jac(Xi_true, exps)
    lle_true_cpu, _, _ = benettin_lle(rhs_t, jac_t, [0.5, 0.0, 0.0], dt=0.01, t_trans=25.0, t_eval=100.0)
    print(f"  CPU cross-check True LLE={lle_true_cpu:.5f} | |GPU - CPU|={abs(lle_true_gpu - lle_true_cpu):.2e}")

    lle_summary = {}
    lle_cache = {}
    offset = 1
    for nl in noise_levels:
        nl_key = f"eta_{int(nl*100):02d}"
        lle_summary[nl_key] = {}
        print(f"  --- LLE Summary eta={int(nl*100):2d}% (n=50) ---")
        for m in METHODS:
            arr = lles_batch[offset : offset + n_mc].copy()
            offset += n_mc
            lle_cache[f"lle_{nl_key}_{m}"] = arr

            bdd_mask = np.isfinite(arr)
            n_bdd = int(np.sum(bdd_mask))
            bdd_vals = arr[bdd_mask]
            n_chaotic = int(np.sum(bdd_vals > 0.05))
            if n_bdd > 0:
                q25, med, q75 = np.percentile(bdd_vals, [25, 50, 75])
                mae_bdd = float(np.mean(np.abs(bdd_vals - lle_true_gpu)))
            else:
                q25 = med = q75 = mae_bdd = None

            lle_summary[nl_key][m] = {
                "n_trials": n_mc,
                "id_err_mean": float(np.mean(id_stats[(nl, m)]["errs"])),
                "id_f1_mean": float(np.mean(id_stats[(nl, m)]["f1s"])),
                "n_bounded": n_bdd,
                "bounded_rate_pct": round(100.0 * n_bdd / n_mc, 2),
                "n_chaotic_gt_005": n_chaotic,
                "chaotic_survival_pct": round(100.0 * n_chaotic / n_mc, 2),
                "lle_median": None if med is None else float(med),
                "lle_q25": None if q25 is None else float(q25),
                "lle_q75": None if q75 is None else float(q75),
                "lle_mae_bounded": mae_bdd,
                "lle_values": [None if not np.isfinite(v) else float(v) for v in arr],
            }
            med_s = "NaN" if med is None else f"{med:.4f}"
            iqr_s = "NaN" if q25 is None else f"[{q25:.4f}, {q75:.4f}]"
            mae_s = "NaN" if mae_bdd is None else f"{mae_bdd:.4f}"
            print(f"    {m:17s} | bdd={100*n_bdd/n_mc:5.1f}% ({n_bdd:2d}/50) | "
                  f"chaotic={100*n_chaotic/n_mc:5.1f}% ({n_chaotic:2d}/50) | "
                  f"med={med_s} IQR={iqr_s} | MAE={mae_s}")

    # =====================================================================
    # Part 2: Double-Scroll Transition Threshold alpha_c Scan (eta = 10%)
    # =====================================================================
    print("\n=== Part 2: Double-Scroll Onset alpha_c Scan at eta=10% (151 x 100 = 15,100 slices) ===")
    ac_methods = ["WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]
    n_alpha = 100
    alphas = np.linspace(8.0, 11.0, n_alpha)
    Xis_ac = np.concatenate(
        [Xi_true[None, :, :]] + [xis_all[(0.10, m)] for m in ac_methods],
        axis=0,
    )  # (151, 20, 3)

    flags_ac, ac_kms, ac_ems = run_alpha_crit_batch(
        lib, Xis_ac, alphas, alpha0=10.0,
        dt=0.01, t_trans=60.0, t_eval=60.0,
        s0=(0.5, 0.0, 0.0), clip=100.0, scroll_thresh=0.5,
    )
    print(f"  GPU alpha_c batch (151x100 = 15,100 integrations): kernel={ac_kms:.2f} ms, e2e={ac_ems:.2f} ms")

    true_flags = flags_ac[0]
    ac_true_first = first_alpha_crit(alphas, true_flags)
    ac_true_sust = sustained_alpha_crit(alphas, true_flags)
    print(f"  True Chua alpha_c: first={ac_true_first:.4f}, sustained={ac_true_sust:.4f} | "
          f"n_ds={int(np.sum(true_flags==1))}/100, n_ss={int(np.sum(true_flags==0))}/100, n_div={int(np.sum(true_flags==-1))}/100")

    alpha_c_summary = {
        "eta": 0.10,
        "alpha_grid": [float(alphas[0]), float(alphas[-1]), n_alpha],
        "scroll_thresh": 0.5,
        "dt": 0.01,
        "t_trans": 60.0,
        "t_eval": 60.0,
        "clip": 100.0,
        "gpu_kernel_ms": round(ac_kms, 3),
        "gpu_e2e_ms": round(ac_ems, 3),
        "alpha_c_true_first": ac_true_first,
        "alpha_c_true_sustained": ac_true_sust,
        "methods": {},
    }
    ac_cache = {"ac_alphas": alphas, "ac_flags_all": flags_ac}

    for mi, m in enumerate(ac_methods):
        sub_f = flags_ac[1 + mi * n_mc : 1 + (mi + 1) * n_mc]
        vals_first = []
        vals_sust = []
        n_any_div = int(np.sum(np.any(sub_f == -1, axis=1)))
        for row in sub_f:
            c1 = first_alpha_crit(alphas, row)
            c2 = sustained_alpha_crit(alphas, row)
            if c1 is not None:
                vals_first.append(c1)
            if c2 is not None:
                vals_sust.append(c2)
        vf = np.array(vals_first, dtype=float)
        vs = np.array(vals_sust, dtype=float)
        ac_cache[f"ac_first_{m}"] = np.array([np.nan if first_alpha_crit(alphas, r) is None else first_alpha_crit(alphas, r) for r in sub_f])
        ac_cache[f"ac_sust_{m}"] = np.array([np.nan if sustained_alpha_crit(alphas, r) is None else sustained_alpha_crit(alphas, r) for r in sub_f])

        if len(vf) > 0:
            errs_f = np.abs(vf - ac_true_first)
            q25, med, q75 = np.percentile(vf, [25, 50, 75])
            med_ae_f = float(np.median(errs_f))
            mean_ae_f = float(np.mean(errs_f))
        else:
            q25 = med = q75 = med_ae_f = mean_ae_f = None

        if len(vs) > 0:
            errs_s = np.abs(vs - ac_true_sust)
            med_ae_s = float(np.median(errs_s))
            mean_ae_s = float(np.mean(errs_s))
            med_s = float(np.median(vs))
        else:
            med_ae_s = mean_ae_s = med_s = None

        alpha_c_summary["methods"][m] = {
            "n_trials": n_mc,
            "n_double_scroll": int(len(vf)),
            "double_scroll_rate_pct": round(100.0 * len(vf) / n_mc, 2),
            "n_trials_any_diverged_slice": n_any_div,
            "alpha_c_median": None if med is None else float(med),
            "alpha_c_q25": None if q25 is None else float(q25),
            "alpha_c_q75": None if q75 is None else float(q75),
            "abs_err_median": med_ae_f,
            "abs_err_mean": mean_ae_f,
            "sustained_alpha_c_median": med_s,
            "sustained_abs_err_median": med_ae_s,
            "sustained_abs_err_mean": mean_ae_s,
            "alpha_c_values": [None if first_alpha_crit(alphas, r) is None else first_alpha_crit(alphas, r) for r in sub_f],
        }
        ms_str = "NaN" if med is None else f"{med:.4f}"
        ae_str = "NaN" if med_ae_f is None else f"{med_ae_f:.4f} (mean {mean_ae_f:.4f})"
        print(f"  {m:17s} | DS={100*len(vf)/n_mc:5.1f}% ({len(vf):2d}/50) | "
              f"any_div={n_any_div:2d}/50 | med={ms_str} | |err| med={ae_str}")

    # =====================================================================
    # Part 3: 220x220 QZS Bistable Basins of Attraction (Omega=0.66, f0=0.030)
    # =====================================================================
    print("\n=== Part 3: 220x220 QZS Bistable Basins at Omega=0.66, f0=0.030 ===")
    with open(os.path.join(RESULTS_DIR, "benchmark4_metrics.json")) as f:
        b4 = json.load(f)["part_b_benchmark4_qzs"]

    gamma_q = float(b4["params"]["gamma"])
    alpha_h_q = float(b4["params"]["alpha_h"])
    zeta_q = float(b4["params"]["zeta"])
    f0_q = 0.030
    Om_q = 0.66

    # CPU exact check of lower and upper steady-state amplitudes
    def qzs_exact_cpu(ti, s):
        x, v = s
        fr = x + 2.0 * alpha_h_q * x * (1.0 - 1.0 / np.sqrt(gamma_q**2 + x**2))
        return [v, f0_q * np.cos(Om_q * ti) - 2.0 * zeta_q * v - fr]

    s_low = solve_ivp(qzs_exact_cpu, (0, 200), [0.0, 0.0], method="DOP853", rtol=1e-9, atol=1e-11, max_step=0.05)
    s_hi = solve_ivp(qzs_exact_cpu, (0, 200), [0.6, 0.0], method="DOP853", rtol=1e-9, atol=1e-11, max_step=0.05)
    amp_low_true = float(np.max(np.abs(s_low.y[0, s_low.t >= 150.0])))
    amp_hi_true = float(np.max(np.abs(s_hi.y[0, s_hi.t >= 150.0])))
    upper_thresh = 0.5 * (amp_low_true + amp_hi_true)
    print(f"  Exact QZS steady-state amplitudes at Omega={Om_q}, f0={f0_q}: "
          f"lower={amp_low_true:.5f}, upper={amp_hi_true:.5f}, threshold={upper_thresh:.5f}")

    nx, ny = 220, 220
    x_range = (-0.9, 0.9)
    v_range = (-0.9, 0.9)

    amp_t, cls_t, kms_t, ems_t = run_qzs_basin(
        lib, is_exact=1, theta10=None, nx=nx, ny=ny,
        x_range=x_range, v_range=v_range,
        zeta=zeta_q, alpha_h=alpha_h_q, gamma=gamma_q,
        f0=f0_q, Om=Om_q, t_trans=120.0, t_eval=40.0, dt=0.01,
        blow_thresh=40.0, upper_thresh=upper_thresh,
    )
    th_dpc = np.array(b4["methods"]["DPC-WSINDy"]["rep_theta"], dtype=np.float64)
    th_mws = np.array(b4["methods"]["mWSINDy-Debiased"]["rep_theta"], dtype=np.float64)

    amp_d, cls_d, kms_d, ems_d = run_qzs_basin(
        lib, is_exact=0, theta10=th_dpc, nx=nx, ny=ny,
        x_range=x_range, v_range=v_range,
        zeta=zeta_q, alpha_h=alpha_h_q, gamma=gamma_q,
        f0=f0_q, Om=Om_q, t_trans=120.0, t_eval=40.0, dt=0.01,
        blow_thresh=40.0, upper_thresh=upper_thresh,
    )
    amp_m, cls_m, kms_m, ems_m = run_qzs_basin(
        lib, is_exact=0, theta10=th_mws, nx=nx, ny=ny,
        x_range=x_range, v_range=v_range,
        zeta=zeta_q, alpha_h=alpha_h_q, gamma=gamma_q,
        f0=f0_q, Om=Om_q, t_trans=120.0, t_eval=40.0, dt=0.01,
        blow_thresh=40.0, upper_thresh=upper_thresh,
    )

    def basin_stats(cls_arr, amp_arr, kms, ems, ref_cls=None):
        upper_pct = 100.0 * float(np.mean(cls_arr == 1))
        lower_pct = 100.0 * float(np.mean(cls_arr == 0))
        div_pct = 100.0 * float(np.mean(cls_arr == -1))
        bdd_amps = amp_arr[cls_arr >= 0]
        up_amps = amp_arr[cls_arr == 1]
        lo_amps = amp_arr[cls_arr == 0]
        out = {
            "upper_area_pct": round(upper_pct, 2),
            "lower_area_pct": round(lower_pct, 2),
            "diverged_pct": round(div_pct, 2),
            "amp_lower_med": float(np.median(lo_amps)) if len(lo_amps) else None,
            "amp_upper_med": float(np.median(up_amps)) if len(up_amps) else None,
            "amp_min_bdd": float(np.min(bdd_amps)) if len(bdd_amps) else None,
            "amp_max_bdd": float(np.max(bdd_amps)) if len(bdd_amps) else None,
            "gpu_kernel_ms": round(kms, 2),
            "gpu_e2e_ms": round(ems, 2),
        }
        if ref_cls is not None:
            out["acc_3class_pct"] = round(100.0 * float(np.mean(cls_arr == ref_cls)), 2)
        return out

    st_t = basin_stats(cls_t, amp_t, kms_t, ems_t)
    st_d = basin_stats(cls_d, amp_d, kms_d, ems_d, ref_cls=cls_t)
    st_m = basin_stats(cls_m, amp_m, kms_m, ems_m, ref_cls=cls_t)

    print(f"  True QZS   | upper={st_t['upper_area_pct']:5.2f}%, lower={st_t['lower_area_pct']:5.2f}%, div={st_t['diverged_pct']:5.2f}% | "
          f"lo={st_t['amp_lower_med']:.4f}, hi={st_t['amp_upper_med']:.4f} | kernel={kms_t:.1f}ms")
    print(f"  DPC-WSINDy | upper={st_d['upper_area_pct']:5.2f}%, lower={st_d['lower_area_pct']:5.2f}%, div={st_d['diverged_pct']:5.2f}% | "
          f"acc={st_d['acc_3class_pct']:5.2f}% | lo={st_d['amp_lower_med']:.4f}, hi={st_d['amp_upper_med']:.4f} | kernel={kms_d:.1f}ms")
    print(f"  mWSINDy-Db | upper={st_m['upper_area_pct']:5.2f}%, lower={st_m['lower_area_pct']:5.2f}%, div={st_m['diverged_pct']:5.2f}% | "
          f"acc={st_m['acc_3class_pct']:5.2f}% | lo={st_m['amp_lower_med'] if st_m['amp_lower_med'] is not None else -1:.4f}, "
          f"hi={st_m['amp_upper_med'] if st_m['amp_upper_med'] is not None else -1:.4f} | kernel={kms_m:.1f}ms")

    # Save JSON + NPZ
    total_sec = time.time() - t0
    metrics = {
        "seed": 2026,
        "rng_note": "Fresh np.random.default_rng(2026) used directly for Benchmark III {5%, 10%, 20%} 50-trial ensemble.",
        "gpu_device": ginfo,
        "runtime_sec": round(total_sec, 2),
        "chua_50trial_lle": {
            "params_true": {"alpha": alpha, "beta": beta, "m1": m1, "m3": m3},
            "dt": 0.01,
            "t_trans": 25.0,
            "t_eval": 100.0,
            "clip": 100.0,
            "s0": [0.5, 0.0, 0.0],
            "lle_true_gpu": lle_true_gpu,
            "lle_true_cpu_crosscheck": float(lle_true_cpu),
            "lle_true_gpu_cpu_diff": float(abs(lle_true_gpu - lle_true_cpu)),
            "gpu_batch_models": 601,
            "gpu_kernel_ms": round(lle_kms, 3),
            "gpu_e2e_ms": round(lle_ems, 3),
            "id_elapsed_sec": round(id_elapsed, 2),
            "results": lle_summary,
        },
        "chua_50trial_alpha_crit_eta10": alpha_c_summary,
        "qzs_basin_220x220": {
            "grid": [nx, ny],
            "trajectories_per_basin": nx * ny,
            "total_trajectories": 3 * nx * ny,
            "x_range": list(x_range),
            "v_range": list(v_range),
            "Omega": Om_q,
            "f0": f0_q,
            "zeta": zeta_q,
            "alpha_h": alpha_h_q,
            "gamma": gamma_q,
            "dt": 0.01,
            "t_trans": 120.0,
            "t_eval": 40.0,
            "blow_thresh": 40.0,
            "cpu_amp_lower": amp_low_true,
            "cpu_amp_upper": amp_hi_true,
            "upper_thresh": upper_thresh,
            "dpc_rep_trial_idx": b4["methods"]["DPC-WSINDy"]["sweep"]["rep_trial_idx"],
            "dpc_rep_theta": th_dpc.tolist(),
            "mwsindy_rep_trial_idx": b4["methods"]["mWSINDy-Debiased"]["sweep"]["rep_trial_idx"],
            "mwsindy_rep_theta": th_mws.tolist(),
            "true": st_t,
            "DPC-WSINDy": st_d,
            "mWSINDy-Debiased": st_m,
        },
    }

    out_json = os.path.join(RESULTS_DIR, "gpu_round2_metrics.json")
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)

    out_npz = os.path.join(RESULTS_DIR, "gpu_round2_cache.npz")
    np.savez_compressed(
        out_npz,
        lle_true=np.array([lle_true_gpu]),
        **lle_cache,
        **ac_cache,
        qzs_amp_true=amp_t,
        qzs_cls_true=cls_t.astype(np.int8),
        qzs_amp_dpc=amp_d,
        qzs_cls_dpc=cls_d.astype(np.int8),
        qzs_amp_mws=amp_m,
        qzs_cls_mws=cls_m.astype(np.int8),
    )

    print(f"\nROUND 2 GPU RUN COMPLETE in {total_sec:.2f} s")
    print(f"Saved: {out_json}")
    print(f"Saved: {out_npz}")


def plot_figS4():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with open(os.path.join(RESULTS_DIR, "gpu_round2_metrics.json")) as f:
        metrics = json.load(f)
    cache = np.load(os.path.join(RESULTS_DIR, "gpu_round2_cache.npz"))

    # Publication-quality artwork typography standards
    MM_TO_IN = 1.0 / 25.4
    W_DOUBLE = 174.0 * MM_TO_IN  # 6.85 in
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.0,
        "axes.titleweight": "regular",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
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
        "legend.framealpha": 0.96,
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
        "BasinLower": "#2B6CB0",
        "BasinUpper": "#DD6B20",
        "Diverged": "#CBD5E1",
    }
    SHORT = {
        "SINDy": "SINDy",
        "WSINDy": "WSINDy",
        "mWSINDy-Debiased": "mWSINDy-\nDebiased",
        "DPC-WSINDy": "DPC-\nWSINDy",
    }

    def style_open(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(top=False, right=False)

    def tag(ax, letter, dx=-0.13, dy=1.06):
        ax.text(dx, dy, letter, transform=ax.transAxes,
                fontsize=9.8, fontweight="bold", va="bottom", ha="left", color="#111111")

    fig = plt.figure(figsize=(W_DOUBLE, 5.15))
    gs_outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.10, 1.0],
        hspace=0.45, left=0.078, right=0.985, top=0.90, bottom=0.132,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[0], width_ratios=[1.44, 0.88], wspace=0.25,
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_outer[1], wspace=0.23,
    )

    rng_jit = np.random.default_rng(7)

    # ------------------------------------------------------------------
    # Panel a: 50-trial Chua Benettin LLE boxplots across eta={5,10,20}%
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0])
    style_open(ax_a)
    lle_info = metrics["chua_50trial_lle"]
    lle_true = lle_info["lle_true_gpu"]
    nl_list = [("eta_05", r"$\eta = 5\%$"), ("eta_10", r"$\eta = 10\%$"), ("eta_20", r"$\eta = 20\%$")]
    offsets = [-0.30, -0.10, 0.10, 0.30]
    box_w = 0.14

    # Soft alternating group background bands
    for gi in range(len(nl_list)):
        if gi % 2 == 1:
            ax_a.axvspan(gi - 0.45, gi + 0.45, color="#F8FAFC", zorder=0)

    ax_a.axhline(lle_true, color=COL["True"], ls="--", lw=1.05, zorder=2)
    ax_a.axhline(0.05, color="#64748B", ls=":", lw=0.85, zorder=2)

    for gi, (nl_key, _) in enumerate(nl_list):
        for mi, m in enumerate(METHODS):
            arr = cache[f"lle_{nl_key}_{m}"]
            vals = arr[np.isfinite(arr)]
            pos = gi + offsets[mi]
            if len(vals) > 0:
                ax_a.boxplot(
                    [vals], positions=[pos], widths=box_w,
                    patch_artist=True, showfliers=False, zorder=3,
                    medianprops=dict(color="#111111", lw=1.0),
                    whiskerprops=dict(color=COL[m], lw=0.75),
                    capprops=dict(color=COL[m], lw=0.75),
                    boxprops=dict(facecolor=COL[m], edgecolor="#222222", lw=0.55, alpha=0.68),
                )
                # Subtle jittered scatter of actual bounded trials
                jit = rng_jit.uniform(-0.042, 0.042, size=len(vals))
                v_plot = np.clip(vals, -0.175, 0.46)
                ax_a.scatter(pos + jit, v_plot, s=4.2, color=COL[m], alpha=0.35, linewidths=0.0, zorder=2.5)
            # Chaotic survival % annotation cleanly above all whiskers
            surv = lle_info["results"][nl_key][m]["chaotic_survival_pct"]
            ax_a.text(pos, 0.478, f"{surv:.0f}%", ha="center", va="bottom",
                      fontsize=4.95, color=COL[m], fontweight="bold")

    ax_a.text(2.42, lle_true, rf"$\lambda_1^*={lle_true:.3f}$",
              fontsize=5.5, color=COL["True"], ha="left", va="center",
              bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
    ax_a.text(2.42, 0.05, "chaos\n(0.05)",
              fontsize=5.1, color="#475569", ha="left", va="center", linespacing=1.05,
              bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
    ax_a.text(-0.44, 0.520, "Chaotic survival rate (LLE > 0.05, n=50/group):",
              fontsize=5.6, color="#334155", ha="left", va="bottom", style="italic")

    ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels([lbl for _, lbl in nl_list])
    ax_a.set_xlim(-0.49, 2.94)
    ax_a.set_ylim(-0.19, 0.575)
    ax_a.set_ylabel(r"Largest Lyapunov exponent $\hat{\lambda}_1$")
    ax_a.set_title("50-trial Chua Benettin LLE (RTX 3050 FP64)")
    ax_a.grid(axis="y", zorder=0)
    tag(ax_a, "a", dx=-0.125, dy=1.06)

    # Shared method legend placed cleanly above row 1
    method_handles = [
        Patch(facecolor=COL[m], edgecolor="#222222", lw=0.55, alpha=0.75, label=m)
        for m in METHODS
    ] + [
        Line2D([0], [0], color=COL["True"], ls="--", lw=1.05, label=r"True ($\lambda_1^*, \alpha_c^*$)"),
    ]
    fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(0.53, 0.988),
               ncol=5, fontsize=6.7, columnspacing=1.35, handlelength=1.45, borderpad=0.32)

    # ------------------------------------------------------------------
    # Panel b: 50-trial double-scroll onset alpha_c at eta = 10%
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[1])
    style_open(ax_b)
    ac_info = metrics["chua_50trial_alpha_crit_eta10"]
    ac_true = ac_info["alpha_c_true_first"]
    ac_methods = ["WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]

    ax_b.axhline(ac_true, color=COL["True"], ls="--", lw=1.05, zorder=2)
    for xi, m in enumerate(ac_methods):
        arr = cache[f"ac_first_{m}"]
        vals = arr[np.isfinite(arr)]
        if len(vals) > 0:
            ax_b.boxplot(
                [vals], positions=[xi], widths=0.46,
                patch_artist=True, showfliers=False, zorder=3,
                medianprops=dict(color="#111111", lw=1.1),
                whiskerprops=dict(color=COL[m], lw=0.8),
                capprops=dict(color=COL[m], lw=0.8),
                boxprops=dict(facecolor=COL[m], edgecolor="#222222", lw=0.6, alpha=0.68),
            )
            jit = rng_jit.uniform(-0.14, 0.14, size=len(vals))
            ax_b.scatter(xi + jit, vals, s=7.0, color=COL[m], alpha=0.40, linewidths=0.0, zorder=2.5)
        st = ac_info["methods"][m]
        ds_pct = st["double_scroll_rate_pct"]
        mae_med = st["abs_err_median"]
        ax_b.text(xi, 11.00, f"DS: {ds_pct:.0f}%\n" + rf"med $|\Delta|$: {mae_med:.2f}",
                  ha="center", va="bottom", fontsize=5.3, color=COL[m], fontweight="bold",
                  linespacing=1.18)

    ax_b.text(2.33, ac_true, rf"$\alpha_c^*={ac_true:.2f}$",
              fontsize=5.3, color=COL["True"], ha="left", va="center",
              bbox=dict(boxstyle="square,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels([SHORT[m] for m in ac_methods])
    ax_b.set_xlim(-0.48, 3.12)
    ax_b.set_ylim(8.15, 11.68)
    ax_b.set_ylabel(r"Double-scroll onset $\hat{\alpha}_c$")
    ax_b.set_title(r"Transition threshold ($\eta=10\%$)")
    ax_b.grid(axis="y", zorder=0)
    tag(ax_b, "b", dx=-0.20, dy=1.06)

    # ------------------------------------------------------------------
    # Panels c, d, e: 220x220 QZS bistable jump basins at Omega = 0.66
    # ------------------------------------------------------------------
    qb = metrics["qzs_basin_220x220"]
    cmap_q = ListedColormap([COL["Diverged"], COL["BasinLower"], COL["BasinUpper"]])
    ext = [qb["x_range"][0], qb["x_range"][1], qb["v_range"][0], qb["v_range"][1]]
    gx = np.linspace(ext[0], ext[1], qb["grid"][0])
    gy = np.linspace(ext[2], ext[3], qb["grid"][1])

    panels = [
        ("c", "qzs_cls_true", "True non-poly. QZS", qb["true"], False),
        ("d", "qzs_cls_dpc",  "DPC-WSINDy (med. trial)", qb["DPC-WSINDy"], True),
        ("e", "qzs_cls_mws",  "mWSINDy-Debiased (med.)", qb["mWSINDy-Debiased"], True),
    ]

    for idx, (letter, key, title, st, show_acc) in enumerate(panels):
        ax = fig.add_subplot(gs_bot[idx])
        cls_img = cache[key]
        # Map {-1, 0, 1} -> {0, 1, 2} for ListedColormap
        img = cls_img + 1
        ax.imshow(img, origin="lower", extent=ext, cmap=cmap_q, vmin=0, vmax=2,
                  aspect="equal", interpolation="nearest")
        # Crisp contour lines delineating upper-branch & divergence boundaries
        if np.any(cls_img == 1) and np.any(cls_img != 1):
            ax.contour(gx, gy, cls_img == 1, levels=[0.5], colors=["#1A1A1A"], linewidths=0.35, alpha=0.6)
        if np.any(cls_img == -1) and np.any(cls_img != -1):
            ax.contour(gx, gy, cls_img == -1, levels=[0.5], colors=["#475569"], linewidths=0.45, alpha=0.8)

        ax.set_xlabel(r"Initial displacement $x(0)$")
        if idx == 0:
            ax.set_ylabel(r"Initial velocity $\dot{x}(0)$")
        else:
            ax.tick_params(labelleft=True)
        ax.set_xticks([-0.9, -0.45, 0.0, 0.45, 0.9])
        ax.set_yticks([-0.9, -0.45, 0.0, 0.45, 0.9])
        ax.set_title(title)

        if not show_acc:
            ann = f"Upper: {st['upper_area_pct']:.1f}%\nDiv.: {st['diverged_pct']:.1f}%"
        else:
            ann = (f"Upper: {st['upper_area_pct']:.1f}%\n"
                   f"Div.: {st['diverged_pct']:.1f}% | Acc.: {st['acc_3class_pct']:.1f}%")
        ax.text(0.03, 0.03, ann, transform=ax.transAxes, va="bottom", ha="left",
                fontsize=5.8, color="#111111", linespacing=1.18,
                bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFFFF", edgecolor="#94A3B8", lw=0.55, alpha=0.93))
        tag(ax, letter, dx=-0.20 if idx == 0 else -0.14, dy=1.06)

    # Shared basin legend strip at bottom
    basin_handles = [
        Patch(facecolor=COL["BasinLower"], edgecolor="#222222", lw=0.5,
              label=rf"Lower branch ($|x|_\infty < {qb['upper_thresh']:.3f}$)"),
        Patch(facecolor=COL["BasinUpper"], edgecolor="#222222", lw=0.5,
              label=rf"Upper hardening branch ($|x|_\infty \geq {qb['upper_thresh']:.3f}$)"),
        Patch(facecolor=COL["Diverged"], edgecolor="#475569", lw=0.5,
              label=rf"Diverged / blow-up ($|x|$ or $|v| > {int(qb['blow_thresh'])}$)"),
    ]
    fig.legend(handles=basin_handles, loc="lower center", bbox_to_anchor=(0.53, 0.012),
               ncol=3, fontsize=6.5, columnspacing=1.35, handlelength=1.4, borderpad=0.30)

    out_pdf = os.path.join(FIG_DIR, "figS4_chua_lle_and_qzs_basin.pdf")
    out_png = os.path.join(FIG_DIR, "figS4_chua_lle_and_qzs_basin.png")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot_figS4()
    else:
        main()
        plot_figS4()
