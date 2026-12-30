"""Round-2 Subagent B: HBM Stability/Multi-Harmonic Verification, Impulsive TET
Settling Time, Experimental Sensor Stress Tests, and Non-Smooth Clearance Oscillator.

Exclusive outputs:
  results/experimental_stress_metrics.json
  results/experimental_stress_cache.npz
  manuscript/figures/figS3_experimental_and_hbm.pdf
  manuscript/figures/figS3_experimental_and_hbm.png

All existing project files are strictly read-only.
"""

from __future__ import annotations

import json
import os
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
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import detrend
from scipy.special import erf

from dpc_wsindy import (
    build_test_functions,
    estimate_sigma_mad,
    hermite_prob_scaled,
    pc_stqp,
    stlsq,
)

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Publication-quality artwork standards
MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 174.0 * MM_TO_IN  # 6.85 in

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.titleweight": "regular",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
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
    "legend.framealpha": 0.94,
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
    "Accent": "#6B46C1",
}


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
def compute_f1_support(est: np.ndarray, true: np.ndarray, tol: float = 1e-2) -> float:
    p = np.abs(est) > tol
    g = np.abs(true) > tol
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 1.0


def norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def rbr_lienard_batch(
    thetas: np.ndarray,
    ics: np.ndarray,
    t_end: float = 80.0,
    dt: float = 0.02,
    blow_thresh: float = 40.0,
) -> np.ndarray:
    """Vectorized autonomous RK4 RBR checker for polynomial Lienard models.

    thetas: (M, 10) -> [k0..k5, c0..c3]
    ics:    (K, 2)  -> [x0, v0]
    Returns bool array of shape (M, K) where True means bounded trajectory.
    """
    M = thetas.shape[0]
    K = ics.shape[0]
    n_steps = int(round(t_end / dt))
    k_coef = thetas[:, None, :6]  # (M, 1, 6)
    c_coef = thetas[:, None, 6:10]  # (M, 1, 4)

    x = np.broadcast_to(ics[None, :, 0], (M, K)).copy()
    v = np.broadcast_to(ics[None, :, 1], (M, K)).copy()
    alive = np.ones((M, K), dtype=bool)

    def acc(xx, vv):
        x2 = xx * xx
        x3 = x2 * xx
        x4 = x3 * xx
        x5 = x4 * xx
        kf = (
            k_coef[:, :, 0]
            + k_coef[:, :, 1] * xx
            + k_coef[:, :, 2] * x2
            + k_coef[:, :, 3] * x3
            + k_coef[:, :, 4] * x4
            + k_coef[:, :, 5] * x5
        )
        cf = (
            c_coef[:, :, 0]
            + c_coef[:, :, 1] * xx
            + c_coef[:, :, 2] * x2
            + c_coef[:, :, 3] * x3
        )
        return -cf * vv - kf

    half_dt = 0.5 * dt
    dt6 = dt / 6.0
    for _ in range(n_steps):
        if not np.any(alive):
            break
        k1x = v
        k1v = acc(x, v)
        x2_ = np.clip(x + half_dt * k1x, -1e6, 1e6)
        v2_ = np.clip(v + half_dt * k1v, -1e6, 1e6)
        k2x = v2_
        k2v = acc(x2_, v2_)
        x3_ = np.clip(x + half_dt * k2x, -1e6, 1e6)
        v3_ = np.clip(v + half_dt * k2v, -1e6, 1e6)
        k3x = v3_
        k3v = acc(x3_, v3_)
        x4_ = np.clip(x + dt * k3x, -1e6, 1e6)
        v4_ = np.clip(v + dt * k3v, -1e6, 1e6)
        k4x = v4_
        k4v = acc(x4_, v4_)
        x = x + dt6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        v = v + dt6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        bad = (~np.isfinite(x)) | (~np.isfinite(v)) | (np.abs(x) > blow_thresh) | (np.abs(v) > blow_thresh)
        if np.any(bad & alive):
            alive[bad] = False
            x[bad] = 0.0
            v[bad] = 0.0
    return alive


# ---------------------------------------------------------------------------
# Experiment B1: NES Multi-Harmonic Distortion, Fold Stability & DOP853 Verif
# ---------------------------------------------------------------------------
def hbm_H_and_R(Om: float, A: float, theta: np.ndarray, eps: float):
    c1, k1, f0, cn, kn1, kn2, kn3, kn5 = theta
    K1 = (k1 - Om**2) + 1j * Om * c1
    k_eq = kn1 + 0.75 * kn3 * (A**2) + 0.625 * kn5 * (A**4)
    Zn = k_eq + 1j * Om * cn
    H = K1 * (1.0 - Zn / (Om**2)) + eps * Zn
    R = (abs(H) ** 2) * (A**2) - f0**2
    return H, R


def hbm_dR_dA2(Om: float, A: float, theta: np.ndarray, eps: float) -> float:
    rho = A * A
    h = max(1e-7, 1e-6 * rho)
    _, rp = hbm_H_and_R(Om, np.sqrt(rho + h), theta, eps)
    _, rm = hbm_H_and_R(Om, np.sqrt(max(rho - h, 1e-12)), theta, eps)
    return float((rp - rm) / (rho + h - max(rho - h, 1e-12)))


def cxa_max_eig_real(Om: float, A_w: float, theta: np.ndarray, eps: float) -> float:
    """Compute max Re(lambda) of the 4D complexification-averaging slow-flow Jacobian."""
    c1, k1, f0, cn, kn1, kn2, kn3, kn5 = theta
    H, _ = hbm_H_and_R(Om, A_w, theta, eps)
    # Fixed point complex amplitudes: w ~ phi_w exp(i Om t), x1 ~ phi_1 exp(i Om t)
    phi_w = f0 / H
    k_eq = kn1 + 0.75 * kn3 * (A_w**2) + 0.625 * kn5 * (A_w**4)
    Zn = k_eq + 1j * Om * cn
    phi_1 = (1.0 - Zn / (Om**2)) * phi_w

    # Mass matrix M for M * d/dt [p1r, p1i, pwr, pwi] = F(p1r, p1i, pwr, pwi)
    # Eq1: 2i*Om*dot(p1) + eps*cn*dot(pw) = f0 - K1*p1 - eps*Zn(|pw|)*pw
    # Eq2: 2i*Om*dot(p1) - (2i*Om + cn)*dot(pw) = Om^2*p1 + (Zn(|pw|) - Om^2)*pw
    M_c = np.array([
        [2j * Om, eps * cn],
        [2j * Om, -(2j * Om + cn)],
    ], dtype=complex)
    # Convert 2x2 complex to 4x4 real
    def c2r_mat(A):
        R = np.zeros((4, 4), dtype=float)
        for r in range(2):
            for c in range(2):
                R[2 * r, 2 * c] = A[r, c].real
                R[2 * r, 2 * c + 1] = -A[r, c].imag
                R[2 * r + 1, 2 * c] = A[r, c].imag
                R[2 * r + 1, 2 * c + 1] = A[r, c].real
        return R

    M_r = c2r_mat(M_c)
    M_inv = np.linalg.inv(M_r)
    K1 = (k1 - Om**2) + 1j * Om * c1

    def F_real(z):
        p1 = z[0] + 1j * z[1]
        pw = z[2] + 1j * z[3]
        aw2 = pw.real**2 + pw.imag**2
        keq = kn1 + 0.75 * kn3 * aw2 + 0.625 * kn5 * (aw2**2)
        Z = keq + 1j * Om * cn
        f1 = f0 - K1 * p1 - eps * Z * pw
        f2 = (Om**2) * p1 + (Z - Om**2) * pw
        return np.array([f1.real, f1.imag, f2.real, f2.imag], dtype=float)

    z0 = np.array([phi_1.real, phi_1.imag, phi_w.real, phi_w.imag], dtype=float)
    # Check equilibrium residual
    res = float(np.linalg.norm(F_real(z0)))
    assert res < 1e-8, f"CX-A equilibrium residual too large: {res} at Om={Om}, A_w={A_w}"

    J = np.zeros((4, 4), dtype=float)
    hd = 1e-6
    for j in range(4):
        e = np.zeros(4)
        e[j] = hd
        J[:, j] = (F_real(z0 + e) - F_real(z0 - e)) / (2.0 * hd)
    evals = np.linalg.eigvals(M_inv @ J)
    return float(np.max(evals.real))


def trace_isola_branches(theta: np.ndarray, eps: float, om_search=(0.82, 1.08), a_search=(0.0, 3.25), allow_open: bool = False):
    """Extract the detached HBM isola contour R(Om, A) = 0,
    refine the saddle-node fold point(s) (min/max Om) and split into
    upper (stable) and lower (unstable) branches verified by BOTH dR/d(A^2)
    and the 4D complexification-averaging (CX-A) Jacobian eigenvalues.

    If c1 == 0 and f0 > eps * k1 / (1 + eps), the detached branch forms an
    unbounded resonance tongue approaching Om* = sqrt(k1 / (1 + eps))^- with no
    finite right fold; allow_open=True handles that case transparently.
    """
    from scipy.ndimage import label as nd_label

    oms_g = np.linspace(om_search[0], om_search[1], 400)
    as_g = np.linspace(a_search[0], a_search[1], 600)
    OO, AA = np.meshgrid(oms_g, as_g)
    c1, k1, f0, cn, kn1, kn2, kn3, kn5 = theta
    K1 = (k1 - OO**2) + 1j * OO * c1
    k_eq = kn1 + 0.75 * kn3 * (AA**2) + 0.625 * kn5 * (AA**4)
    Zn = k_eq + 1j * OO * cn
    H_grid = K1 * (1.0 - Zn / (OO**2)) + eps * Zn
    R_grid = (np.abs(H_grid) ** 2) * (AA**2) - f0**2

    lab, n_comp = nd_label(R_grid < 0.0)
    iso_mask = None
    best_cnt = 0
    for k in range(1, n_comp + 1):
        ys, xs = np.where(lab == k)
        if ys.min() > 5 and len(ys) > 100 and len(ys) > best_cnt:
            best_cnt = len(ys)
            iso_mask = (lab == k)
    if iso_mask is None:
        return None

    ys, xs = np.where(iso_mask)
    touches_top = bool(ys.max() >= len(as_g) - 2)
    if touches_top and not allow_open:
        return None

    om_box = (float(oms_g[max(0, xs.min() - 3)]), float(oms_g[min(len(oms_g) - 1, xs.max() + 3)]))
    a_box = (float(as_g[max(0, ys.min() - 3)]), float(as_g[min(len(as_g) - 1, ys.max() + 1)]))

    om_loc = np.linspace(om_box[0], om_box[1], 400)
    a_loc = np.linspace(a_box[0], a_box[1], 480)
    OOl, AAl = np.meshgrid(om_loc, a_loc)
    K1l = (k1 - OOl**2) + 1j * OOl * c1
    keql = kn1 + 0.75 * kn3 * (AAl**2) + 0.625 * kn5 * (AAl**4)
    Znl = keql + 1j * OOl * cn
    Rl = (np.abs(K1l * (1.0 - Znl / (OOl**2)) + eps * Znl) ** 2) * (AAl**2) - f0**2

    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(om_loc, a_loc, Rl, levels=[0.0])
    plt.close(fig_tmp)
    segs = [s for s in cs.allsegs[0] if len(s) > 40]
    if not segs:
        return None
    loop = max(segs, key=lambda s: np.max(s[:, 1]) - np.min(s[:, 1]))
    om_loop = loop[:, 0]
    a_loop = loop[:, 1]

    i_l_approx = int(np.argmin(om_loop))
    i_r_approx = int(np.argmax(om_loop))
    om_l0, a_l0 = float(om_loop[i_l_approx]), float(a_loop[i_l_approx])
    om_r0, a_r0 = float(om_loop[i_r_approx]), float(a_loop[i_r_approx])

    def refine_sn(om_guess: float, a_guess: float):
        def min_r_near(om_val: float):
            res = minimize_scalar(
                lambda a: hbm_H_and_R(om_val, a, theta, eps)[1],
                bounds=(max(0.5, a_guess - 0.5), a_guess + 0.5),
                method="bounded",
                options={"xatol": 1e-11},
            )
            return float(res.fun), float(res.x)

        delta = 0.004
        a_b = om_guess - delta
        b_b = om_guess + delta
        fa, fb = min_r_near(a_b)[0], min_r_near(b_b)[0]
        if fa * fb >= 0.0:
            return om_guess, a_guess
        om_sn = brentq(lambda om_v: min_r_near(om_v)[0], a_b, b_b, xtol=1e-11)
        _, a_sn = min_r_near(om_sn)
        return float(om_sn), float(a_sn)

    om_left, a_sn_left = refine_sn(om_l0, a_l0)
    if touches_top:
        om_right, a_sn_right = None, None
        om_right_clip = float(om_r0)
    else:
        om_right, a_sn_right = refine_sn(om_r0, a_r0)
        om_right_clip = om_right

    upper_om_raw, upper_a_raw, lower_om_raw, lower_a_raw = [], [], [], []
    if np.hypot(om_loop[0] - om_loop[-1], a_loop[0] - a_loop[-1]) < 1e-9:
        om_loop = om_loop[:-1]
        a_loop = a_loop[:-1]
    step = max(1, len(om_loop) // 180)
    idx_sub = np.arange(0, len(om_loop), step)

    for idx in idx_sub:
        om_v = float(om_loop[idx])
        a_v = float(a_loop[idx])
        if om_v <= om_left + 1e-5 or om_v >= om_right_clip - 1e-5:
            continue
        if touches_top and a_v >= a_search[1] - 0.02:
            continue
        refined = False
        for da in (0.015, 0.005, 0.0015, 0.0005):
            al_b = max(0.01, a_v - da)
            ar_b = a_v + da
            fl = hbm_H_and_R(om_v, al_b, theta, eps)[1]
            fr = hbm_H_and_R(om_v, ar_b, theta, eps)[1]
            if fl * fr < 0.0:
                a_v = brentq(lambda a: hbm_H_and_R(om_v, a, theta, eps)[1], al_b, ar_b, xtol=1e-12)
                refined = True
                break
        if not refined or abs(hbm_H_and_R(om_v, a_v, theta, eps)[1]) > 1e-8:
            continue
        dr = hbm_dR_dA2(om_v, a_v, theta, eps)
        if dr >= 0.0:
            upper_om_raw.append(om_v)
            upper_a_raw.append(a_v)
        else:
            lower_om_raw.append(om_v)
            lower_a_raw.append(a_v)

    ord_u = np.argsort(upper_om_raw)
    ord_l = np.argsort(lower_om_raw)
    if touches_top:
        upper_om = np.array([om_left] + [upper_om_raw[i] for i in ord_u])
        upper_a = np.array([a_sn_left] + [upper_a_raw[i] for i in ord_u])
        lower_om = np.array([om_left] + [lower_om_raw[i] for i in ord_l])
        lower_a = np.array([a_sn_left] + [lower_a_raw[i] for i in ord_l])
        u_int_om, u_int_a = upper_om[1:], upper_a[1:]
        l_int_om, l_int_a = lower_om[1:], lower_a[1:]
    else:
        upper_om = np.array([om_left] + [upper_om_raw[i] for i in ord_u] + [om_right])
        upper_a = np.array([a_sn_left] + [upper_a_raw[i] for i in ord_u] + [a_sn_right])
        lower_om = np.array([om_left] + [lower_om_raw[i] for i in ord_l] + [om_right])
        lower_a = np.array([a_sn_left] + [lower_a_raw[i] for i in ord_l] + [a_sn_right])
        u_int_om, u_int_a = upper_om[1:-1], upper_a[1:-1]
        l_int_om, l_int_a = lower_om[1:-1], lower_a[1:-1]

    upper_dr = np.array([hbm_dR_dA2(o, a, theta, eps) for o, a in zip(u_int_om, u_int_a)])
    lower_dr = np.array([hbm_dR_dA2(o, a, theta, eps) for o, a in zip(l_int_om, l_int_a)])
    upper_eig = np.array([cxa_max_eig_real(o, a, theta, eps) for o, a in zip(u_int_om, u_int_a)])
    lower_eig = np.array([cxa_max_eig_real(o, a, theta, eps) for o, a in zip(l_int_om, l_int_a)])

    i_peak = int(np.argmax(upper_a))
    om_asym = float(np.sqrt(k1 / (1.0 + eps))) if c1 == 0.0 else None
    return {
        "is_open_tongue": bool(touches_top),
        "om_asymptote": om_asym,
        "om_sn_left": float(om_left),
        "a_sn_left": float(a_sn_left),
        "om_sn_right": None if touches_top else float(om_right),
        "a_sn_right": None if touches_top else float(a_sn_right),
        "peak_om": None if touches_top else float(upper_om[i_peak]),
        "peak_aw": None if touches_top else float(upper_a[i_peak]),
        "upper_om": upper_om,
        "upper_a": upper_a,
        "lower_om": lower_om,
        "lower_a": lower_a,
        "upper_dR_dA2_min": float(np.min(upper_dr)),
        "upper_dR_dA2_max": float(np.max(upper_dr)),
        "lower_dR_dA2_min": float(np.min(lower_dr)),
        "lower_dR_dA2_max": float(np.max(lower_dr)),
        "upper_eig_max": float(np.max(upper_eig)),
        "upper_eig_min": float(np.min(upper_eig)),
        "lower_eig_min": float(np.min(lower_eig)),
        "lower_eig_max": float(np.max(lower_eig)),
        "upper_stable_cxa_frac": float(np.mean(upper_eig < 0.0)),
        "lower_unstable_cxa_frac": float(np.mean(lower_eig > 0.0)),
    }


def trace_main_branch(theta: np.ndarray, eps: float, om_grid: np.ndarray):
    """Trace the main (low-amplitude) 1-harmonic HBM branch."""
    oms_out, as_out = [], []
    for om in om_grid:
        a_scan = np.linspace(1e-4, 1.0, 200)
        vals = np.array([hbm_H_and_R(om, a, theta, eps)[1] for a in a_scan])
        # Find first sign change from negative to positive
        sc = np.where((vals[:-1] < 0) & (vals[1:] >= 0))[0]
        if len(sc) > 0:
            k = int(sc[0])
            ar = brentq(lambda a: hbm_H_and_R(om, a, theta, eps)[1], a_scan[k], a_scan[k + 1], xtol=1e-11)
            oms_out.append(float(om))
            as_out.append(float(ar))
    return np.array(oms_out), np.array(as_out)


def dop853_verify_point(theta: np.ndarray, eps: float, om: float, branch: str, t_settle: float = 650.0, n_periods_fft: int = 24, n_per_period: int = 128):
    """Direct DOP853 steady-state periodic-orbit integration and coherent-sampled FFT."""
    c1, k1, f0, cn, kn1, kn2, kn3, kn5 = theta
    T = 2.0 * np.pi / om

    # Use HBM fixed point for accurate initial condition on chosen branch
    a_scan = np.linspace(0.01, 2.9, 400)
    vals = np.array([hbm_H_and_R(om, a, theta, eps)[1] for a in a_scan])
    if branch == "upper":
        # Uppermost root
        sc = np.where((vals[:-1] <= 0) & (vals[1:] > 0))[0]
        if len(sc) == 0:
            return None
        k = int(sc[-1])
        a_hbm = brentq(lambda a: hbm_H_and_R(om, a, theta, eps)[1], a_scan[k], a_scan[k + 1], xtol=1e-11)
    else:
        sc = np.where((vals[:-1] <= 0) & (vals[1:] > 0))[0]
        if len(sc) == 0:
            return None
        k = int(sc[0])
        a_hbm = brentq(lambda a: hbm_H_and_R(om, a, theta, eps)[1], a_scan[k], a_scan[k + 1], xtol=1e-11)

    H, _ = hbm_H_and_R(om, a_hbm, theta, eps)
    phi_w = f0 / H
    keq = kn1 + 0.75 * kn3 * (a_hbm**2) + 0.625 * kn5 * (a_hbm**4)
    Zn = keq + 1j * Om_val(om) * cn
    phi_1 = (1.0 - Zn / (om**2)) * phi_w
    phi_2 = phi_1 - phi_w
    # x(t) = Re(phi * e^{i om t}) => x(0)=Re(phi), v(0)=-om*Im(phi)
    y0 = [phi_1.real, -om * phi_1.imag, phi_2.real, -om * phi_2.imag]

    def ode(ti, s):
        x1, v1, x2, v2 = s
        w = x1 - x2
        fnl = cn * (v1 - v2) + kn1 * w + kn2 * w**2 + kn3 * w**3 + kn5 * w**5
        return [v1, f0 * np.cos(om * ti) - c1 * v1 - k1 * x1 - eps * fnl, v2, fnl]

    # Snap settle time to exact integer number of forcing periods
    n_settle = int(np.ceil(t_settle / T))
    t0_fft = n_settle * T
    n_samples = n_periods_fft * n_per_period
    t_eval = t0_fft + np.arange(n_samples) * (T / n_per_period)
    t_end = float(t_eval[-1] + 0.5 * T / n_per_period)

    sol = solve_ivp(ode, (0.0, t_end), y0, t_eval=t_eval, method="DOP853", rtol=1e-9, atol=1e-11)
    if not sol.success or not np.all(np.isfinite(sol.y)):
        return None
    w_sig = sol.y[0] - sol.y[2]
    # Check period-to-period stationarity between first and last FFT period
    p_first = w_sig[:n_per_period]
    p_last = w_sig[-n_per_period:]
    drift_rel = float(np.max(np.abs(p_last - p_first)) / (np.max(np.abs(p_last)) + 1e-12))

    # Coherent DFT: bin m = k_harm * n_periods_fft corresponds to harmonic k_harm * om
    W = np.fft.rfft(w_sig) * (2.0 / n_samples)
    w1 = float(np.abs(W[1 * n_periods_fft]))
    w2 = float(np.abs(W[2 * n_periods_fft]))
    w3 = float(np.abs(W[3 * n_periods_fft]))
    w5 = float(np.abs(W[5 * n_periods_fft]))
    w_peak = float(np.max(np.abs(w_sig[-4 * n_per_period:])))
    a_main = None
    if len(sc) > 0:
        a_main = brentq(lambda a: hbm_H_and_R(om, a, theta, eps)[1], a_scan[int(sc[0])], a_scan[int(sc[0]) + 1], xtol=1e-11)
    on_target = bool(abs(w1 - a_hbm) / a_hbm < 0.15) if branch == "main" else bool(
        (abs(w1 - a_hbm) / a_hbm < 0.15) and (a_main is None or abs(w1 - a_hbm) < abs(w1 - a_main))
    )
    return {
        "om": float(om),
        "branch": branch,
        "a_hbm": float(a_hbm),
        "a_dop_peak": w_peak,
        "w1": w1,
        "w2_over_w1": float(w2 / (w1 + 1e-15)),
        "w3_over_w1": float(w3 / (w1 + 1e-15)),
        "w5_over_w1": float(w5 / (w1 + 1e-15)),
        "rel_err_w1_vs_hbm": float(abs(w1 - a_hbm) / a_hbm),
        "rel_err_peak_vs_hbm": float(abs(w_peak - a_hbm) / a_hbm),
        "period_drift_rel": drift_rel,
        "on_target_branch": on_target,
    }


def Om_val(om: float) -> float:
    return om


def run_exp_b1(bm: dict):
    print("\n=== Experiment B1: NES Isola Fold Stability, Multi-Harmonic Distortion & DOP853 Verification ===")
    eps = float(bm["benchmark_2_nes_2dof"]["eps"])
    theta_true = np.array(bm["benchmark_2_nes_2dof"]["theta_true"], dtype=float)
    theta_dpc = np.array(bm["benchmark_2_nes_2dof"]["methods"]["DPC-WSINDy"]["rep_theta"], dtype=float)

    theta_ring = theta_dpc.copy()
    theta_ring[0] = 0.003

    print(f"  True theta: {np.round(theta_true, 5)}")
    print(f"  DPC  theta: {np.round(theta_dpc, 5)}")
    print(f"  Ring theta: {np.round(theta_ring, 5)}")

    iso_true = trace_isola_branches(theta_true, eps, a_search=(0.0, 3.2))
    iso_dpc = trace_isola_branches(theta_dpc, eps, a_search=(0.0, 2.95), allow_open=True)
    iso_ring = trace_isola_branches(theta_ring, eps, a_search=(0.0, 3.5))
    for name, iso in [("True", iso_true), ("DPC-WSINDy", iso_dpc), ("DPC-Ring", iso_ring)]:
        sr = f"({iso['om_sn_right']:.5f}, {iso['a_sn_right']:.4f})" if iso["om_sn_right"] is not None else f"OPEN->Om*={iso['om_asymptote']:.5f}"
        pk = f"({iso['peak_om']:.5f}, {iso['peak_aw']:.4f})" if iso["peak_om"] is not None else "unbounded"
        print(
            f"  [{name:10s}] SN_left=({iso['om_sn_left']:.5f}, {iso['a_sn_left']:.4f}) | "
            f"SN_right={sr} | peak={pk}"
        )
        print(
            f"    dR/dA^2 upper=[{iso['upper_dR_dA2_min']:.4e}, {iso['upper_dR_dA2_max']:.4e}], "
            f"lower=[{iso['lower_dR_dA2_min']:.4e}, {iso['lower_dR_dA2_max']:.4e}]"
        )
        print(
            f"    CX-A max Re(eig) upper=[{iso['upper_eig_min']:.4e}, {iso['upper_eig_max']:.4e}] "
            f"(stable {iso['upper_stable_cxa_frac']*100:.1f}%), "
            f"lower=[{iso['lower_eig_min']:.4e}, {iso['lower_eig_max']:.4e}] "
            f"(unstable {iso['lower_unstable_cxa_frac']*100:.1f}%)"
        )

    om_main_grid = np.linspace(0.84, 1.13, 180)
    mt_om, mt_a = trace_main_branch(theta_true, eps, om_main_grid)
    md_om, md_a = trace_main_branch(theta_dpc, eps, om_main_grid)

    # Direct DOP853 verification on True, DPC-WSINDy (c1=0), and DPC-Ring (c1=0.003)
    om_iso_verif = np.linspace(0.89, 0.96, 8)
    om_main_verif = np.array([0.85, 0.89, 0.93, 0.97, 1.01, 1.05, 1.09, 1.12])

    verif = {
        "True": {"upper": [], "main": []},
        "DPC-WSINDy": {"upper": [], "main": []},
        "DPC-Ring": {"upper": [], "main": []},
    }
    for name, th in [("True", theta_true), ("DPC-WSINDy", theta_dpc), ("DPC-Ring", theta_ring)]:
        print(f"  DOP853 verification for {name}:")
        for om in om_iso_verif:
            r = dop853_verify_point(th, eps, float(om), branch="upper", t_settle=700.0)
            if r is not None:
                verif[name]["upper"].append(r)
                print(
                    f"    [upper Om={om:.3f}] HBM={r['a_hbm']:.4f}, |W1|={r['w1']:.4f} "
                    f"(err={r['rel_err_w1_vs_hbm']*100:.2f}%), peak={r['a_dop_peak']:.4f} "
                    f"(err={r['rel_err_peak_vs_hbm']*100:.2f}%), |W3/W1|={r['w3_over_w1']*100:.2f}%, "
                    f"|W5/W1|={r['w5_over_w1']*100:.3f}%, drift={r['period_drift_rel']:.2e}, ok={r['on_target_branch']}"
                )
        for om in om_main_verif:
            r = dop853_verify_point(th, eps, float(om), branch="main", t_settle=700.0)
            if r is not None:
                verif[name]["main"].append(r)

    # Evaluate harmonic distortion at peak amplitude (~2.3-2.4)
    peak_hd = {}
    for name, th, om_pk in [
        ("True", theta_true, iso_true["peak_om"]),
        ("DPC-WSINDy", theta_dpc, 0.965),
        ("DPC-Ring", theta_ring, 0.965),
    ]:
        r_pk = dop853_verify_point(th, eps, float(om_pk), branch="upper", t_settle=800.0)
        peak_hd[name] = r_pk
        if r_pk:
            print(
                f"    [PEAK {name} Om={om_pk:.4f}] HBM={r_pk['a_hbm']:.4f}, |W1|={r_pk['w1']:.4f}, "
                f"peak={r_pk['a_dop_peak']:.4f}, |W3/W1|={r_pk['w3_over_w1']*100:.2f}%, "
                f"|W5/W1|={r_pk['w5_over_w1']*100:.3f}%, on_branch={r_pk['on_target_branch']}"
            )

    def strip_arrays(d):
        return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}

    metrics = {
        "eps": eps,
        "theta_true": theta_true.tolist(),
        "theta_dpc": theta_dpc.tolist(),
        "theta_ring": theta_ring.tolist(),
        "isola_true": strip_arrays(iso_true),
        "isola_dpc": strip_arrays(iso_dpc),
        "isola_ring": strip_arrays(iso_ring),
        "dop853_verif": verif,
        "peak_harmonic_distortion": peak_hd,
    }
    cache = {
        "b1_iso_true_u_om": iso_true["upper_om"], "b1_iso_true_u_a": iso_true["upper_a"],
        "b1_iso_true_l_om": iso_true["lower_om"], "b1_iso_true_l_a": iso_true["lower_a"],
        "b1_iso_dpc_u_om": iso_dpc["upper_om"], "b1_iso_dpc_u_a": iso_dpc["upper_a"],
        "b1_iso_dpc_l_om": iso_dpc["lower_om"], "b1_iso_dpc_l_a": iso_dpc["lower_a"],
        "b1_iso_ring_u_om": iso_ring["upper_om"], "b1_iso_ring_u_a": iso_ring["upper_a"],
        "b1_iso_ring_l_om": iso_ring["lower_om"], "b1_iso_ring_l_a": iso_ring["lower_a"],
        "b1_main_true_om": mt_om, "b1_main_true_a": mt_a,
        "b1_main_dpc_om": md_om, "b1_main_dpc_a": md_a,
    }
    return metrics, cache


# ---------------------------------------------------------------------------
# Experiment B2: Impulsive TET Settling Time t_90 & Ringdown-Bounded c1
# ---------------------------------------------------------------------------
def compute_t90(t: np.ndarray, e_norm: np.ndarray, level: float = 0.10):
    """Exact last-crossing settling time t_90: first t after which e_norm(tau) <= level for all tau in [t, t_end]."""
    above = np.where(e_norm > level)[0]
    if len(above) == 0:
        return 0.0, False
    last_idx = int(above[-1])
    if last_idx >= len(t) - 1:
        return None, False  # Did not settle within horizon
    # Linear interpolation to exact crossing between last_idx and last_idx+1
    y0, y1 = float(e_norm[last_idx]), float(e_norm[last_idx + 1])
    t0, t1 = float(t[last_idx]), float(t[last_idx + 1])
    frac = (y0 - level) / (y0 - y1 + 1e-15)
    return float(t0 + frac * (t1 - t0)), True


def compute_peak_envelope(t: np.ndarray, y: np.ndarray):
    """Upper peak envelope of a nonnegative oscillatory energy signal (includes t=0)."""
    idx = [0]
    for k in range(1, len(y) - 1):
        if y[k] >= y[k - 1] and y[k] >= y[k + 1]:
            idx.append(k)
    idx.append(len(y) - 1)
    idx = np.array(idx, dtype=int)
    return t[idx], y[idx]


def run_exp_b2(bm: dict):
    print("\n=== Experiment B2: NES Impulsive TET Settling Time t_90 & Ringdown-Bounded c1 ===")
    eps = float(bm["benchmark_2_nes_2dof"]["eps"])
    theta_true = np.array(bm["benchmark_2_nes_2dof"]["theta_true"], dtype=float)
    theta_dpc = np.array(bm["benchmark_2_nes_2dof"]["methods"]["DPC-WSINDy"]["rep_theta"], dtype=float)
    # Ringdown-bounded DPC-WSINDy: trial-0 model with c1 constrained to logarithmic-decrement lower bound c1 >= 0.003
    theta_ring = theta_dpc.copy()
    theta_ring[0] = 0.003

    I_opt = 0.585
    t_end = 120.0
    dt_eval = 0.02
    t_eval = np.arange(0.0, t_end + 0.5 * dt_eval, dt_eval)
    E0 = 0.5 * I_opt**2

    models = [
        ("True (c1=0.005)", theta_true),
        ("DPC-WSINDy (c1=0)", theta_dpc),
        ("DPC-WSINDy ringdown (c1>=0.003)", theta_ring),
    ]
    results = {}
    cache = {"b2_t": t_eval}

    for label, th in models:
        c1, k1, _, cn, kn1, kn2, kn3, kn5 = th

        def ode(ti, s):
            x1, v1, x2, v2 = s
            w = x1 - x2
            fnl = cn * (v1 - v2) + kn1 * w + kn2 * w**2 + kn3 * w**3 + kn5 * w**5
            return [v1, -c1 * v1 - k1 * x1 - eps * fnl, v2, fnl]

        sol = solve_ivp(ode, (0.0, t_end), [0.0, I_opt, 0.0, 0.0], t_eval=t_eval, method="DOP853", rtol=1e-10, atol=1e-12)
        x1, v1, x2, v2 = sol.y
        w = x1 - x2
        E_host = 0.5 * (k1 * x1**2 + v1**2)
        E_host_norm = E_host / E0
        E_nes_pot = eps * (0.5 * kn1 * w**2 + (1.0 / 3.0) * kn2 * w**3 + 0.25 * kn3 * w**4 + (1.0 / 6.0) * kn5 * w**6)
        E_nes_kin = 0.5 * eps * v2**2
        E_tot_norm = (E_host + E_nes_pot + E_nes_kin) / E0

        p_nes = eps * max(cn, 0.0) * (v1 - v2) ** 2
        p_host = max(c1, 0.0) * v1**2

        i40 = int(round(40.0 / dt_eval))
        eta_tet_40 = 100.0 * float(np.trapz(p_nes[: i40 + 1], t_eval[: i40 + 1])) / E0
        eta_tet_120 = 100.0 * float(np.trapz(p_nes, t_eval)) / E0
        eta_host_40 = 100.0 * float(np.trapz(p_host[: i40 + 1], t_eval[: i40 + 1])) / E0
        eta_host_120 = 100.0 * float(np.trapz(p_host, t_eval)) / E0
        energy_balance_err_120 = abs(eta_tet_120 + eta_host_120 + 100.0 * float(E_tot_norm[-1]) - 100.0)

        t_env, e_env = compute_peak_envelope(t_eval, E_host_norm)
        t90, settled = compute_t90(t_eval, E_host_norm, level=0.10)
        t90_env, settled_env = compute_t90(t_env, e_env, level=0.10)

        # Also compute first-crossing time (for transparency)
        below = np.where(E_host_norm <= 0.10)[0]
        t90_first = float(t_eval[below[0]]) if len(below) else None

        results[label] = {
            "c1": float(c1),
            "k1": float(k1),
            "cn": float(cn),
            "kn3": float(kn3),
            "eta_tet_40_pct": eta_tet_40,
            "eta_tet_120_pct": eta_tet_120,
            "eta_host_40_pct": eta_host_40,
            "eta_host_120_pct": eta_host_120,
            "E_rem_120_pct": 100.0 * float(E_tot_norm[-1]),
            "E_host_120_pct": 100.0 * float(E_host_norm[-1]),
            "energy_balance_err_pct": energy_balance_err_120,
            "t90_last_cross": t90,
            "t90_settled_within_120": settled,
            "t90_env_last_cross": t90_env,
            "t90_first_cross": t90_first,
        }
        key_tag = "true" if "True" in label else ("ring" if "ringdown" in label else "dpc")
        cache[f"b2_eh_{key_tag}"] = E_host_norm
        cache[f"b2_t_env_{key_tag}"] = t_env
        cache[f"b2_e_env_{key_tag}"] = e_env

        print(
            f"  {label:32s} | eta_TET(40)={eta_tet_40:5.2f}%, eta_TET(120)={eta_tet_120:5.2f}% | "
            f"eta_host(120)={eta_host_120:5.2f}% | E_bal_err={energy_balance_err_120:.2e}% | "
            f"t90={t90 if t90 is not None else '>120'} (settled={settled})"
        )

    metrics = {
        "I_opt": I_opt,
        "E0": E0,
        "t_end": t_end,
        "ringdown_note": "Trial-0 DPC-WSINDy model with c1 clamped to the logarithmic-decrement lower bound c1=0.003 while holding identified k1, cn, kn3 fixed.",
        "models": results,
    }
    return metrics, cache


# ---------------------------------------------------------------------------
# Experiment B3: Experimental Sensor Stress Test (Benchmark I, N_MC=30)
# ---------------------------------------------------------------------------
def fit_lienard_single_input(
    t: np.ndarray,
    x_obs: np.ndarray,
    u_obs: np.ndarray,
    method: str,
    threshold: float = 0.06,
    detrend_linear: bool = False,
):
    """Weak-form identification of Benchmark I with a single observed forcing channel u_obs(t).

    Model: x'' + sum_{q=0}^5 k_q x^q + sum_{p=0}^3 c_p x^p x' = f_u * u_obs(t)
    Returns theta of shape (11,): [k0..k5, c0..c3, f_u], and sigma_hat.
    """
    x_in = detrend(x_obs, type="linear") if detrend_linear else x_obs
    dt = float(t[1] - t[0])
    sigma_hat = estimate_sigma_mad(x_in)

    if method == "WSINDy":
        half_widths = [max(18, int(round(0.9 / dt)))]
        debias = False
        constrained = False
    elif method == "DPC-WSINDy":
        half_widths = [
            max(12, int(round(0.55 / dt))),
            max(22, int(round(1.10 / dt))),
            max(36, int(round(1.85 / dt))),
        ]
        debias = True
        constrained = True
    else:
        raise ValueError(f"Unknown method: {method}")

    Phi, dPhi, ddPhi = build_test_functions(t, half_widths, p=5, n_centers_per_scale=55, deriv_norm=2)
    s_use = sigma_hat if debias else 0.0
    H = [hermite_prob_scaled(n, x_in, s_use) for n in range(6)]

    cols = [Phi @ H[q] for q in range(6)]
    cols += [-(dPhi @ H[p + 1]) / float(p + 1) for p in range(4)]
    cols += [-(Phi @ u_obs)]
    G = np.column_stack(cols)
    b = -(ddPhi @ x_in)

    if not constrained:
        xi = stlsq(G, b, threshold=threshold, ridge=1e-7)
    else:
        bounds = [
            (None, None),  # k0
            (None, None),  # k1
            (None, None),  # k2
            (0.05, None),  # k3
            (None, None),  # k4
            (0.0, None),   # k5
            (None, None),  # c0
            (None, None),  # c1
            (0.02, None),  # c2
            (None, None),  # c3
            (None, None),  # f_u
        ]
        rows_A, rows_r = [], []
        for xv in (-3.5, 3.5):
            r_d = np.zeros(11)
            r_d[6:10] = [-1.0, -xv, -xv**2, -xv**3]
            rows_A.append(r_d)
            rows_r.append(-0.1)
            r_k = np.zeros(11)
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


def quantize_adc(y: np.ndarray, bits: int, v_min: float = -3.0, v_max: float = 3.0) -> np.ndarray:
    levels = 2**bits
    delta = (v_max - v_min) / (levels - 1)
    yc = np.clip(y, v_min, v_max)
    return v_min + delta * np.round((yc - v_min) / delta)


def run_exp_b3():
    print("\n=== Experiment B3: Experimental Sensor Stress Test (Benchmark I, N_MC=30, seed=2026) ===")
    rng = np.random.default_rng(2026)
    theta_true_full = np.array([0.0, -1.00, 0.25, 1.00, 0.0, 0.0, -0.25, 0.0, 0.50, 0.0, 1.00])
    theta_true_auto = theta_true_full[:10]
    f1, f2, w1, w2 = 0.45, 0.35, 0.85, 1.37
    dt = 0.02
    t = np.arange(0.0, 60.0, dt)
    u_true = f1 * np.cos(w1 * t) + f2 * np.sin(w2 * t)
    std_u = float(np.std(u_true))

    def ode(ti, s):
        x, v = s
        k = -x + 0.25 * x**2 + x**3
        c = -0.25 + 0.50 * x**2
        return [v, f1 * np.cos(w1 * ti) + f2 * np.sin(w2 * ti) - c * v - k]

    sol = solve_ivp(ode, (t[0], t[-1]), [0.4, 0.0], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    x_true = sol.y[0]
    std_x = float(np.std(x_true))

    g1d = np.linspace(-2.5, 2.5, 8)
    xx, vv = np.meshgrid(g1d, g1d)
    ics_64 = np.column_stack([xx.ravel(), vv.ravel()])
    n_mc = 30

    # (i) Noisy force transducer at eta_x = 20%
    eta_x_force = 0.20
    eta_u_list = [0.0, 0.05, 0.10, 0.20]
    res_force = {m: {"err_mean": [], "err_std": [], "err_auto_mean": [], "f1_mean": [], "rbr": []} for m in ["WSINDy", "DPC-WSINDy"]}

    print("  (i) Noisy Force Transducer (eta_x = 20%):")
    for eta_u in eta_u_list:
        errs = {m: [] for m in res_force}
        errs_a = {m: [] for m in res_force}
        f1s = {m: [] for m in res_force}
        ths = {m: [] for m in res_force}
        for _ in range(n_mc):
            x_obs = x_true + rng.normal(0.0, eta_x_force * std_x, size=len(t))
            u_obs = u_true + (rng.normal(0.0, eta_u * std_u, size=len(t)) if eta_u > 0 else 0.0)
            for m in ["WSINDy", "DPC-WSINDy"]:
                th_hat, _ = fit_lienard_single_input(t, x_obs, u_obs, method=m, threshold=0.06, detrend_linear=False)
                errs[m].append(min(float(np.linalg.norm(th_hat - theta_true_full) / np.linalg.norm(theta_true_full)), 10.0))
                errs_a[m].append(min(float(np.linalg.norm(th_hat[:10] - theta_true_auto) / np.linalg.norm(theta_true_auto)), 10.0))
                f1s[m].append(compute_f1_support(th_hat, theta_true_full, tol=1e-2))
                ths[m].append(th_hat[:10])
        for m in ["WSINDy", "DPC-WSINDy"]:
            bdd = rbr_lienard_batch(np.array(ths[m]), ics_64, t_end=80.0, dt=0.02, blow_thresh=40.0)
            res_force[m]["err_mean"].append(float(np.mean(errs[m])))
            res_force[m]["err_std"].append(float(np.std(errs[m])))
            res_force[m]["err_auto_mean"].append(float(np.mean(errs_a[m])))
            res_force[m]["f1_mean"].append(float(np.mean(f1s[m])))
            res_force[m]["rbr"].append(float(np.mean(bdd)))
        print(
            f"    eta_u={int(eta_u*100):2d}% | WSINDy={res_force['WSINDy']['err_mean'][-1]*100:5.2f}%±{res_force['WSINDy']['err_std'][-1]*100:4.2f}% "
            f"(F1={res_force['WSINDy']['f1_mean'][-1]:.2f}, RBR={res_force['WSINDy']['rbr'][-1]*100:5.1f}%) | "
            f"DPC={res_force['DPC-WSINDy']['err_mean'][-1]*100:5.2f}%±{res_force['DPC-WSINDy']['err_std'][-1]*100:4.2f}% "
            f"(F1={res_force['DPC-WSINDy']['f1_mean'][-1]:.2f}, RBR={res_force['DPC-WSINDy']['rbr'][-1]*100:5.1f}%)"
        )

    # (ii) ADC bit-depth quantization + linear sensor drift (eta_x = 15%, drift = 0.05 + 0.002*t)
    eta_x_adc = 0.15
    drift = 0.05 + 0.002 * t
    bit_depths = [6, 8, 10, 12]
    adc_variants = [
        ("WSINDy_raw", "WSINDy", False),
        ("WSINDy_detrend", "WSINDy", True),
        ("DPC_raw", "DPC-WSINDy", False),
        ("DPC_detrend", "DPC-WSINDy", True),
    ]
    res_adc = {k: {"err_mean": [], "err_std": [], "f1_mean": [], "rbr": [], "sigma_hat_mean": []} for k, _, _ in adc_variants}

    print("  (ii) ADC Quantization [-3, 3] + Linear Drift (0.05 + 0.002*t), eta_x = 15%:")
    for b in bit_depths:
        errs = {k: [] for k, _, _ in adc_variants}
        f1s = {k: [] for k, _, _ in adc_variants}
        ths = {k: [] for k, _, _ in adc_variants}
        shs = {k: [] for k, _, _ in adc_variants}
        for _ in range(n_mc):
            x_noisy = x_true + rng.normal(0.0, eta_x_adc * std_x, size=len(t)) + drift
            x_q = quantize_adc(x_noisy, bits=b, v_min=-3.0, v_max=3.0)
            for k, m, dt_flag in adc_variants:
                th_hat, sh = fit_lienard_single_input(t, x_q, u_true, method=m, threshold=0.06, detrend_linear=dt_flag)
                errs[k].append(min(float(np.linalg.norm(th_hat - theta_true_full) / np.linalg.norm(theta_true_full)), 10.0))
                f1s[k].append(compute_f1_support(th_hat, theta_true_full, tol=1e-2))
                ths[k].append(th_hat[:10])
                shs[k].append(sh)
        for k, _, _ in adc_variants:
            bdd = rbr_lienard_batch(np.array(ths[k]), ics_64, t_end=80.0, dt=0.02, blow_thresh=40.0)
            res_adc[k]["err_mean"].append(float(np.mean(errs[k])))
            res_adc[k]["err_std"].append(float(np.std(errs[k])))
            res_adc[k]["f1_mean"].append(float(np.mean(f1s[k])))
            res_adc[k]["rbr"].append(float(np.mean(bdd)))
            res_adc[k]["sigma_hat_mean"].append(float(np.mean(shs[k])))
        print(
            f"    {b:2d}-bit | WS_raw={res_adc['WSINDy_raw']['err_mean'][-1]*100:5.2f}% | "
            f"DPC_raw={res_adc['DPC_raw']['err_mean'][-1]*100:5.2f}% (RBR={res_adc['DPC_raw']['rbr'][-1]*100:5.1f}%) | "
            f"DPC_det={res_adc['DPC_detrend']['err_mean'][-1]*100:5.2f}% (RBR={res_adc['DPC_detrend']['rbr'][-1]*100:5.1f}%) | "
            f"sig_hat={res_adc['DPC_detrend']['sigma_hat_mean'][-1]:.4f}"
        )

    metrics = {
        "n_mc": n_mc,
        "seed": 2026,
        "std_x": std_x,
        "std_u": std_u,
        "noisy_force": {
            "eta_x": eta_x_force,
            "eta_u_levels": eta_u_list,
            "methods": res_force,
        },
        "adc_drift": {
            "eta_x": eta_x_adc,
            "full_scale": [-3.0, 3.0],
            "drift_formula": "0.05 + 0.002 * t",
            "bit_depths": bit_depths,
            "methods": res_adc,
        },
    }
    return metrics, {}


# ---------------------------------------------------------------------------
# Experiment B4: Non-Smooth Piecewise-Linear Clearance/Deadzone Oscillator
# ---------------------------------------------------------------------------
def deadzone(x: np.ndarray, d: float = 0.5) -> np.ndarray:
    return np.maximum(np.abs(x) - d, 0.0) * np.sign(x)


def deadzone_gauss_expectation(x: np.ndarray, d: float, sigma: float) -> np.ndarray:
    """Exact E[deadzone(x + eps, d)] for eps ~ N(0, sigma^2)."""
    if sigma <= 1e-12:
        return deadzone(x, d)
    zp = (x - d) / sigma
    zm = (-x - d) / sigma
    return (x - d) * norm_cdf(zp) + sigma * norm_pdf(zp) + (x + d) * norm_cdf(zm) - sigma * norm_pdf(zm)


def deadzone_neumann_corr(y: np.ndarray, d: float, sigma: float) -> np.ndarray:
    """First-order Neumann EIV bias-corrected deadzone basis: h1(y) = 2*g(y) - E[g(y+eps)]."""
    if sigma <= 1e-12:
        return deadzone(y, d)
    return 2.0 * deadzone(y, d) - deadzone_gauss_expectation(y, d, sigma)


def rbr_clearance_poly_batch(k_coefs: np.ndarray, c0s: np.ndarray, ics: np.ndarray, t_end: float = 80.0, dt: float = 0.02, blow_thresh: float = 40.0) -> np.ndarray:
    """Vectorized RK4 RBR for x'' + c0*x' + k1*x + k3*x^3 + k5*x^5 = 0."""
    M = len(c0s)
    K = ics.shape[0]
    n_steps = int(round(t_end / dt))
    k1 = k_coefs[:, None, 0]
    k3 = k_coefs[:, None, 1]
    k5 = k_coefs[:, None, 2]
    c0 = c0s[:, None]
    x = np.broadcast_to(ics[None, :, 0], (M, K)).copy()
    v = np.broadcast_to(ics[None, :, 1], (M, K)).copy()
    alive = np.ones((M, K), dtype=bool)
    half_dt = 0.5 * dt
    dt6 = dt / 6.0

    def acc(xx, vv):
        x2 = xx * xx
        return -c0 * vv - (k1 * xx + k3 * x2 * xx + k5 * x2 * x2 * xx)

    for _ in range(n_steps):
        if not np.any(alive):
            break
        k1x, k1v = v, acc(x, v)
        x2_, v2_ = np.clip(x + half_dt * k1x, -1e6, 1e6), np.clip(v + half_dt * k1v, -1e6, 1e6)
        k2x, k2v = v2_, acc(x2_, v2_)
        x3_, v3_ = np.clip(x + half_dt * k2x, -1e6, 1e6), np.clip(v + half_dt * k2v, -1e6, 1e6)
        k3x, k3v = v3_, acc(x3_, v3_)
        x4_, v4_ = np.clip(x + dt * k3x, -1e6, 1e6), np.clip(v + dt * k3v, -1e6, 1e6)
        k4x, k4v = v4_, acc(x4_, v4_)
        x = x + dt6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        v = v + dt6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        bad = (~np.isfinite(x)) | (~np.isfinite(v)) | (np.abs(x) > blow_thresh) | (np.abs(v) > blow_thresh)
        if np.any(bad & alive):
            alive[bad] = False
            x[bad] = 0.0
            v[bad] = 0.0
    return alive


def rbr_clearance_pwl_batch(k1s: np.ndarray, kgs: np.ndarray, c0s: np.ndarray, d: float, ics: np.ndarray, t_end: float = 80.0, dt: float = 0.02, blow_thresh: float = 40.0) -> np.ndarray:
    """Vectorized RK4 RBR for x'' + c0*x' + k1*x + kg*deadzone(x, d) = 0."""
    M = len(c0s)
    K = ics.shape[0]
    n_steps = int(round(t_end / dt))
    k1 = k1s[:, None]
    kg = kgs[:, None]
    c0 = c0s[:, None]
    x = np.broadcast_to(ics[None, :, 0], (M, K)).copy()
    v = np.broadcast_to(ics[None, :, 1], (M, K)).copy()
    alive = np.ones((M, K), dtype=bool)
    half_dt = 0.5 * dt
    dt6 = dt / 6.0

    def acc(xx, vv):
        return -c0 * vv - (k1 * xx + kg * deadzone(xx, d))

    for _ in range(n_steps):
        if not np.any(alive):
            break
        k1x, k1v = v, acc(x, v)
        x2_, v2_ = np.clip(x + half_dt * k1x, -1e6, 1e6), np.clip(v + half_dt * k1v, -1e6, 1e6)
        k2x, k2v = v2_, acc(x2_, v2_)
        x3_, v3_ = np.clip(x + half_dt * k2x, -1e6, 1e6), np.clip(v + half_dt * k2v, -1e6, 1e6)
        k3x, k3v = v3_, acc(x3_, v3_)
        x4_, v4_ = np.clip(x + dt * k3x, -1e6, 1e6), np.clip(v + dt * k3v, -1e6, 1e6)
        k4x, k4v = v4_, acc(x4_, v4_)
        x = x + dt6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        v = v + dt6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        bad = (~np.isfinite(x)) | (~np.isfinite(v)) | (np.abs(x) > blow_thresh) | (np.abs(v) > blow_thresh)
        if np.any(bad & alive):
            alive[bad] = False
            x[bad] = 0.0
            v[bad] = 0.0
    return alive


def run_exp_b4():
    print("\n=== Experiment B4: Non-Smooth Piecewise-Linear Clearance/Deadzone Oscillator (eta=20%, N_MC=30) ===")
    rng = np.random.default_rng(2026)
    c0_t, k1_t, kg_t, d_gap = 0.12, 1.0, 4.0, 0.5
    dt = 0.02
    t = np.arange(0.0, 80.0, dt)
    u_fn = lambda ti: 0.85 * (np.cos(0.75 * ti) + 0.7 * np.cos(1.35 * ti) + 0.45 * np.sin(1.92 * ti))
    u = u_fn(t)

    def ode(ti, s):
        x, v = s
        fg = kg_t * float(np.maximum(abs(x) - d_gap, 0.0) * np.sign(x))
        return [v, u_fn(ti) - c0_t * v - k1_t * x - fg]

    # Use RK45/DOP853 with modest max_step to cross |x|=d cleanly
    sol = solve_ivp(ode, (t[0], t[-1]), [0.2, 0.0], t_eval=t, method="DOP853", max_step=0.02, rtol=1e-9, atol=1e-11)
    x_true = sol.y[0]
    std_x = float(np.std(x_true))
    max_x = float(np.max(np.abs(x_true)))
    eta = 0.20
    sigma_true = eta * std_x
    print(f"  Signal stats: std(x)={std_x:.4f}, max|x|={max_x:.4f}, sigma(20%)={sigma_true:.4f}")

    # Quantify exact EIV smoothing bias around |x| = d
    x_eval = np.linspace(-max_x, max_x, 401)
    g_true = deadzone(x_eval, d_gap)
    g_smooth = deadzone_gauss_expectation(x_eval, d_gap, sigma_true)
    g_neum = deadzone_gauss_expectation(x_eval, d_gap, sigma_true)  # E[h1] computed numerically below
    # Expected value of first-order Neumann estimator via Gauss-Hermite quadrature
    gh_z, gh_w = np.polynomial.hermite.hermgauss(21)
    gh_eps = np.sqrt(2.0) * sigma_true * gh_z
    gh_wn = gh_w / np.sqrt(np.pi)
    Eh1 = np.sum(gh_wn[:, None] * deadzone_neumann_corr(x_eval[None, :] + gh_eps[:, None], d_gap, sigma_true), axis=0)

    smooth_bias_at_d = float(deadzone_gauss_expectation(np.array([d_gap]), d_gap, sigma_true)[0])
    neum_bias_at_d = float(np.sum(gh_wn * deadzone_neumann_corr(d_gap + gh_eps, d_gap, sigma_true)))
    smooth_l2_rel = float(np.linalg.norm(g_smooth - g_true) / np.linalg.norm(g_true))
    neum_l2_rel = float(np.linalg.norm(Eh1 - g_true) / np.linalg.norm(g_true))
    print(
        f"  Exact EIV gap-basis bias at x=d: raw E[g(d+e)]={smooth_bias_at_d:.4f} (rel L2={smooth_l2_rel*100:.2f}%), "
        f"Neumann E[h1(d+e)]={neum_bias_at_d:.4f} (rel L2={neum_l2_rel*100:.2f}%)"
    )

    f_true_eval = k1_t * x_eval + kg_t * g_true
    fg_true_eval = kg_t * g_true
    f_true_norm = float(np.linalg.norm(f_true_eval))
    fg_true_norm = float(np.linalg.norm(fg_true_eval))

    # Build weak test matrices
    hw_single = [max(18, int(round(0.9 / dt)))]
    hw_multi = [
        max(12, int(round(0.55 / dt))),
        max(22, int(round(1.10 / dt))),
        max(36, int(round(1.85 / dt))),
    ]
    Phi_s, dPhi_s, ddPhi_s = build_test_functions(t, hw_single, p=5, n_centers_per_scale=65, deriv_norm=2)
    Phi_m, dPhi_m, ddPhi_m = build_test_functions(t, hw_multi, p=5, n_centers_per_scale=65, deriv_norm=2)

    g1d = np.linspace(-2.5, 2.5, 8)
    xx, vv = np.meshgrid(g1d, g1d)
    ics_64 = np.column_stack([xx.ravel(), vv.ravel()])

    n_mc = 30
    methods = ["WSINDy_Poly", "DPC_Poly", "DPC_Clearance_Raw", "DPC_Clearance_Neumann"]
    store = {
        m: {
            "f_l2": [], "fg_l2": [], "c0": [], "kg": [], "k1": [], "rbr": [],
            "f_curves": [], "fg_curves": [],
        }
        for m in methods
    }

    poly_params = {"WSINDy_Poly": [], "DPC_Poly": []}
    pwl_params = {"DPC_Clearance_Raw": [], "DPC_Clearance_Neumann": []}
    c0_poly = {"WSINDy_Poly": [], "DPC_Poly": []}
    c0_pwl = {"DPC_Clearance_Raw": [], "DPC_Clearance_Neumann": []}

    for trial in range(n_mc):
        x_obs = x_true + rng.normal(0.0, sigma_true, size=len(t))
        sh = estimate_sigma_mad(x_obs)

        # 1. WSINDy (Poly): [k1, k3, k5, c0] with known forcing u
        G_wp = np.column_stack([Phi_s @ x_obs, Phi_s @ (x_obs**3), Phi_s @ (x_obs**5), -(dPhi_s @ x_obs)])
        b_wp = -(ddPhi_s @ x_obs) + (Phi_s @ u)
        th_wp = stlsq(G_wp, b_wp, threshold=0.05, ridge=1e-7)
        f_wp = th_wp[0] * x_eval + th_wp[1] * x_eval**3 + th_wp[2] * x_eval**5
        fg_wp = f_wp - k1_t * x_eval
        store["WSINDy_Poly"]["f_l2"].append(float(np.linalg.norm(f_wp - f_true_eval) / f_true_norm))
        store["WSINDy_Poly"]["fg_l2"].append(float(np.linalg.norm(fg_wp - fg_true_eval) / fg_true_norm))
        store["WSINDy_Poly"]["k1"].append(float(th_wp[0]))
        store["WSINDy_Poly"]["c0"].append(float(th_wp[3]))
        store["WSINDy_Poly"]["f_curves"].append(f_wp)
        store["WSINDy_Poly"]["fg_curves"].append(fg_wp)
        poly_params["WSINDy_Poly"].append(th_wp[:3])
        c0_poly["WSINDy_Poly"].append(th_wp[3])

        # 2. DPC-WSINDy (Poly): Hermite cubic-quintic with k3>=0, k5>=0, c0>=0.01
        H1 = hermite_prob_scaled(1, x_obs, sh)
        H3 = hermite_prob_scaled(3, x_obs, sh)
        H5 = hermite_prob_scaled(5, x_obs, sh)
        G_dp = np.column_stack([Phi_m @ H1, Phi_m @ H3, Phi_m @ H5, -(dPhi_m @ H1)])
        b_dp = -(ddPhi_m @ x_obs) + (Phi_m @ u)
        th_dp = pc_stqp(
            G_dp, b_dp,
            bounds=[(0.0, None), (0.0, None), (0.0, None), (0.01, None)],
            threshold=0.05, ridge=1e-7, protect_idx=[0, 3],
        )
        f_dp = th_dp[0] * x_eval + th_dp[1] * x_eval**3 + th_dp[2] * x_eval**5
        fg_dp = f_dp - k1_t * x_eval
        store["DPC_Poly"]["f_l2"].append(float(np.linalg.norm(f_dp - f_true_eval) / f_true_norm))
        store["DPC_Poly"]["fg_l2"].append(float(np.linalg.norm(fg_dp - fg_true_eval) / fg_true_norm))
        store["DPC_Poly"]["k1"].append(float(th_dp[0]))
        store["DPC_Poly"]["c0"].append(float(th_dp[3]))
        store["DPC_Poly"]["f_curves"].append(f_dp)
        store["DPC_Poly"]["fg_curves"].append(fg_dp)
        poly_params["DPC_Poly"].append(th_dp[:3])
        c0_poly["DPC_Poly"].append(th_dp[3])

        # 3. DPC-WSINDy (Clearance, Raw basis): [k1, kg, c0] with known gap d=0.5
        g_obs = deadzone(x_obs, d_gap)
        G_cr = np.column_stack([Phi_m @ x_obs, Phi_m @ g_obs, -(dPhi_m @ x_obs)])
        b_cr = -(ddPhi_m @ x_obs) + (Phi_m @ u)
        th_cr = pc_stqp(
            G_cr, b_cr,
            bounds=[(0.0, None), (0.0, None), (0.01, None)],
            threshold=0.0, ridge=1e-7, protect_idx=[0, 1, 2],
        )
        f_cr = th_cr[0] * x_eval + th_cr[1] * g_true
        fg_cr = th_cr[1] * g_true
        store["DPC_Clearance_Raw"]["f_l2"].append(float(np.linalg.norm(f_cr - f_true_eval) / f_true_norm))
        store["DPC_Clearance_Raw"]["fg_l2"].append(float(np.linalg.norm(fg_cr - fg_true_eval) / fg_true_norm))
        store["DPC_Clearance_Raw"]["k1"].append(float(th_cr[0]))
        store["DPC_Clearance_Raw"]["kg"].append(float(th_cr[1]))
        store["DPC_Clearance_Raw"]["c0"].append(float(th_cr[2]))
        store["DPC_Clearance_Raw"]["f_curves"].append(f_cr)
        store["DPC_Clearance_Raw"]["fg_curves"].append(fg_cr)
        pwl_params["DPC_Clearance_Raw"].append([th_cr[0], th_cr[1]])
        c0_pwl["DPC_Clearance_Raw"].append(th_cr[2])

        # 4. DPC-WSINDy (Clearance, Neumann EIV-debiased basis): h1(x_obs) = 2*g(x_obs) - E[g(x_obs+eps)]
        g_neu = deadzone_neumann_corr(x_obs, d_gap, sh)
        G_cn = np.column_stack([Phi_m @ x_obs, Phi_m @ g_neu, -(dPhi_m @ x_obs)])
        th_cn = pc_stqp(
            G_cn, b_cr,
            bounds=[(0.0, None), (0.0, None), (0.01, None)],
            threshold=0.0, ridge=1e-7, protect_idx=[0, 1, 2],
        )
        f_cn = th_cn[0] * x_eval + th_cn[1] * g_true
        fg_cn = th_cn[1] * g_true
        store["DPC_Clearance_Neumann"]["f_l2"].append(float(np.linalg.norm(f_cn - f_true_eval) / f_true_norm))
        store["DPC_Clearance_Neumann"]["fg_l2"].append(float(np.linalg.norm(fg_cn - fg_true_eval) / fg_true_norm))
        store["DPC_Clearance_Neumann"]["k1"].append(float(th_cn[0]))
        store["DPC_Clearance_Neumann"]["kg"].append(float(th_cn[1]))
        store["DPC_Clearance_Neumann"]["c0"].append(float(th_cn[2]))
        store["DPC_Clearance_Neumann"]["f_curves"].append(f_cn)
        store["DPC_Clearance_Neumann"]["fg_curves"].append(fg_cn)
        pwl_params["DPC_Clearance_Neumann"].append([th_cn[0], th_cn[1]])
        c0_pwl["DPC_Clearance_Neumann"].append(th_cn[2])

    # Compute 64-IC RBR for all 4 methods
    summary = {}
    cache = {
        "b4_x_eval": x_eval,
        "b4_f_true": f_true_eval,
        "b4_fg_true": fg_true_eval,
        "b4_g_true": g_true,
        "b4_g_smooth": g_smooth,
        "b4_Eh1": Eh1,
    }
    for m in methods:
        if m in poly_params:
            bdd = rbr_clearance_poly_batch(np.array(poly_params[m]), np.array(c0_poly[m]), ics_64, t_end=80.0, dt=0.02, blow_thresh=40.0)
        else:
            pp = np.array(pwl_params[m])
            bdd = rbr_clearance_pwl_batch(pp[:, 0], pp[:, 1], np.array(c0_pwl[m]), d_gap, ics_64, t_end=80.0, dt=0.02, blow_thresh=40.0)
        rbr = float(np.mean(bdd))
        f_mat = np.array(store[m]["f_curves"])
        fg_mat = np.array(store[m]["fg_curves"])
        cache[f"b4_f_mean_{m}"] = np.mean(f_mat, axis=0)
        cache[f"b4_f_std_{m}"] = np.std(f_mat, axis=0)
        cache[f"b4_fg_mean_{m}"] = np.mean(fg_mat, axis=0)
        cache[f"b4_fg_std_{m}"] = np.std(fg_mat, axis=0)
        summary[m] = {
            "f_total_l2_mean": float(np.mean(store[m]["f_l2"])),
            "f_total_l2_std": float(np.std(store[m]["f_l2"])),
            "f_gap_l2_mean": float(np.mean(store[m]["fg_l2"])),
            "f_gap_l2_std": float(np.std(store[m]["fg_l2"])),
            "k1_mean": float(np.mean(store[m]["k1"])),
            "k1_std": float(np.std(store[m]["k1"])),
            "kg_mean": float(np.mean(store[m]["kg"])) if store[m]["kg"] else None,
            "kg_std": float(np.std(store[m]["kg"])) if store[m]["kg"] else None,
            "c0_mean": float(np.mean(store[m]["c0"])),
            "c0_std": float(np.std(store[m]["c0"])),
            "rbr": rbr,
        }
        kg_str = f"kg={summary[m]['kg_mean']:.3f}±{summary[m]['kg_std']:.3f}" if summary[m]["kg_mean"] is not None else "kg=N/A(poly)"
        print(
            f"  {m:22s} | f_tot L2={summary[m]['f_total_l2_mean']*100:5.2f}%±{summary[m]['f_total_l2_std']*100:4.2f}% | "
            f"f_gap L2={summary[m]['f_gap_l2_mean']*100:5.2f}% | k1={summary[m]['k1_mean']:.3f} | {kg_str} | "
            f"c0={summary[m]['c0_mean']:.3f} | RBR={rbr*100:5.1f}%"
        )

    metrics = {
        "true_params": {"c0": c0_t, "k1": k1_t, "kg": kg_t, "d": d_gap},
        "eta": eta,
        "sigma_true": sigma_true,
        "std_x": std_x,
        "max_abs_x": max_x,
        "n_mc": n_mc,
        "eiv_smoothing_check": {
            "raw_bias_at_x_eq_d": smooth_bias_at_d,
            "neumann_bias_at_x_eq_d": neum_bias_at_d,
            "raw_basis_rel_l2": smooth_l2_rel,
            "neumann_basis_rel_l2": neum_l2_rel,
        },
        "methods": summary,
    }
    return metrics, cache


# ---------------------------------------------------------------------------
# Figure S3 Generation (Double-Column 2x2 Layout)
# ---------------------------------------------------------------------------
def build_fig_s3(all_metrics: dict, cache: dict):
    print("\n=== Generating Figure S3 (manuscript/figures/figS3_experimental_and_hbm.{pdf,png}) ===")
    fig = plt.figure(figsize=(W_DOUBLE, 5.55), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28, left=0.085, right=0.985, top=0.925, bottom=0.085)

    def tag(ax, letter, dx=-0.135, dy=1.06):
        ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold", va="bottom", ha="left", color="#1A1A1A")

    def style_ax(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="-", linewidth=0.45, color="#E2E8F0", zorder=0)

    # ---------------- Panel a: NES Isola Fold Stability & DOP853 Verification ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a)
    tag(ax_a, "a")
    b1m = all_metrics["b1_nes_hbm_verification"]

    # Main branches
    ax_a.plot(cache["b1_main_true_om"], cache["b1_main_true_a"], color=COL["True"], lw=1.15, alpha=0.85, zorder=2)
    ax_a.plot(cache["b1_main_dpc_om"], cache["b1_main_dpc_a"], color=COL["DPC-WSINDy"], lw=1.05, alpha=0.85, zorder=2)

    # Detached isolas: upper (stable, solid) vs lower (unstable, dashed)
    ax_a.plot(cache["b1_iso_true_u_om"], cache["b1_iso_true_u_a"], color=COL["True"], lw=1.4, ls="-", zorder=3, label="True HBM (stable)")
    ax_a.plot(cache["b1_iso_true_l_om"], cache["b1_iso_true_l_a"], color=COL["True"], lw=1.1, ls="--", zorder=3, label="True HBM (unstable)")
    ax_a.plot(cache["b1_iso_dpc_u_om"], cache["b1_iso_dpc_u_a"], color=COL["DPC-WSINDy"], lw=1.3, ls="-", zorder=4, label=r"DPC $c_1=0$ (open)")
    ax_a.plot(cache["b1_iso_dpc_l_om"], cache["b1_iso_dpc_l_a"], color=COL["DPC-WSINDy"], lw=1.0, ls="--", zorder=4)
    ax_a.plot(cache["b1_iso_ring_u_om"], cache["b1_iso_ring_u_a"], color=COL["mWSINDy-Debiased"], lw=1.2, ls="-", zorder=3.5, label=r"DPC $c_1=0.003$ (closed)")
    ax_a.plot(cache["b1_iso_ring_l_om"], cache["b1_iso_ring_l_a"], color=COL["mWSINDy-Debiased"], lw=0.95, ls="--", zorder=3.5)

    # Saddle-node fold markers
    it, idp, irg = b1m["isola_true"], b1m["isola_dpc"], b1m["isola_ring"]
    ax_a.scatter([it["om_sn_left"], it["om_sn_right"]], [it["a_sn_left"], it["a_sn_right"]],
                 s=28, marker="D", facecolor="white", edgecolor=COL["True"], lw=1.0, zorder=6, label="Saddle-node fold (SN)")
    ax_a.scatter([idp["om_sn_left"]], [idp["a_sn_left"]],
                 s=24, marker="D", facecolor="white", edgecolor=COL["DPC-WSINDy"], lw=0.95, zorder=6)
    ax_a.scatter([irg["om_sn_left"], irg["om_sn_right"]], [irg["a_sn_left"], irg["a_sn_right"]],
                 s=22, marker="D", facecolor="white", edgecolor=COL["mWSINDy-Debiased"], lw=0.9, zorder=6)
    if idp.get("om_asymptote") is not None:
        ax_a.axvline(idp["om_asymptote"], color=COL["DPC-WSINDy"], lw=0.65, ls=":", alpha=0.65, zorder=1)

    # Direct DOP853 verification points on BOTH True and DPC-WSINDy
    vt_u = b1m["dop853_verif"]["True"]["upper"]
    vd_u = b1m["dop853_verif"]["DPC-WSINDy"]["upper"]
    vt_m = b1m["dop853_verif"]["True"]["main"]
    vd_m = b1m["dop853_verif"]["DPC-WSINDy"]["main"]
    ax_a.scatter([p["om"] for p in vt_u + vt_m], [p["w1"] for p in vt_u + vt_m],
                 s=20, marker="o", facecolor=COL["Accent"], edgecolor="white", lw=0.35, zorder=7, label=r"DOP853 True ($|W_1|$)")
    ax_a.scatter([p["om"] for p in vd_u + vd_m], [p["w1"] for p in vd_u + vd_m],
                 s=24, marker="x", color=COL["WSINDy"], lw=1.1, zorder=8, label=r"DOP853 DPC ($|W_1|$)")

    # Harmonic distortion callout at peak amplitude (placed cleanly in open upper-left whitespace)
    pk_t = b1m["peak_harmonic_distortion"]["True"]
    pk_d = b1m["peak_harmonic_distortion"]["DPC-WSINDy"]
    if pk_t and pk_d:
        ax_a.text(
            0.03, 0.96,
            f"Near-peak distortion:\n"
            f"$|W_3|/|W_1|$: {pk_t['w3_over_w1']*100:.1f}% (T), {pk_d['w3_over_w1']*100:.1f}% (D)\n"
            f"$|W_5|/|W_1|$: {pk_t['w5_over_w1']*100:.1f}% (T), {pk_d['w5_over_w1']*100:.1f}% (D)\n"
            r"($\Omega\geq 0.95$: sym.-break $|W_2|$)",
            transform=ax_a.transAxes, fontsize=5.45, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.5),
            zorder=9,
        )

    ax_a.set_xlim(0.84, 1.125)
    ax_a.set_ylim(0.0, 2.95)
    ax_a.set_xlabel(r"Forcing frequency $\Omega$")
    ax_a.set_ylabel(r"Relative amplitude $A_w$")
    ax_a.set_title(r"NES detached isola stability & DOP853 check", pad=5)
    ax_a.legend(loc="upper right", ncol=1, fontsize=5.45, handlelength=1.45, labelspacing=0.20, borderpad=0.26)

    # ---------------- Panel b: Impulsive TET Host-Energy Envelope & t_90 ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b)
    tag(ax_b, "b")
    b2m = all_metrics["b2_nes_tet_settling"]
    t_imp = cache["b2_t"]

    # Plot subtle full oscillation + crisp peak envelope
    specs_b = [
        ("true", "True (c1=0.005)", COL["True"], "-", r"True ($c_1=0.005$)"),
        ("dpc", "DPC-WSINDy (c1=0)", COL["DPC-WSINDy"], "--", r"DPC ($c_1=0$)"),
        ("ring", "DPC-WSINDy ringdown (c1>=0.003)", COL["mWSINDy-Debiased"], "-.", r"DPC ringdown ($c_1\geq 0.003$)"),
    ]
    for ktag, mkey, col, ls, lab in specs_b:
        ax_b.plot(t_imp, cache[f"b2_eh_{ktag}"], color=col, lw=0.45, alpha=0.20, zorder=2)
        md = b2m["models"][mkey]
        t90_val = md["t90_last_cross"]
        t90_str = f"{t90_val:.1f}" if t90_val is not None else ">120"
        ax_b.plot(cache[f"b2_t_env_{ktag}"], cache[f"b2_e_env_{ktag}"], color=col, lw=1.35, ls=ls, zorder=4,
                  label=f"{lab}: $t_{{90}}={t90_str}$")
        if t90_val is not None:
            ax_b.axvline(t90_val, color=col, lw=0.75, ls=":", alpha=0.75, zorder=3)
            ax_b.scatter([t90_val], [0.10], s=22, color=col, edgecolor="white", lw=0.4, zorder=6)

    ax_b.axhline(0.10, color=COL["SINDy"], lw=0.85, ls="--", alpha=0.85, zorder=3)
    ax_b.text(118.0, 0.125, r"10% threshold ($t_{90}$)", fontsize=6.1, color=COL["SINDy"], ha="right", va="bottom")

    ax_b.set_xlim(0.0, 120.0)
    ax_b.set_ylim(-0.02, 1.05)
    ax_b.set_xlabel(r"Time $t$")
    ax_b.set_ylabel(r"Host energy $E_{\mathrm{host}}(t)/E_0$")
    ax_b.set_title(r"Impulsive TET decay at $I_{\mathrm{opt}}=0.585$", pad=5)
    ax_b.legend(loc="upper right", fontsize=5.95, handlelength=1.6, labelspacing=0.28, borderpad=0.30)

    # ---------------- Panel c: Experimental Sensor Stress (Dual sub-panels!) ----------------
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.34)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    style_ax(ax_c1)
    style_ax(ax_c2)
    tag(ax_c1, "c", dx=-0.27, dy=1.06)

    b3f = all_metrics["b3_sensor_stress"]["noisy_force"]
    eta_u_pct = [int(round(e * 100)) for e in b3f["eta_u_levels"]]
    for m, col, mk, ls, lab in [
        ("WSINDy", COL["WSINDy"], "^", "--", "WSINDy"),
        ("DPC-WSINDy", COL["DPC-WSINDy"], "o", "-", "DPC-WSINDy"),
    ]:
        mu = np.array(b3f["methods"][m]["err_mean"]) * 100.0
        sd = np.array(b3f["methods"][m]["err_std"]) * 100.0
        ax_c1.errorbar(eta_u_pct, mu, yerr=sd, color=col, marker=mk, ms=3.8, lw=1.25, ls=ls, capsize=2.0, elinewidth=0.75, label=lab, zorder=4)
    ax_c1.set_xticks(eta_u_pct)
    ax_c1.set_xlabel(r"Input noise $\eta_u$ (%)")
    ax_c1.set_ylabel(r"Rel. param. error (%)")
    ax_c1.set_title(r"Force noise ($\eta_x=20\%$)", fontsize=7.2, pad=4)
    ax_c1.set_ylim(0.0, 68.0)
    ax_c1.legend(loc="upper right", fontsize=5.6, handlelength=1.35, labelspacing=0.20, borderpad=0.22)

    b3a = all_metrics["b3_sensor_stress"]["adc_drift"]
    bits = np.array(b3a["bit_depths"])
    x_pos = np.arange(len(bits))
    bw = 0.26
    for i, (k, col, lab) in enumerate([
        ("WSINDy_raw", COL["WSINDy"], "WS raw"),
        ("DPC_raw", COL["DPC-WSINDy"], "DPC raw"),
        ("DPC_detrend", COL["SINDy"], "DPC det."),
    ]):
        mu = np.array(b3a["methods"][k]["err_mean"]) * 100.0
        sd = np.array(b3a["methods"][k]["err_std"]) * 100.0
        ax_c2.bar(x_pos + (i - 1) * bw, mu, width=bw * 0.92, color=col, edgecolor="white", lw=0.4, yerr=sd,
                  error_kw=dict(ecolor="#333333", lw=0.6, capsize=1.5), label=lab, zorder=3)
    ax_c2.set_xticks(x_pos)
    ax_c2.set_xticklabels([f"{b}" for b in bits])
    ax_c2.set_xlabel("ADC bit depth (bits)")
    ax_c2.set_title(r"ADC + drift ($\eta_x=15\%$)", fontsize=7.2, pad=4)
    ax_c2.set_ylim(0.0, 58.0)
    ax_c2.legend(loc="upper center", ncol=2, fontsize=5.25, handlelength=0.95, columnspacing=0.65, labelspacing=0.18, borderpad=0.20)

    # ---------------- Panel d: Non-Smooth Clearance/Deadzone Restoring Force ----------------
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d)
    tag(ax_d, "d")
    xe = cache["b4_x_eval"]
    b4m = all_metrics["b4_clearance_oscillator"]

    ax_d.plot(xe, cache["b4_fg_true"], color=COL["True"], lw=1.6, ls="-", zorder=5, label=r"True $f_{\mathrm{gap}}(x)$")

    for k, col, ls, lab in [
        ("WSINDy_Poly", COL["WSINDy"], "--", "WSINDy (poly)"),
        ("DPC_Poly", COL["mWSINDy-Debiased"], "-.", "DPC-WSINDy (poly)"),
        ("DPC_Clearance_Raw", COL["SINDy"], ":", "DPC (gap, raw)"),
        ("DPC_Clearance_Neumann", COL["DPC-WSINDy"], "-", "DPC (gap, Neumann)"),
    ]:
        mu = cache[f"b4_fg_mean_{k}"]
        sd = cache[f"b4_fg_std_{k}"]
        err = b4m["methods"][k]["f_total_l2_mean"] * 100.0
        ax_d.plot(xe, mu, color=col, lw=1.25, ls=ls, zorder=4, label=f"{lab} ($f_{{\\mathrm{{tot}}}}:{err:.1f}\\%$)")
        if k in ("DPC_Poly", "DPC_Clearance_Neumann"):
            ax_d.fill_between(xe, mu - sd, mu + sd, color=col, alpha=0.12, lw=0, zorder=2)

    ax_d.axvline(-0.5, color="#94A3B8", lw=0.65, ls=":", zorder=1)
    ax_d.axvline(0.5, color="#94A3B8", lw=0.65, ls=":", zorder=1)
    ax_d.text(0.52, -3.6, r"$d=0.5$", fontsize=6.0, color="#64748B", ha="left", va="bottom")

    ax_d.set_xlim(float(xe.min()), float(xe.max()))
    ax_d.set_xlabel(r"Displacement $x$")
    ax_d.set_ylabel(r"Deadzone force $f_{\mathrm{gap}}(x)$")
    ax_d.set_title(r"Piecewise-linear clearance ($\eta_x=20\%$, $N_{\mathrm{MC}}=30$)", pad=5)
    ax_d.legend(loc="upper left", fontsize=5.75, handlelength=1.6, labelspacing=0.24, borderpad=0.28)

    pdf_path = os.path.join(FIG_DIR, "figS3_experimental_and_hbm.pdf")
    png_path = os.path.join(FIG_DIR, "figS3_experimental_and_hbm.png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=600)
    plt.close(fig)
    print(f"  Saved {pdf_path}")
    print(f"  Saved {png_path}")


def main():
    t0 = time.time()
    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json"), "r") as f:
        bm = json.load(f)

    m_b1, c_b1 = run_exp_b1(bm)
    m_b2, c_b2 = run_exp_b2(bm)
    m_b3, c_b3 = run_exp_b3()
    m_b4, c_b4 = run_exp_b4()

    all_metrics = {
        "seed": 2026,
        "runtime_sec": None,
        "b1_nes_hbm_verification": m_b1,
        "b2_nes_tet_settling": m_b2,
        "b3_sensor_stress": m_b3,
        "b4_clearance_oscillator": m_b4,
    }
    cache = {**c_b1, **c_b2, **c_b3, **c_b4}

    build_fig_s3(all_metrics, cache)
    all_metrics["runtime_sec"] = round(time.time() - t0, 2)

    out_json = os.path.join(RESULTS_DIR, "experimental_stress_metrics.json")
    out_npz = os.path.join(RESULTS_DIR, "experimental_stress_cache.npz")
    with open(out_json, "w") as f:
        json.dump(all_metrics, f, indent=2)
    np.savez_compressed(out_npz, **cache)

    print(f"\nALL SUBAGENT B EXPERIMENTS COMPLETE in {all_metrics['runtime_sec']:.2f}s")
    print(f"Saved: {out_json}")
    print(f"Saved: {out_npz}")


if __name__ == "__main__":
    main()
