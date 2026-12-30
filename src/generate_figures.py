"""Generate 6 publication-quality figures compliant with publication
 Artwork and Illustrations Guidelines:

  - Exact double-column journal width: 174 mm (6.85 in) at 1:1 print scale
  - Embedded-font vector PDF (Type 42) + 600 DPI combination-art PNG
  - Sans-serif typography (DejaVu Sans / Arial / Helvetica), 7.2-10 pt at print size
  - Bold lowercase panel tags (a, b, c, d) positioned cleanly at top-left outside axes
  - Colorblind-safe + grayscale-distinguishable dual encoding (color + linestyle + marker)
  - Shared top legends for multi-panel comparisons; zero overlap or clipping
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import stft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Double-column figure width = 174 mm
MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 174.0 * MM_TO_IN  # 6.85 in

# Publication-quality artwork typography & line standards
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
    "legend.fontsize": 7.0,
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

# Publication-grade colorblind-safe palette + dual linestyle/marker coding
COL = {
    "True": "#1A1A1A",              # deep charcoal
    "DPC-WSINDy": "#005AB5",        # deep royal blue
    "mWSINDy-Debiased": "#009E73",  # emerald teal
    "WSINDy": "#D9822B",            # warm amber
    "SINDy": "#C53030",             # vermillion red
    "BasinMain": "#2B6CB0",         # slate blue
    "BasinIso": "#DD6B20",          # warm coral orange
    "Accent": "#6B46C1",            # muted violet (verification markers)
}
LS = {
    "True": "-",
    "DPC-WSINDy": "-",
    "mWSINDy-Debiased": "-.",
    "WSINDy": "--",
    "SINDy": ":",
}
MKR = {
    "SINDy": "s",
    "WSINDy": "^",
    "mWSINDy-Debiased": "D",
    "DPC-WSINDy": "o",
}
LBL = {
    "SINDy": "SINDy (SG+STLSQ)",
    "WSINDy": "Standard WSINDy",
    "mWSINDy-Debiased": "mWSINDy-Debiased (ablation)",
    "DPC-WSINDy": "DPC-WSINDy (proposed)",
}


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False)


def panel_tag(ax, letter: str, dx: float = -0.14, dy: float = 1.07):
    """Place Bold lowercase panel tag cleanly outside top-left."""
    ax.text(dx, dy, letter, transform=ax.transAxes,
            fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111")


def save_fig(fig, name: str):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), format="pdf", bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf & .png (600 DPI)")


# ---------------------------------------------------------------------------
# Figure 1: Multi-scale test functions, Hermite debiasing & blind MAD estimator
# ---------------------------------------------------------------------------
def fig1_framework_and_bias(metrics, cache):
    diag = metrics["diagnostics"]
    fig = plt.figure(figsize=(W_DOUBLE, 2.55))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.05, 0.93], wspace=0.35,
                           left=0.07, right=0.99, top=0.84, bottom=0.19)

    # (a) Multi-scale compactly supported test functions
    ax = fig.add_subplot(gs[0])
    style_open_axes(ax)
    tau = np.linspace(-1.0, 1.0, 400)
    p = 5
    for L, col, ls, lab in [
        (0.55, COL["DPC-WSINDy"], "-", r"$\phi$, $L_1=0.55$"),
        (1.00, COL["mWSINDy-Debiased"], "--", r"$\phi$, $L_2=1.00$"),
    ]:
        t_loc = tau * L
        u = np.maximum(0.0, 1.0 - tau**2)
        phi = u**p
        dphi = (-2.0 * p * tau * (u ** (p - 1))) / L
        ddphi = (-2.0 * p * (u ** (p - 1)) + 4.0 * p * (p - 1) * tau**2 * (u ** (p - 2))) / (L**2)
        ax.plot(t_loc, phi / np.max(np.abs(phi)), color=col, ls=ls, lw=1.45, label=lab)
        if L == 0.55:
            ax.plot(t_loc, dphi / np.max(np.abs(dphi)), color=COL["WSINDy"], lw=1.15, ls="-.", label=r"$\dot{\phi}$ (norm.)")
            ax.plot(t_loc, ddphi / np.max(np.abs(ddphi)), color=COL["SINDy"], lw=1.10, ls=":", label=r"$\ddot{\phi}$ (norm.)")
    ax.axhline(0, color="#888888", lw=0.5)
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.12, 1.56)
    ax.set_xlabel(r"Local time $t - t_k$")
    ax.set_ylabel("Normalized amplitude")
    ax.set_title(r"$C^4$ test functions ($r=5$)")
    ax.grid(True)
    ax.legend(loc="upper center", ncol=2, fontsize=6.1, handlelength=1.8, columnspacing=0.9, borderpad=0.35)
    panel_tag(ax, "a", dx=-0.20, dy=1.04)

    # (b) Raw vs Hermite cubic weak-form inner-product bias
    ax = fig.add_subplot(gs[1])
    style_open_axes(ax)
    nl = np.array(diag["noise_levels"]) * 100.0
    raw_e = np.array(diag["raw_cubic_err"]) * 100.0
    deb_e = np.array(diag["hermite_cubic_err"]) * 100.0
    th_b = np.array(diag["theory_cubic_bias"]) * 100.0
    ax.fill_between(nl, deb_e, raw_e, color=COL["DPC-WSINDy"], alpha=0.10, label="EIV bias removed")
    ax.plot(nl, raw_e, color=COL["WSINDy"], ls="--", marker="^", lw=1.35, ms=4.2, label=r"Raw $\langle\phi,\tilde{x}^3\rangle$")
    ax.plot(nl, th_b, color=COL["SINDy"], ls=":", lw=1.35, label=r"Theory $3\sigma^2\langle\phi,x\rangle$")
    ax.plot(nl, deb_e, color=COL["DPC-WSINDy"], ls="-", marker="o", lw=1.45, ms=4.2, label=r"Hermite $\mathcal{H}_3(\tilde{x};\hat{\sigma})$")
    ax.set_xlim(-1, 41.5)
    ax.set_ylim(-0.8, 26.5)
    ax.set_xlabel(r"Noise level $\eta$ (%)")
    ax.set_ylabel("Weak-form error (%)")
    ax.set_title("Cubic EIV bias removal")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.1, handlelength=1.8, borderpad=0.35)
    panel_tag(ax, "b", dx=-0.20, dy=1.04)

    # (c) Blind second-difference MAD noise estimator
    ax = fig.add_subplot(gs[2])
    style_open_axes(ax)
    st = np.array(diag["sigma_true"])
    sh = np.array(diag["sigma_hat_mean"])
    lim = max(st.max(), sh.max()) * 1.12
    rel_err = float(np.mean(np.abs(sh[1:] - st[1:]) / st[1:])) * 100.0
    ax.plot([0, lim], [0, lim], color=COL["True"], ls="--", lw=1.05, label=r"Ideal $\hat{\sigma}=\sigma$")
    ax.plot(st, sh, "o", color=COL["mWSINDy-Debiased"], ms=4.8, markeredgecolor="#1A1A1A", markeredgewidth=0.45, label="Blind MAD")
    ax.text(0.55, 0.14, f"Mean rel. err.\n{rel_err:.2f}%", transform=ax.transAxes,
            fontsize=6.6, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))
    ax.set_xlim(-0.015, lim)
    ax.set_ylim(-0.015, lim)
    ax.set_xlabel(r"True noise std. $\sigma$")
    ax.set_ylabel(r"Estimated $\hat{\sigma}_{\mathrm{MAD}}$")
    ax.set_title("Blind noise estimation")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.3, borderpad=0.35)
    panel_tag(ax, "c", dx=-0.24, dy=1.04)

    save_fig(fig, "fig1_framework_and_bias")


# ---------------------------------------------------------------------------
# Figure 2: Benchmark I — Asymmetric bistable Duffing-Van der Pol (displacement-only)
# ---------------------------------------------------------------------------
def fig2_duffing_vdp_benchmark(metrics, cache):
    b1 = metrics["benchmark_1_duffing_vdp"]
    nl = np.array(b1["noise_levels"]) * 100.0

    fig = plt.figure(figsize=(W_DOUBLE, 4.95))
    gs = gridspec.GridSpec(2, 2, hspace=0.39, wspace=0.28,
                           left=0.08, right=0.985, top=0.87, bottom=0.095)

    # Shared top legend across all 4 methods
    leg_handles = [
        Line2D([0], [0], color=COL[m], ls=LS[m], marker=MKR[m], lw=1.45, ms=4.5, label=LBL[m])
        for m in ["DPC-WSINDy", "mWSINDy-Debiased", "WSINDy", "SINDy"]
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.99),
               ncol=4, fontsize=6.9, handlelength=2.2, columnspacing=1.2, borderpad=0.38)

    # (a) Parameter error vs noise level
    ax = fig.add_subplot(gs[0, 0])
    style_open_axes(ax)
    for m in ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]:
        mu = np.array(b1["methods"][m]["err_mean"]) * 100.0
        sd = np.array(b1["methods"][m]["err_std"]) * 100.0
        ax.plot(nl, np.maximum(mu, 0.01), color=COL[m], ls=LS[m], marker=MKR[m], lw=1.4, ms=4.0)
        ax.fill_between(nl, np.maximum(mu - sd, 0.008), mu + sd, color=COL[m], alpha=0.10, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(-1, 41)
    ax.set_ylim(0.007, 300)
    ax.set_xlabel(r"Displacement noise level $\eta$ (%)")
    ax.set_ylabel(r"Relative error $E_\xi$ (%)")
    ax.set_title(rf"Accuracy vs. noise ($N_{{\mathrm{{MC}}}}={b1['n_mc']}$)")
    ax.grid(True, which="major")
    panel_tag(ax, "a", dx=-0.16, dy=1.04)

    # (b) Noisy displacement snippet at 30% noise
    ax = fig.add_subplot(gs[0, 1])
    style_open_axes(ax)
    t = cache["b1_t"]
    mask = (t >= 10.0) & (t <= 32.0)
    ax.plot(t[mask], cache["b1_x_obs_30"][mask], ".", color="#94A3B8", ms=1.8, alpha=0.72, rasterized=True, label=r"Noisy $\tilde{x}(t)$ ($\eta=30\%$)")
    ax.plot(t[mask], cache["b1_x_true"][mask], color=COL["True"], lw=1.25, label=r"True $x(t)$ (no $\dot{x}$ input)")
    ax.set_xlim(10, 32)
    ax.set_ylim(-2.65, 2.55)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Displacement $x(t)$")
    ax.set_title(r"Single-channel observation ($\eta=30\%$)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.4, borderpad=0.3)
    panel_tag(ax, "b", dx=-0.15, dy=1.04)

    # (c) Forced phase portrait (t in [20, 60]) from 30% noise models
    ax = fig.add_subplot(gs[1, 0])
    style_open_axes(ax)

    def _make_forced(th):
        def f(ti, s):
            x, v = s
            k = sum(th[q] * (x**q) for q in range(6))
            c = sum(th[6 + p] * (x**p) for p in range(4))
            u = th[10] * np.cos(0.85 * ti) + th[11] * np.sin(1.37 * ti)
            return [v, u - c * v - k]
        return f

    te = np.linspace(0.0, 60.0, 2400)
    s_tr = solve_ivp(_make_forced(np.array(b1["theta_true"])), (0, 60.0), [0.4, 0.0], t_eval=te, method="DOP853", rtol=1e-9, atol=1e-11)
    ip = s_tr.t >= 20.0
    ax.plot(s_tr.y[0, ip], s_tr.y[1, ip], color=COL["True"], lw=1.55, label="True orbit")
    for m, lw in [("DPC-WSINDy", 1.25), ("WSINDy", 1.1), ("SINDy", 1.05)]:
        sm = solve_ivp(_make_forced(np.array(b1["rep_30_thetas"][m])), (0, 60.0), [0.4, 0.0], t_eval=te, method="RK45", max_step=0.05, rtol=1e-7, atol=1e-9)
        if sm.success and np.all(np.isfinite(sm.y)) and np.max(np.abs(sm.y)) < 10.0:
            im = sm.t >= 20.0
            ax.plot(sm.y[0, im], sm.y[1, im], color=COL[m], ls=LS[m] if m != "DPC-WSINDy" else "--", lw=lw, alpha=0.92)
    ax.set_xlabel(r"Displacement $x$")
    ax.set_ylabel(r"Velocity $\dot{x}$")
    ax.set_title(r"Forced phase portrait ($\eta=30\%$, $t\in[20,60]$)")
    ax.grid(True)
    p_leg = [
        Line2D([0], [0], color=COL["True"], lw=1.55, ls="-", label="True"),
        Line2D([0], [0], color=COL["DPC-WSINDy"], lw=1.25, ls="--", label="DPC-WSINDy"),
        Line2D([0], [0], color=COL["WSINDy"], lw=1.1, ls="--", alpha=0.8, label="WSINDy"),
        Line2D([0], [0], color=COL["SINDy"], lw=1.05, ls=":", label="SINDy"),
    ]
    ax.legend(handles=p_leg, loc="upper left", ncol=2, fontsize=6.1, handlelength=1.6, columnspacing=0.8, borderpad=0.3)
    panel_tag(ax, "c", dx=-0.16, dy=1.04)

    # (d) Active coefficient bar comparison at 30% noise
    ax = fig.add_subplot(gs[1, 1])
    style_open_axes(ax)
    th_t = np.array(b1["theta_true"])
    act_idx = [i for i, v in enumerate(th_t) if abs(v) > 0]
    labels_act = [r"$k_1$", r"$k_2$", r"$k_3$", r"$c_0$", r"$c_2$", r"$F_1$", r"$F_2$"]
    xp = np.arange(len(act_idx))
    w = 0.20
    ax.bar(xp - 1.5 * w, th_t[act_idx], width=w, color=COL["True"], edgecolor="#111111", lw=0.3, label="True")
    ax.bar(xp - 0.5 * w, np.array(b1["rep_30_thetas"]["DPC-WSINDy"])[act_idx], width=w, color=COL["DPC-WSINDy"], edgecolor="#111111", lw=0.3, label="DPC-WSINDy")
    ax.bar(xp + 0.5 * w, np.array(b1["rep_30_thetas"]["WSINDy"])[act_idx], width=w, color=COL["WSINDy"], edgecolor="#111111", lw=0.3, label="WSINDy")
    ax.bar(xp + 1.5 * w, np.array(b1["rep_30_thetas"]["SINDy"])[act_idx], width=w, color=COL["SINDy"], edgecolor="#111111", lw=0.3, label="SINDy")
    ax.axhline(0, color="#333333", lw=0.6)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels_act)
    ax.set_ylabel("Identified coefficient")
    ax.set_title(r"Active parameters ($\eta=30\%$)")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", ncol=2, fontsize=6.1, borderpad=0.3)
    panel_tag(ax, "d", dx=-0.15, dy=1.04)

    save_fig(fig, "fig2_duffing_vdp_benchmark")


# ---------------------------------------------------------------------------
# Figure 3: Benchmark II — 2-DOF host-NES detached isola + 220x220 GPU basins
# ---------------------------------------------------------------------------
def fig3_nes_isola_continuation(metrics, cache):
    om = cache["b2_om_grid"]
    a = cache["b2_a_grid"]
    OO, AA = np.meshgrid(om, a)
    R_t, R_d, R_w = cache["b2_R_true"], cache["b2_R_dpc"], cache["b2_R_ws"]
    b2 = metrics["benchmark_2_nes_2dof"]
    gb = b2["gpu_basin"]

    fig = plt.figure(figsize=(W_DOUBLE, 5.25))
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.28,
                           left=0.08, right=0.985, top=0.92, bottom=0.09)

    # (a) Full FRC with main branch + detached isola
    ax = fig.add_subplot(gs[0, 0])
    style_open_axes(ax)
    ax.contour(OO, AA, R_t, levels=[0.0], colors=[COL["True"]], linewidths=1.75, linestyles="-")
    ax.contour(OO, AA, R_d, levels=[0.0], colors=[COL["DPC-WSINDy"]], linewidths=1.45, linestyles="--")
    ax.contour(OO, AA, R_w, levels=[0.0], colors=[COL["WSINDy"]], linewidths=1.25, linestyles=":")
    ax.plot(cache["b2_verif_om_main"], cache["b2_verif_aw_main"], "o", color=COL["mWSINDy-Debiased"],
            ms=3.8, markeredgecolor="#1A1A1A", markeredgewidth=0.35, zorder=5)
    ax.plot(cache["b2_verif_om_iso"], cache["b2_verif_aw_iso"], "^", color=COL["Accent"],
            ms=4.5, markeredgecolor="#1A1A1A", markeredgewidth=0.35, zorder=5)
    ax.annotate("Detached\nisola", xy=(0.905, 1.72), xytext=(0.846, 2.15),
                arrowprops=dict(arrowstyle="->", color="#222222", lw=0.75), fontsize=6.8, fontweight="bold")
    handles = [
        Line2D([0], [0], color=COL["True"], lw=1.75, ls="-", label="True HBM FRC"),
        Line2D([0], [0], color=COL["DPC-WSINDy"], lw=1.45, ls="--", label=r"DPC-WSINDy ($\eta=25\%$)"),
        Line2D([0], [0], color=COL["WSINDy"], lw=1.25, ls=":", label=r"WSINDy ($\eta=25\%$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL["mWSINDy-Debiased"], markeredgecolor="#1A1A1A", markeredgewidth=0.4, ms=4.2, label="ODE (main)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=COL["Accent"], markeredgecolor="#1A1A1A", markeredgewidth=0.4, ms=4.6, label="ODE (isola)"),
    ]
    ax.set_xlim(0.84, 1.14)
    ax.set_ylim(0.0, 2.68)
    ax.set_xlabel(r"Excitation frequency $\Omega$")
    ax.set_ylabel(r"NES amplitude $A_w$")
    ax.set_title("2-DOF host–NES frequency response")
    ax.grid(True)
    ax.legend(handles=handles, loc="upper right", fontsize=6.0, handlelength=1.7, borderpad=0.32)
    panel_tag(ax, "a", dx=-0.16, dy=1.04)

    # (b) Zoomed detached isola
    ax = fig.add_subplot(gs[0, 1])
    style_open_axes(ax)
    ax.contour(OO, AA, R_t, levels=[0.0], colors=[COL["True"]], linewidths=1.8, linestyles="-")
    ax.contour(OO, AA, R_d, levels=[0.0], colors=[COL["DPC-WSINDy"]], linewidths=1.5, linestyles="--")
    ax.contour(OO, AA, R_w, levels=[0.0], colors=[COL["WSINDy"]], linewidths=1.3, linestyles=":")
    ax.plot(cache["b2_verif_om_iso"], cache["b2_verif_aw_iso"], "^", color=COL["Accent"],
            ms=4.8, markeredgecolor="#1A1A1A", markeredgewidth=0.35, zorder=5)
    r_dpc = b2["methods"]["DPC-WSINDy"]["isola_rate"] * 100
    r_mw = b2["methods"]["mWSINDy-Debiased"]["isola_rate"] * 100
    r_ws = b2["methods"]["WSINDy"]["isola_rate"] * 100
    r_si = b2["methods"]["SINDy"]["isola_rate"] * 100
    ax.text(0.04, 0.94,
            f"Isola preserved ($N_{{\\mathrm{{MC}}}}={b2['n_mc']}$):\n"
            f"DPC-WSINDy: {r_dpc:.0f}%  |  WSINDy: {r_ws:.0f}%\n"
            f"mWSINDy-Deb: {r_mw:.0f}%  |  SINDy: {r_si:.0f}%",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.3,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))
    ax.set_xlim(0.855, 0.995)
    ax.set_ylim(0.85, 2.68)
    ax.set_xlabel(r"Excitation frequency $\Omega$")
    ax.set_ylabel(r"Relative amplitude $A_w$")
    ax.set_title("Zoomed detached isola fidelity")
    ax.grid(True)
    panel_tag(ax, "b", dx=-0.16, dy=1.04)

    # (c) & (d) 220x220 FP64 basins of attraction at Omega=0.93
    cmap_b = ListedColormap([COL["SINDy"], COL["BasinMain"], COL["BasinIso"]])
    ext = [-2.4, 2.4, -2.4, 2.4]

    def to_cls(B):
        C = np.zeros(B.shape, dtype=int)
        C[(B >= 0.0) & (B < 0.90)] = 1
        C[B >= 0.90] = 2
        return C

    ct_img = to_cls(cache["b2_basin_true"])
    cd_img = to_cls(cache["b2_basin_dpc"])
    gx = np.linspace(-2.4, 2.4, ct_img.shape[1])
    gy = np.linspace(-2.4, 2.4, ct_img.shape[0])

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(ct_img, origin="lower", extent=ext, cmap=cmap_b, vmin=0, vmax=2, aspect="auto", interpolation="nearest")
    ax.contour(gx, gy, ct_img, levels=[1.5], colors=["#111111"], linewidths=0.45)
    ax.set_xlabel(r"Initial relative displacement $w(0)$")
    ax.set_ylabel(r"Initial relative velocity $\dot{w}(0)$")
    ax.set_title(rf"True basin ($\Omega=0.93$, $\mathcal{{A}}_{{\mathrm{{iso}}}}={gb['isola_area_true_pct']:.1f}$%)")
    pleg = [
        Patch(facecolor=COL["BasinMain"], edgecolor="#111111", lw=0.4, label=r"Main branch ($A_w^\infty < 0.9$)"),
        Patch(facecolor=COL["BasinIso"], edgecolor="#111111", lw=0.4, label=r"Detached isola ($A_w^\infty \geq 0.9$)"),
    ]
    ax.legend(handles=pleg, loc="upper right", fontsize=6.1, borderpad=0.3)
    panel_tag(ax, "c", dx=-0.16, dy=1.04)

    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(cd_img, origin="lower", extent=ext, cmap=cmap_b, vmin=0, vmax=2, aspect="auto", interpolation="nearest")
    ax.contour(gx, gy, cd_img, levels=[1.5], colors=["#111111"], linewidths=0.45)
    ax.set_xlabel(r"Initial relative displacement $w(0)$")
    ax.set_ylabel(r"Initial relative velocity $\dot{w}(0)$")
    ax.set_title(rf"DPC-WSINDy basin (acc. {gb['acc_dpc_pct']:.1f}%, $\mathcal{{A}}_{{\mathrm{{iso}}}}={gb['isola_area_dpc_pct']:.1f}$%)")
    ax.text(0.03, 0.04, f"RTX 3050 CUDA: 48,400 trajs\nWSINDy basin acc.: {gb['acc_wsindy_pct']:.1f}%",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=6.1,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6, alpha=0.94))
    panel_tag(ax, "d", dx=-0.16, dy=1.04)

    save_fig(fig, "fig3_nes_isola_continuation")


# ---------------------------------------------------------------------------
# Figure 4: Benchmark II — Impulse TET efficiency & 1:1 transient capture STFT
# ---------------------------------------------------------------------------
def fig4_nes_tet_wavelet(metrics, cache):
    fig = plt.figure(figsize=(W_DOUBLE, 2.55))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.02, 1.05], wspace=0.34,
                           left=0.075, right=0.94, top=0.84, bottom=0.19)
    Iopt = metrics["benchmark_2_nes_2dof"]["tet"]["I_opt"]

    # (a) Impulse TET efficiency curve
    ax = fig.add_subplot(gs[0])
    style_open_axes(ax)
    Ig = cache["b2_I_grid"]
    ax.plot(Ig, cache["b2_tet_true"], color=COL["True"], ls="-", lw=1.6, label="True model")
    ax.plot(Ig, cache["b2_tet_dpc"], color=COL["DPC-WSINDy"], ls="--", marker="o", lw=1.3, ms=3.5, label=r"DPC-WSINDy ($\eta=25\%$)")
    ax.plot(Ig, cache["b2_tet_ws"], color=COL["WSINDy"], ls=":", marker="^", lw=1.25, ms=3.5, label=r"WSINDy ($\eta=25\%$)")
    ax.axvline(Iopt, color="#64748B", ls="-.", lw=0.75)
    ax.text(Iopt + 0.03, 44, rf"$I_{{\mathrm{{opt}}}}={Iopt:.2f}$", fontsize=6.0, color="#475569")
    ax.text(0.50, 0.96, "WSINDy blows up (>100%)\n($c_1=-0.057, k_{n5}=-0.165$)",
            transform=ax.transAxes, va="top", ha="center", fontsize=5.8, color=COL["SINDy"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#FEB2B2", lw=0.55))
    ax.set_xlim(0.0, 1.40)
    ax.set_ylim(-4, 122)
    ax.set_xlabel(r"Impulse velocity $I_0$")
    ax.set_ylabel(r"TET efficiency $\eta_{\mathrm{TET}}$ (%)")
    ax.set_title("Impulse TET efficiency")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=5.9, handlelength=1.6, borderpad=0.28)
    panel_tag(ax, "a", dx=-0.22, dy=1.04)

    # (b) Optimal impulse transient decay
    ax = fig.add_subplot(gs[1])
    style_open_axes(ax)
    t = cache["b2_t_imp"]
    ax.plot(t, cache["b2_x1_true"], color=COL["True"], lw=1.25, label=r"True $x_1(t)$")
    ax.plot(t, cache["b2_x1_dpc"], color=COL["DPC-WSINDy"], ls="--", lw=1.15, label=r"DPC-WSINDy $x_1(t)$")
    ax.set_xlim(0, 75)
    ax.set_ylim(-0.62, 0.65)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Host displacement $x_1(t)$")
    ax.set_title(rf"Transient decay ($I_0={Iopt:.2f}$)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.1, borderpad=0.28)
    panel_tag(ax, "b", dx=-0.22, dy=1.04)

    # (c) STFT spectrogram of NES relative motion w(t)
    ax = fig.add_subplot(gs[2])
    dt = float(t[1] - t[0])
    f_st, t_st, Zxx = stft(cache["b2_w_dpc"], fs=1.0 / dt, nperseg=256, noverlap=220)
    pcm = ax.pcolormesh(t_st, 2.0 * np.pi * f_st, np.abs(Zxx), shading="gouraud", cmap="viridis", rasterized=True)
    ax.axhline(1.0, color="#FFFFFF", ls="--", lw=0.85, alpha=0.9)
    ax.text(72, 1.08, r"$\omega_1=1.0$ (1:1 capture)", color="#FFFFFF", fontsize=5.6, fontweight="bold", ha="right")
    ax.set_xlim(0, 75)
    ax.set_ylim(0.0, 2.2)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Frequency $\omega$")
    ax.set_title("NES STFT (DPC-WSINDy)")
    cbar = fig.colorbar(pcm, ax=ax, pad=0.03, fraction=0.055)
    cbar.set_label(r"$|W(t,\omega)|$", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.6)
    panel_tag(ax, "c", dx=-0.20, dy=1.04)

    save_fig(fig, "fig4_nes_tet_wavelet")


# ---------------------------------------------------------------------------
# Figure 5: Benchmark III — 3D memristive Chua chaos (eta=10%, 20 dB SNR)
# ---------------------------------------------------------------------------
def fig5_memristive_chaos(metrics, cache):
    b3 = metrics["benchmark_3_chua_memristive"]
    lle10 = b3["rep_10_lle"]

    fig = plt.figure(figsize=(W_DOUBLE, 4.95))
    gs = gridspec.GridSpec(2, 2, hspace=0.39, wspace=0.28,
                           left=0.08, right=0.985, top=0.91, bottom=0.095)

    # (a) Double-scroll strange attractor projection (x, z) at eta=10% (20 dB SNR)
    ax = fig.add_subplot(gs[0, 0])
    style_open_axes(ax)
    xt, yt, zt = cache["b3_true_xyz"]
    ax.plot(xt, zt, color=COL["True"], lw=0.65, alpha=0.85, label="True double scroll")
    xd, yd, zd = cache["b3_10_DPC-WSINDy_xyz"]
    if np.all(np.isfinite(xd)) and len(xd) > 20:
        ax.plot(xd, zd, color=COL["DPC-WSINDy"], lw=0.55, alpha=0.72, label=r"DPC-WSINDy ($\eta=10\%$)")
    xw, yw, zw = cache["b3_10_WSINDy_xyz"]
    if np.all(np.isfinite(xw)) and len(xw) > 20:
        ax.plot(xw, zw, color=COL["WSINDy"], lw=0.65, ls="--", alpha=0.85, label=r"WSINDy ($\eta=10\%$)")
    ax.set_xlabel(r"Voltage/flux state $x$")
    ax.set_ylabel(r"Current state $z$")
    ax.set_title(r"Double-scroll attractor ($\eta=10\%$)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.1, borderpad=0.3)
    panel_tag(ax, "a", dx=-0.16, dy=1.04)

    # (b) Largest Lyapunov exponent convergence at eta=10%
    ax = fig.add_subplot(gs[0, 1])
    style_open_axes(ax)
    lt = cache["b3_lle_t"]
    ax.plot(lt, cache["b3_lle_true"], color=COL["True"], lw=1.6, label=f"True ({lle10['true']:.3f})")
    for m, short_lbl in [("DPC-WSINDy", "DPC-WSINDy"), ("mWSINDy-Debiased", "mWSINDy-Deb"), ("WSINDy", "WSINDy")]:
        lh = cache[f"b3_10_lle_{m}"]
        val = lle10[m]
        if val is not None and np.all(np.isfinite(lh)):
            ax.plot(lt, lh, color=COL[m], ls=LS[m], lw=1.35, label=f"{short_lbl} ({val:.3f})")
    ax.axhline(0.0, color="#64748B", lw=0.65, ls="-")
    ax.set_xlim(0, 120)
    ax.set_xlabel(r"Integration time $t$")
    ax.set_ylabel(r"LLE $\lambda_{\max}(t)$")
    ax.set_title(r"Benettin LLE convergence ($\eta=10\%$)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=6.2, handlelength=1.8, borderpad=0.3)
    panel_tag(ax, "b", dx=-0.16, dy=1.04)

    # (c) & (d) High-resolution 600-slice RTX 3050 bifurcation diagrams
    ax = fig.add_subplot(gs[1, 0])
    style_open_axes(ax)
    ax.plot(cache["b3_bif_true_a"], cache["b3_bif_true_x"], ".", color=COL["True"], ms=0.95, alpha=0.65, rasterized=True)
    ax.set_xlim(7.7, 10.7)
    ax.set_ylim(-2.25, 2.85)
    ax.set_xlabel(r"Bifurcation parameter $\alpha$")
    ax.set_ylabel(r"Local maxima $x_{\max}$")
    ax.set_title("True bifurcation (600 GPU slices)")
    ax.grid(True)
    panel_tag(ax, "c", dx=-0.16, dy=1.04)

    ax = fig.add_subplot(gs[1, 1])
    style_open_axes(ax)
    ax.plot(cache["b3_10_bif_dpc_a"], cache["b3_10_bif_dpc_x"], ".", color=COL["DPC-WSINDy"], ms=0.95, alpha=0.65, rasterized=True)
    ax.set_xlim(7.7, 10.7)
    ax.set_ylim(-2.25, 2.85)
    ax.set_xlabel(r"Bifurcation parameter $\alpha$")
    ax.set_ylabel(r"Local maxima $x_{\max}$")
    ax.set_title(r"DPC-WSINDy bifurcation ($\eta=10\%$)")
    ax.grid(True)
    panel_tag(ax, "d", dx=-0.16, dy=1.04)

    save_fig(fig, "fig5_memristive_chaos")


# ---------------------------------------------------------------------------
# Figure 6: GPU global stability (RBR) & component ablation
# ---------------------------------------------------------------------------
def fig6_ablation_and_stability(metrics):
    b1 = metrics["benchmark_1_duffing_vdp"]
    b3 = metrics["benchmark_3_chua_memristive"]
    nl1 = np.array(b1["noise_levels"]) * 100.0
    nl3 = np.array(b3["noise_levels"]) * 100.0

    fig = plt.figure(figsize=(W_DOUBLE, 2.75))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.18], wspace=0.35,
                           left=0.075, right=0.99, top=0.77, bottom=0.19)

    leg_handles = [
        Line2D([0], [0], color=COL[m], ls=LS[m], marker=MKR[m], lw=1.45, ms=4.2, label=LBL[m])
        for m in ["DPC-WSINDy", "mWSINDy-Debiased", "WSINDy", "SINDy"]
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=4, fontsize=6.8, handlelength=2.1, columnspacing=1.1, borderpad=0.35)

    # (a) Rollout boundedness rate: Duffing-VdP
    ax = fig.add_subplot(gs[0])
    style_open_axes(ax)
    for m in ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]:
        rbr = np.array(b1["methods"][m]["rbr"]) * 100.0
        ax.plot(nl1, rbr, color=COL[m], ls=LS[m], marker=MKR[m], lw=1.35, ms=3.8)
    ax.set_xlim(-1, 41)
    ax.set_ylim(25, 106)
    ax.set_xlabel(r"Noise level $\eta$ (%)")
    ax.set_ylabel("Boundedness rate RBR (%)")
    ax.set_title("Stability: Duffing–VdP")
    ax.grid(True)
    panel_tag(ax, "a", dx=-0.22, dy=1.05)

    # (b) Rollout boundedness rate: Chua chaos
    ax = fig.add_subplot(gs[1])
    style_open_axes(ax)
    for m in ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]:
        rbr = np.array(b3["methods"][m]["rbr"]) * 100.0
        ax.plot(nl3, rbr, color=COL[m], ls=LS[m], marker=MKR[m], lw=1.35, ms=3.8)
    ax.set_xlim(-1, 41)
    ax.set_ylim(25, 106)
    ax.set_xlabel(r"Noise level $\eta$ (%)")
    ax.set_ylabel("Boundedness rate RBR (%)")
    ax.set_title("Stability: Chua chaos")
    ax.grid(True)
    panel_tag(ax, "b", dx=-0.22, dy=1.05)

    # (c) Component ablation grouped bar chart with direct value labels
    ax = fig.add_subplot(gs[2])
    style_open_axes(ax)
    idx30_1 = b1["noise_levels"].index(0.30)
    idx30_3 = b3["noise_levels"].index(0.30)
    cats = ["SINDy", "WSINDy", "mWSINDy-\nDeb.", "DPC-\nWSINDy"]
    keys = ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]
    e1 = [b1["methods"][k]["err_mean"][idx30_1] * 100.0 for k in keys]
    e3 = [b3["methods"][k]["err_mean"][idx30_3] * 100.0 for k in keys]
    xp = np.arange(len(cats))
    w = 0.36
    b_a = ax.bar(xp - w / 2, e1, width=w, color=COL["DPC-WSINDy"], edgecolor="#111111", lw=0.3, label=r"Duffing–VdP ($\eta=30\%$)")
    b_b = ax.bar(xp + w / 2, e3, width=w, color=COL["mWSINDy-Debiased"], edgecolor="#111111", lw=0.3, label=r"Chua chaos ($\eta=30\%$)")
    for bars in (b_a, b_b):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 2.2, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=5.6, color="#222222")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=6.8)
    ax.set_ylim(0, 172)
    ax.set_ylabel(r"Mean relative error $E_\xi$ (%)")
    ax.set_title(r"Ablation ($\eta=30\%$)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=5.8, borderpad=0.26, ncol=1)
    panel_tag(ax, "c", dx=-0.20, dy=1.05)

    save_fig(fig, "fig6_ablation_and_stability")


def main():
    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json")) as f:
        metrics = json.load(f)
    cache = np.load(os.path.join(RESULTS_DIR, "plot_cache.npz"))
    fig1_framework_and_bias(metrics, cache)
    fig2_duffing_vdp_benchmark(metrics, cache)
    fig3_nes_isola_continuation(metrics, cache)
    fig4_nes_tet_wavelet(metrics, cache)
    fig5_memristive_chaos(metrics, cache)
    fig6_ablation_and_stability(metrics)
    print("\nALL 6 PUBLICATION-QUALITY 600-DPI FIGURES GENERATED.")


if __name__ == "__main__":
    main()
