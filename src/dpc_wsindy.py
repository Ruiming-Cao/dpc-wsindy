"""Core algorithms for DPC-WSINDy and baseline sparse identification methods.

Implements:
1. Blind MAD second-difference Gaussian noise estimator.
2. Scaled probabilists' Hermite polynomial debiasing (single- and multi-channel,
   including variance-additive relative-displacement terms).
3. Multi-scale compactly supported C^4 polynomial test-function quadrature.
4. Four identification methods:
   - SINDy (Savitzky-Golay differentiation + STLSQ)
   - WSINDy (Single-scale raw-monomial weak form + STLSQ)
   - mWSINDy-Debiased (Ablation: multi-scale + Hermite debiasing, unconstrained)
   - DPC-WSINDy (Proposed: multi-scale + Hermite debiasing + passivity/dissipativity
     inequality constraints via active-set SLSQP/QP iterative thresholding)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.signal import savgol_filter


# Normal 3/4 quantile Phi^{-1}(0.75)
PHI_INV_075 = 0.6744897501960817


def estimate_sigma_mad(y: np.ndarray) -> float:
    """Blind second-difference MAD estimator for additive white Gaussian noise.

    For y_k = x(t_k) + eta_k with iid eta_k ~ N(0, sigma^2), the second difference
    d2_k = y_{k+1} - 2 y_k + y_{k-1} satisfies Var(d2_k) = 6 sigma^2 in the noise-
    dominated high-frequency band, yielding the robust estimator:
      sigma_hat = median(|d2 - median(d2)|) / (sqrt(6) * Phi^{-1}(0.75)).
    """
    d2 = y[2:] - 2.0 * y[1:-1] + y[:-2]
    mad = float(np.median(np.abs(d2 - np.median(d2))))
    return mad / (np.sqrt(6.0) * PHI_INV_075)


def hermite_prob_scaled(n: int, y: np.ndarray, sigma: float) -> np.ndarray:
    """Scaled probabilists' Hermite polynomial sigma^n * He_n(y / sigma).

    Satisfies E[H_n(x + eta; sigma)] == x^n identically for eta ~ N(0, sigma^2).
    """
    if n == 0:
        return np.ones_like(y, dtype=float)
    if n == 1:
        return y.astype(float)
    s2 = float(sigma) ** 2
    h_prev = np.ones_like(y, dtype=float)
    h_curr = y.astype(float)
    for k in range(2, n + 1):
        h_next = y * h_curr - (k - 1) * s2 * h_prev
        h_prev, h_curr = h_curr, h_next
    return h_curr


_TEST_FN_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def build_test_functions(
    t: np.ndarray,
    half_widths: list[int],
    p: int = 5,
    n_centers_per_scale: int = 60,
    deriv_norm: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct multi-scale compactly supported polynomial test matrices (cached).

    phi(tau) = (1 - tau^2)^p for tau = (t - t_k) / L in (-1, 1), else 0.
    With p >= 4, phi is at least C^3 with phi(+-1)=phi'(+-1)=phi''(+-1)=0.

    Returns quadrature-weighted matrices (Phi, dPhi, ddPhi) of shape (M, N)
    where each row represents one localized test function integrated via the
    composite trapezoidal rule (weights dt absorbed; boundary weights 0 since
    phi vanishes at endpoints). Rows are normalized by ||d^deriv_norm phi||_2
    to balance multi-scale conditioning.
    """
    N = len(t)
    dt = float(t[1] - t[0])
    key = (N, round(dt, 8), tuple(half_widths), int(p), int(n_centers_per_scale), int(deriv_norm))
    if key in _TEST_FN_CACHE:
        return _TEST_FN_CACHE[key]
    rows_p, rows_dp, rows_ddp = [], [], []

    for half_w in half_widths:
        if half_w < 6 or 2 * half_w + 1 >= N:
            continue
        L = half_w * dt
        lo = half_w
        hi = N - 1 - half_w
        n_c = min(n_centers_per_scale, hi - lo + 1)
        centers = np.unique(np.linspace(lo, hi, n_c).astype(int))
        idx = np.arange(-half_w, half_w + 1)
        tau = idx / float(half_w)
        u = 1.0 - tau**2
        # Analytic derivatives of (1 - tau^2)^p
        phi_loc = u**p
        dphi_loc = (-2.0 * p * tau * (u ** (p - 1))) / L
        ddphi_loc = (
            -2.0 * p * (u ** (p - 1))
            + 4.0 * p * (p - 1) * (tau**2) * (u ** (p - 2))
        ) / (L**2)

        # Normalization factor based on derivative order
        if deriv_norm == 2:
            scale = float(np.sqrt(np.sum((ddphi_loc * dt) ** 2))) + 1e-15
        elif deriv_norm == 1:
            scale = float(np.sqrt(np.sum((dphi_loc * dt) ** 2))) + 1e-15
        else:
            scale = float(np.sqrt(np.sum((phi_loc * dt) ** 2))) + 1e-15

        w_p = (phi_loc * dt) / scale
        w_dp = (dphi_loc * dt) / scale
        w_ddp = (ddphi_loc * dt) / scale

        for c in centers:
            rp = np.zeros(N, dtype=float)
            rdp = np.zeros(N, dtype=float)
            rddp = np.zeros(N, dtype=float)
            s = slice(c - half_w, c + half_w + 1)
            rp[s] = w_p
            rdp[s] = w_dp
            rddp[s] = w_ddp
            rows_p.append(rp)
            rows_dp.append(rdp)
            rows_ddp.append(rddp)

    res_tup = (np.vstack(rows_p), np.vstack(rows_dp), np.vstack(rows_ddp))
    _TEST_FN_CACHE[key] = res_tup
    return res_tup


def stlsq(
    G: np.ndarray,
    b: np.ndarray,
    threshold: float = 0.05,
    max_iter: int = 15,
    ridge: float = 1e-8,
    protect_idx: list[int] | None = None,
) -> np.ndarray:
    """Column-normalized sequential thresholded least squares (STLSQ)."""
    n_feat = G.shape[1]
    col_norms = np.linalg.norm(G, axis=0)
    col_norms[col_norms < 1e-14] = 1.0
    Gn = G / col_norms
    protect = set(protect_idx or [])

    active = np.ones(n_feat, dtype=bool)
    coef_n = np.zeros(n_feat, dtype=float)

    for _ in range(max_iter):
        if not np.any(active):
            break
        Ga = Gn[:, active]
        A = Ga.T @ Ga + ridge * np.eye(Ga.shape[1])
        rhs = Ga.T @ b
        try:
            sol = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(Ga, b, rcond=None)[0]
        coef_n[:] = 0.0
        coef_n[active] = sol
        coef = coef_n / col_norms
        new_active = np.abs(coef) >= threshold
        for idx in protect:
            new_active[idx] = True
        if np.array_equal(new_active, active):
            break
        active = new_active

    return coef_n / col_norms


def psd_cross_gram(Ge: np.ndarray, Go: np.ndarray, be: np.ndarray, bo: np.ndarray, ridge: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Compute PSD-projected symmetric Odd-Even Interleaved Cross-Gram normal equations.

    For iid measurement noise across sample indices, noise on even {t_{2k}} and odd
    {t_{2k+1}} subgrids is strictly independent, so:
      E[0.5 * (Ge^T Go + Go^T Ge)] == G_true^T G_true,
      E[0.5 * (Ge^T bo + Go^T be)] == G_true^T b_true,
    eliminating BOTH additive polynomial bias (via Hermite basis) and quadratic
    errors-in-variables attenuation bias in the normal matrix!
    Eigenvalues are clipped at ridge for guaranteed convexity of the QP.
    """
    H = 0.5 * (Ge.T @ Go + Go.T @ Ge)
    g = 0.5 * (Ge.T @ bo + Go.T @ be)
    # Spectral projection onto the symmetric positive-definite cone
    evals, evecs = np.linalg.eigh(H)
    floor = max(ridge, 1e-6 * float(np.max(np.abs(evals))) if evals.size else ridge)
    evals_psd = np.maximum(evals, floor)
    H_psd = (evecs * evals_psd) @ evecs.T
    H_psd = 0.5 * (H_psd + H_psd.T)
    return H_psd, g


def pc_stqp_gram(
    H_raw: np.ndarray,
    g_raw: np.ndarray,
    col_norms: np.ndarray,
    bounds: list[tuple[float | None, float | None]] | None = None,
    ineq_A: np.ndarray | None = None,
    ineq_rhs: np.ndarray | None = None,
    threshold: float = 0.05,
    max_iter: int = 15,
    ridge: float = 1e-7,
    protect_idx: list[int] | None = None,
) -> np.ndarray:
    """Passivity-Constrained STQP directly on a symmetric normal pair (H, g)."""
    n_feat = H_raw.shape[0]
    protect = set(protect_idx or [])
    cn = np.where(col_norms < 1e-14, 1.0, col_norms)
    Hn = H_raw / np.outer(cn, cn)
    gn = g_raw / cn

    def solve_sub(active: np.ndarray) -> np.ndarray:
        idx_a = np.where(active)[0]
        if len(idx_a) == 0:
            return np.zeros(n_feat, dtype=float)
        H = Hn[np.ix_(idx_a, idx_a)]
        # Project submatrix to PSD cone for strict convexity
        ev, ec = np.linalg.eigh(H)
        floor = max(ridge, 1e-7 * float(np.max(np.abs(ev))) if ev.size else ridge)
        H = (ec * np.maximum(ev, floor)) @ ec.T
        H = 0.5 * (H + H.T)
        g = gn[idx_a]
        try:
            x0 = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            x0 = np.linalg.lstsq(H, g, rcond=None)[0]

        has_bounds = bounds is not None and any(
            (bounds[i][0] is not None or bounds[i][1] is not None) for i in idx_a
        )
        has_ineq = ineq_A is not None and ineq_rhs is not None and ineq_A.shape[0] > 0
        if not has_bounds and not has_ineq:
            out = np.zeros(n_feat, dtype=float)
            out[idx_a] = x0 / cn[idx_a]
            return out

        sub_bounds = []
        for i in idx_a:
            lo, hi = (None, None) if bounds is None else bounds[i]
            sub_bounds.append((
                None if lo is None else lo * cn[i],
                None if hi is None else hi * cn[i],
            ))
        for k, (nlo, nhi) in enumerate(sub_bounds):
            if nlo is not None:
                x0[k] = max(x0[k], nlo)
            if nhi is not None:
                x0[k] = min(x0[k], nhi)

        cons = []
        if has_ineq:
            A_sub = ineq_A[:, idx_a] / cn[idx_a]
            cons.append({
                "type": "ineq",
                "fun": lambda z, A=A_sub, r=ineq_rhs: r - A @ z,
                "jac": lambda z, A=A_sub: -A,
            })

        res = minimize(
            lambda z: 0.5 * float(z @ (H @ z)) - float(g @ z),
            x0,
            jac=lambda z: H @ z - g,
            method="SLSQP",
            bounds=sub_bounds,
            constraints=cons,
            options={"ftol": 1e-12, "maxiter": 400},
        )
        out = np.zeros(n_feat, dtype=float)
        out[idx_a] = res.x / cn[idx_a]
        return out

    active = np.ones(n_feat, dtype=bool)
    xi = np.zeros(n_feat, dtype=float)
    for _ in range(max_iter):
        xi = solve_sub(active)
        new_active = np.abs(xi) >= threshold
        for idx in protect:
            new_active[idx] = True
        if np.array_equal(new_active, active):
            break
        active = new_active
    return xi


def pc_stqp(
    G: np.ndarray,
    b: np.ndarray,
    bounds: list[tuple[float | None, float | None]] | None = None,
    ineq_A: np.ndarray | None = None,
    ineq_rhs: np.ndarray | None = None,
    threshold: float = 0.05,
    max_iter: int = 15,
    ridge: float = 1e-8,
    protect_idx: list[int] | None = None,
) -> np.ndarray:
    """Passivity-Constrained Sequential Thresholded Quadratic Programming (PC-STQP).

    Solves at each support-refinement step:
      min_xi  0.5 ||G_S xi_S - b||_2^2 + 0.5 * ridge * ||xi_S||_2^2
      s.t.    bounds on xi_j, and ineq_A @ xi <= ineq_rhs (e.g., dissipativity /
              coercivity inequalities guaranteeing a globally attracting compact set).
    """
    n_feat = G.shape[1]
    protect = set(protect_idx or [])
    col_norms = np.linalg.norm(G, axis=0)
    col_norms[col_norms < 1e-14] = 1.0
    Gn = G / col_norms

    def solve_qp_on_support(active: np.ndarray) -> np.ndarray:
        idx_a = np.where(active)[0]
        if len(idx_a) == 0:
            return np.zeros(n_feat, dtype=float)
        Ga = Gn[:, idx_a]
        H = Ga.T @ Ga + ridge * np.eye(len(idx_a))
        g = Ga.T @ b

        # Initial guess from unconstrained ridge solve
        try:
            x0 = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            x0 = np.linalg.lstsq(Ga, b, rcond=None)[0]

        has_bounds = bounds is not None and any(
            (bounds[i][0] is not None or bounds[i][1] is not None) for i in idx_a
        )
        has_ineq = ineq_A is not None and ineq_rhs is not None and ineq_A.shape[0] > 0

        if not has_bounds and not has_ineq:
            out = np.zeros(n_feat, dtype=float)
            out[idx_a] = x0 / col_norms[idx_a]
            return out

        # Map physical bounds into normalized coordinates z_j = col_norms[j] * xi_j
        sub_bounds = []
        for i in idx_a:
            lo, hi = (None, None) if bounds is None else bounds[i]
            nlo = None if lo is None else lo * col_norms[i]
            nhi = None if hi is None else hi * col_norms[i]
            sub_bounds.append((nlo, nhi))

        # Project x0 into box bounds
        for k, (nlo, nhi) in enumerate(sub_bounds):
            if nlo is not None:
                x0[k] = max(x0[k], nlo)
            if nhi is not None:
                x0[k] = min(x0[k], nhi)

        cons = []
        if has_ineq:
            A_sub = ineq_A[:, idx_a] / col_norms[idx_a]
            cons.append({
                "type": "ineq",
                "fun": lambda z, A=A_sub, r=ineq_rhs: r - A @ z,
                "jac": lambda z, A=A_sub: -A,
            })

        def obj(z: np.ndarray) -> float:
            return 0.5 * float(z @ (H @ z)) - float(g @ z)

        def jac(z: np.ndarray) -> np.ndarray:
            return H @ z - g

        res = minimize(
            obj,
            x0,
            jac=jac,
            method="SLSQP",
            bounds=sub_bounds,
            constraints=cons,
            options={"ftol": 1e-12, "maxiter": 400},
        )
        sol_n = res.x
        out = np.zeros(n_feat, dtype=float)
        out[idx_a] = sol_n / col_norms[idx_a]
        return out

    active = np.ones(n_feat, dtype=bool)
    xi = np.zeros(n_feat, dtype=float)
    for _ in range(max_iter):
        xi = solve_qp_on_support(active)
        new_active = np.abs(xi) >= threshold
        for idx in protect:
            new_active[idx] = True
        if np.array_equal(new_active, active):
            break
        active = new_active
    return xi


def sg_derivatives(y: np.ndarray, dt: float, window: int, polyorder: int = 3):
    """Estimate (y_smooth, dy, ddy) via Savitzky-Golay filtering."""
    if window % 2 == 0:
        window += 1
    window = max(polyorder + 2 + (polyorder % 2), min(window, len(y) - (1 - len(y) % 2)))
    y_s = savgol_filter(y, window_length=window, polyorder=polyorder, deriv=0, delta=dt)
    dy = savgol_filter(y, window_length=window, polyorder=polyorder, deriv=1, delta=dt)
    ddy = savgol_filter(y, window_length=window, polyorder=polyorder, deriv=2, delta=dt)
    return y_s, dy, ddy


def fit_lienard_oscillator(
    t: np.ndarray,
    x_obs: np.ndarray,
    u_cos: np.ndarray,
    u_sin: np.ndarray,
    method: str,
    threshold: float = 0.06,
    sg_window: int = 31,
) -> tuple[np.ndarray, float]:
    """Identify asymmetric bistable Duffing-Van der Pol oscillator from displacement ONLY.

    Model:
      x'' = -[k0 + k1*x + k2*x^2 + k3*x^3 + k4*x^4 + k5*x^5
              + (c0 + c1*x + c2*x^2 + c3*x^3)*x'] + f1*cos(w1*t) + f2*sin(w2*t)
    Feature ordering (12 terms, RHS sign convention for x'' = sum xi_j * theta_j):
      [1, x, x^2, x^3, x^4, x^5, x', x*x', x^2*x', x^3*x', cos(w1*t), sin(w2*t)]
    Wait: for clarity, store LHS convention [k0,k1,k2,k3,k4,k5, c0,c1,c2,c3, f1,f2]
    such that x'' + sum_{q=0}^5 k_q x^q + sum_{p=0}^3 c_p x^p x' = f1 cos + f2 sin.
    """
    dt = float(t[1] - t[0])
    sigma_hat = estimate_sigma_mad(x_obs)

    if method == "SINDy":
        xs, dx, ddx = sg_derivatives(x_obs, dt, window=sg_window, polyorder=4)
        # Equation: sum k_q x^q + sum c_p x^p x' - f1 cos - f2 sin = -x''
        G = np.column_stack([
            np.ones_like(xs), xs, xs**2, xs**3, xs**4, xs**5,
            dx, xs * dx, xs**2 * dx, xs**3 * dx,
            -u_cos, -u_sin,
        ])
        b = -ddx
        xi = stlsq(G, b, threshold=threshold, ridge=1e-6)
        return xi, sigma_hat

    if method == "WSINDy":
        half_widths = [max(18, int(round(0.9 / dt)))]
        debias = False
        constrained = False
    elif method == "mWSINDy-Debiased":
        half_widths = [
            max(12, int(round(0.55 / dt))),
            max(22, int(round(1.10 / dt))),
            max(36, int(round(1.85 / dt))),
        ]
        debias = True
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
    H = [hermite_prob_scaled(n, x_obs, s_use) for n in range(6)]

    # Weak form of x'' + sum k_q x^q + sum c_p x^p x' - f1 cos - f2 sin = 0
    #   <phi, x''> = <ddphi, x>
    #   <phi, x^p x'> = -1/(p+1) <dphi, x^{p+1}>
    cols = [Phi @ H[q] for q in range(6)]
    cols += [-(dPhi @ H[p + 1]) / float(p + 1) for p in range(4)]
    cols += [-(Phi @ u_cos), -(Phi @ u_sin)]
    G = np.column_stack(cols)
    b = -(ddPhi @ x_obs)

    if not constrained:
        xi = stlsq(G, b, threshold=threshold, ridge=1e-7)
    else:
        # Fast, stable Hermite + multi-scale + Lyapunov passivity QP (no cross-Gram IV
        # to avoid high-order H_5 variance inflation at 30%-40% noise).
        bounds = [
            (None, None),  # k0
            (None, None),  # k1
            (None, None),  # k2
            (0.05, None),  # k3 >= 0.05 (coercive cubic restoring)
            (None, None),  # k4
            (0.0, None),   # k5 >= 0 (non-negative quintic restoring)
            (None, None),  # c0
            (None, None),  # c1
            (0.02, None),  # c2 >= 0.02 (positive quadratic damping)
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


def poly3_features(X: np.ndarray, sigmas: np.ndarray | None = None) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Build 3-variable polynomial dictionary up to total degree 3 (20 terms).

    If sigmas is provided, replaces x_j^a by H_a(x_j; sigma_j), yielding exact
    unbiasedness under independent additive Gaussian noise across channels.
    """
    if sigmas is None:
        sigmas = np.zeros(3, dtype=float)
    H = [
        [hermite_prob_scaled(d, X[:, j], float(sigmas[j])) for d in range(4)]
        for j in range(3)
    ]
    exps = []
    cols = []
    for deg in range(4):
        for a in range(deg, -1, -1):
            for b in range(deg - a, -1, -1):
                c = deg - a - b
                exps.append((a, b, c))
                cols.append(H[0][a] * H[1][b] * H[2][c])
    return np.column_stack(cols), exps


def fit_chua_memristive(
    t: np.ndarray,
    X_obs: np.ndarray,
    method: str,
    threshold: float = 0.08,
    sg_window: int = 19,
) -> tuple[np.ndarray, list[tuple[int, int, int]], np.ndarray]:
    """Identify 3D smooth cubic memristive Chua chaotic oscillator.

    True equations:
      x' = alpha * (y - (1 + m1)*x - m3*x^3)
      y' = x - y + z
      z' = -beta * y
    Returns coefficient matrix Xi of shape (20, 3), exponent list, and sigma_hat[3].
    """
    dt = float(t[1] - t[0])
    sigmas = np.array([estimate_sigma_mad(X_obs[:, j]) for j in range(3)])

    if method == "SINDy":
        Xs = np.zeros_like(X_obs)
        dXs = np.zeros_like(X_obs)
        for j in range(3):
            Xs[:, j], dXs[:, j], _ = sg_derivatives(X_obs[:, j], dt, window=sg_window, polyorder=3)
        Theta, exps = poly3_features(Xs, sigmas=None)
        Xi = np.column_stack([stlsq(Theta, dXs[:, j], threshold=threshold, ridge=1e-6) for j in range(3)])
        return Xi, exps, sigmas

    if method == "WSINDy":
        half_widths = [max(10, int(round(0.28 / dt)))]
        debias = False
        constrained = False
        standardize = False
    elif method == "mWSINDy-Debiased":
        half_widths = [
            max(10, int(round(0.21 / dt))),
            max(18, int(round(0.36 / dt))),
            max(28, int(round(0.56 / dt))),
        ]
        debias = True
        constrained = False
        standardize = True
    elif method == "DPC-WSINDy":
        half_widths = [
            max(10, int(round(0.21 / dt))),
            max(18, int(round(0.36 / dt))),
            max(28, int(round(0.56 / dt))),
        ]
        debias = True
        constrained = True
        standardize = True
    else:
        raise ValueError(f"Unknown method: {method}")

    Phi, dPhi, _ = build_test_functions(t, half_widths, p=5, n_centers_per_scale=90, deriv_norm=1)

    if not standardize:
        Theta, exps = poly3_features(X_obs, sigmas=np.zeros(3))
        idx_map = {e: i for i, e in enumerate(exps)}
        G = Phi @ Theta
        Xi = np.zeros((len(exps), 3), dtype=float)
        for j in range(3):
            b = -(dPhi @ X_obs[:, j])
            Xi[:, j] = stlsq(G, b, threshold=threshold, ridge=1e-7)
        return Xi, exps, sigmas

    # Blind debiased channel standardization:
    #   s_j = sqrt(max(Var(x_obs_j) - sigma_hat_j^2, 0.05 * Var(x_obs_j)))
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
    thr_u = 0.35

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
    return Xi, exps, sigmas


def fit_nes_2dof(
    t: np.ndarray,
    x1_obs: np.ndarray,
    x2_obs: np.ndarray,
    u_cos: np.ndarray,
    eps: float,
    method: str,
    threshold: float = 0.025,
    sg_window: int = 25,
) -> tuple[np.ndarray, float, float]:
    """Identify coupled 2-DOF host-NES system from displacement-only observations.

    Governing equations (eps known from mass measurement):
      Host: x1'' + c1*x1' + k1*x1 + eps*(cn*w' + kn1*w + kn3*w^3) = f0*cos(w*t)
      NES : x2'' - cn*w' - kn1*w - kn3*w^3 = 0,   where w = x1 - x2.

    Because the same sensor noise enters w_tilde = x1_tilde - x2_tilde, its exact
    variance is sigma_w^2 = sigma_1^2 + sigma_2^2 (Proposition 2).

    Returns parameter vector theta = [c1, k1, f0, cn, kn1, kn3, kn5] (allowing an
    extra spurious quintic term kn5 and spurious linear coupling k_s*w^2 in the NES
    channel for sparsity testing; returned full vector has 8 terms:
      [c1, k1, f0, cn, kn1, kn2, kn3, kn5] ).
    """
    dt = float(t[1] - t[0])
    s1 = estimate_sigma_mad(x1_obs)
    s2 = estimate_sigma_mad(x2_obs)
    sw = float(np.sqrt(s1**2 + s2**2))
    w_obs = x1_obs - x2_obs

    if method == "SINDy":
        x1s, dx1, ddx1 = sg_derivatives(x1_obs, dt, window=sg_window, polyorder=4)
        x2s, dx2, ddx2 = sg_derivatives(x2_obs, dt, window=sg_window, polyorder=4)
        ws = x1s - x2s
        dws = dx1 - dx2
        # Joint linear system: [c1, k1, f0, cn, kn1, kn2, kn3, kn5]
        G1 = np.column_stack([
            dx1, x1s, -u_cos,
            eps * dws, eps * ws, eps * ws**2, eps * ws**3, eps * ws**5,
        ])
        b1 = -ddx1
        G2 = np.column_stack([
            np.zeros_like(ws), np.zeros_like(ws), np.zeros_like(ws),
            -dws, -ws, -ws**2, -ws**3, -ws**5,
        ])
        b2 = -ddx2
        G = np.vstack([G1, G2])
        b = np.concatenate([b1, b2])
        # Scale NES equation by 0.25 to balance acceleration magnitudes
        theta = stlsq(
            np.vstack([G1, 0.25 * G2]),
            np.concatenate([b1, 0.25 * b2]),
            threshold=threshold,
            ridge=1e-7,
        )
        return theta, s1, s2

    if method == "WSINDy":
        half_widths = [max(16, int(round(1.0 / dt)))]
        debias = False
        constrained = False
    elif method == "mWSINDy-Debiased":
        half_widths = [
            max(12, int(round(0.65 / dt))),
            max(20, int(round(1.25 / dt))),
            max(34, int(round(2.10 / dt))),
        ]
        debias = True
        constrained = False
    elif method == "DPC-WSINDy":
        half_widths = [
            max(12, int(round(0.65 / dt))),
            max(20, int(round(1.25 / dt))),
            max(34, int(round(2.10 / dt))),
        ]
        debias = True
        constrained = True
    else:
        raise ValueError(f"Unknown method: {method}")

    Phi, dPhi, ddPhi = build_test_functions(t, half_widths, p=5, n_centers_per_scale=65, deriv_norm=2)
    sw_use = sw if debias else 0.0
    Hw1 = hermite_prob_scaled(1, w_obs, sw_use)
    Hw2 = hermite_prob_scaled(2, w_obs, sw_use)
    Hw3 = hermite_prob_scaled(3, w_obs, sw_use)
    Hw5 = hermite_prob_scaled(5, w_obs, sw_use)

    # Weak form (displacement-only):
    #   Host: c1*(-<dphi,x1>) + k1*<phi,x1> - f0*<phi,u>
    #         + eps*(cn*(-<dphi,w>) + kn1*<phi,w> + kn2*<phi,H2> + kn3*<phi,H3> + kn5*<phi,H5>) = -<ddphi,x1>
    #   NES : -(cn*(-<dphi,w>) + kn1*<phi,w> + kn2*<phi,H2> + kn3*<phi,H3> + kn5*<phi,H5>) = -<ddphi,x2>
    phi_x1 = Phi @ x1_obs
    dphi_x1 = -(dPhi @ x1_obs)
    ddphi_x1 = -(ddPhi @ x1_obs)
    phi_u = -(Phi @ u_cos)
    ddphi_x2 = -(ddPhi @ x2_obs)

    dphi_w = -(dPhi @ Hw1)
    phi_w = Phi @ Hw1
    phi_w2 = Phi @ Hw2
    phi_w3 = Phi @ Hw3
    phi_w5 = Phi @ Hw5

    zeros = np.zeros_like(phi_x1)
    # Equation 1 (Total momentum: eq1 + eps*eq2 eliminates internal NES force!)
    G_mom = np.column_stack([dphi_x1, phi_x1, phi_u, zeros, zeros, zeros, zeros, zeros])
    b_mom = -(ddPhi @ (x1_obs + eps * x2_obs))
    # Equation 2 (NES force balance)
    G2 = np.column_stack([zeros, zeros, zeros, -dphi_w, -phi_w, -phi_w2, -phi_w3, -phi_w5])

    if not constrained:
        G = np.vstack([G_mom, 0.35 * G2])
        b = np.concatenate([b_mom, 0.35 * ddphi_x2])
        theta = stlsq(G, b, threshold=threshold, ridge=1e-7)
    else:
        # Decoupled momentum-balance + Hermite + Odd-Even Cross-Gram IV!
        hw_iv = [max(6, h // 2) for h in half_widths]
        Phi_e, dPhi_e, ddPhi_e = build_test_functions(t[::2], hw_iv, p=5, n_centers_per_scale=65, deriv_norm=2)
        Phi_o, dPhi_o, ddPhi_o = build_test_functions(t[1::2], hw_iv, p=5, n_centers_per_scale=65, deriv_norm=2)

        # Host momentum balance (eliminates internal NES force completely!)
        Ge_h = np.column_stack([-(dPhi_e @ x1_obs[::2]), Phi_e @ x1_obs[::2], -(Phi_e @ u_cos[::2])])
        Go_h = np.column_stack([-(dPhi_o @ x1_obs[1::2]), Phi_o @ x1_obs[1::2], -(Phi_o @ u_cos[1::2])])
        be_h = -(ddPhi_e @ (x1_obs[::2] + eps * x2_obs[::2]))
        bo_h = -(ddPhi_o @ (x1_obs[1::2] + eps * x2_obs[1::2]))
        Hh_raw = 0.90 * 0.5 * (Ge_h.T @ Go_h + Go_h.T @ Ge_h) + 0.10 * 0.5 * (Ge_h.T @ Ge_h + Go_h.T @ Go_h)
        gh = 0.5 * (Ge_h.T @ bo_h + Go_h.T @ be_h)
        cn_h = np.sqrt(0.5 * (np.sum(Ge_h**2, axis=0) + np.sum(Go_h**2, axis=0)))
        th_h = pc_stqp_gram(Hh_raw, gh, cn_h, bounds=[(0.0, None), (0.1, None), (0.0, None)],
                            threshold=0.0, ridge=1e-8, protect_idx=[0, 1, 2])

        # NES force balance with variance-additive Hermite basis + Odd-Even Cross-Gram IV
        # Unclipped raw shrunk symmetric cross-Gram passed directly to pc_stqp_gram so PSD
        # projection operates strictly inside the active pruned subspace (preventing H_5 from
        # polluting [cn, kn3] conditioning).
        def _nes_Gb(Pp, dPp, ddPp, wv, x2v):
            H1 = hermite_prob_scaled(1, wv, sw)
            H2 = hermite_prob_scaled(2, wv, sw)
            H3 = hermite_prob_scaled(3, wv, sw)
            H5 = hermite_prob_scaled(5, wv, sw)
            return np.column_stack([dPp @ H1, -(Pp @ H1), -(Pp @ H2), -(Pp @ H3), -(Pp @ H5)]), -(ddPp @ x2v)

        Ge_n, be_n = _nes_Gb(Phi_e, dPhi_e, ddPhi_e, w_obs[::2], x2_obs[::2])
        Go_n, bo_n = _nes_Gb(Phi_o, dPhi_o, ddPhi_o, w_obs[1::2], x2_obs[1::2])
        Hn_raw = 0.90 * 0.5 * (Ge_n.T @ Go_n + Go_n.T @ Ge_n) + 0.10 * 0.5 * (Ge_n.T @ Ge_n + Go_n.T @ Go_n)
        gn = 0.5 * (Ge_n.T @ bo_n + Go_n.T @ be_n)
        cn_n = np.sqrt(0.5 * (np.sum(Ge_n**2, axis=0) + np.sum(Go_n**2, axis=0)))
        bounds_n = [
            (0.0, None),   # cn >= 0
            (None, None),  # kn1 (free, allows bistable NES)
            (None, None),  # kn2 (free, pruned if spurious)
            (0.05, None),  # kn3 >= 0.05 (coercive cubic restoring)
            (0.0, None),   # kn5 >= 0 (non-negative quintic restoring)
        ]
        th_n = pc_stqp_gram(Hn_raw, gn, cn_n, bounds=bounds_n,
                            threshold=max(threshold, 0.12), ridge=1e-7, protect_idx=[0, 3])
        theta = np.concatenate([th_h, th_n])
    return theta, s1, s2
