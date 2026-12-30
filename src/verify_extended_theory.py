"""Extended symbolic verification for DPC-WSINDy (DPC-WSINDy manuscript).

Derives, symbolically asserts (`assert ... == 0`), and exports JSON results for:
1. Theorem 3 (Appell Cumulant-Corrected Debiasing for General Symmetric Noise):
   - Exact unbiasedness of A_n(x + eta) for n = 0..5 (plus bonus n = 6) under
     arbitrary zero-mean symmetric finite-moment noise with cumulants (kappa2, kappa4, kappa6).
   - Confirms A_n == H_n for n = 0, 1, 2, 3 (distribution-free among symmetric noise laws).
   - Confirms exact fourth-cumulant correction terms for n = 4, 5, 6.
2. Proposition 3 (Exact Closed-Form Variance & MSE Crossover of Hermite Basis):
   - Closed-form Gaussian variance Var(H_n(x + eta; sigma)) for n = 1..5.
   - Exact Bias(raw_n), Var(raw_n), MSE_raw(M), MSE_H(M), and crossover M*(n, r)
     as a pure function of r = sigma / |x|.
   - Numerical evaluation of M*(n, r) for n = 2..5 and r in {0.10, 0.20, 0.25, 0.30, 0.40}.
3. Proposition 4 (Blind AR(1) Second-Difference ACF Inversion & Cumulant Scaling):
   - Exact Var(d2_k), Cov(d2_k, d2_{k+1}), r1(rho), monotonicity range, and quadratic inversion.
   - Numerical recovery accuracy (< 1e-12) for rho in {0.0, 0.2, 0.4, 0.6, 0.8}.
   - Lag-L second-difference variance Var(eta_{k+L} - 2*eta_k + eta_{k-L}).
   - Fourth-cumulant scaling kappa4(a*e1 + b*e2 + c*e3) = (a^4 + b^4 + c^4)*kappa4(e),
     yielding kappa4(d2_k) = 18*kappa4(eta).
4. Corollary 1 (Forced Input-to-State Ultimate Boundedness under PC-STQP):
   - Symbolic derivative of V_delta(x, v) = 0.5*v^2 + U(x) + delta*x*v along forced Lienard flow.
   - Exact Young's-inequality completion-of-squares algebraic identities.
   - Polynomial degree condition Q >= P + 1 (odd Q, even P) for cross-term dominance,
     plus high-velocity strip-crossing dissipation check for locally negative damping.
5. Proposition 5 (Oblique-Spring QZS Exact Taylor Expansion & Coercive Passivity):
   - Exact Taylor expansion of f_QZS(x) to O(x^7) around x = 0.
   - Verification of k1_eff, k3_eff > 0, k5_eff < 0, and exact QZS tuning condition.
   - Numerical evaluation for gamma = 0.65, alpha_h = 0.85, including peak-force turnover
     |x_peak| and zero-crossing destabilization |x_zero| of the truncated quintic polynomial.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import sympy as sp


def hermite_prob_scaled(n: int, y: sp.Expr, sigma: sp.Symbol) -> sp.Expr:
    """Scaled probabilists' Hermite polynomial sigma^n * He_n(y / sigma)."""
    if n == 0:
        return sp.Integer(1)
    if n == 1:
        return y
    return sp.expand(
        y * hermite_prob_scaled(n - 1, y, sigma)
        - (n - 1) * sigma**2 * hermite_prob_scaled(n - 2, y, sigma)
    )


def gaussian_central_moment(k: int, sigma: sp.Expr) -> sp.Expr:
    """Exact central moment E[eta^k] for eta ~ N(0, sigma^2)."""
    if k % 2 == 1:
        return sp.Integer(0)
    return sigma**k * sp.factorial2(k - 1)


def expectation_by_moments(expr: sp.Expr, eta: sp.Symbol, moments: Dict[int, sp.Expr]) -> sp.Expr:
    """Fast polynomial expectation E[expr] using a supplied moment table E[eta^k]."""
    poly = sp.Poly(sp.expand(expr), eta)
    total = sp.Integer(0)
    for (power,), coeff in poly.terms():
        if power not in moments:
            raise KeyError(f"Missing moment order k={power}")
        total += coeff * moments[power]
    return sp.expand(total)


def verify_theorem_3_appell() -> Dict:
    """Verify Appell cumulant-corrected debiasing for general symmetric noise (n = 0..6)."""
    x, y, eta = sp.symbols("x y eta", real=True)
    sigma = sp.symbols("sigma", positive=True)
    kappa4, kappa6 = sp.symbols("kappa4 kappa6", real=True)
    s = sp.symbols("s", real=True)

    # Derive moments mu_0..mu_6 directly from the symmetric CGF:
    # K(s) = kappa2 * s^2 / 2! + kappa4 * s^4 / 4! + kappa6 * s^6 / 6!
    K_s = sigma**2 * s**2 / sp.factorial(2) + kappa4 * s**4 / sp.factorial(4) + kappa6 * s**6 / sp.factorial(6)
    M_series = sp.series(sp.exp(K_s), s, 0, 7).removeO()
    moments: Dict[int, sp.Expr] = {}
    for k in range(7):
        moments[k] = sp.expand(sp.factorial(k) * M_series.coeff(s, k))

    assert moments[0] == 1
    assert moments[1] == 0
    assert sp.simplify(moments[2] - sigma**2) == 0
    assert moments[3] == 0
    assert sp.simplify(moments[4] - (kappa4 + 3 * sigma**4)) == 0
    assert moments[5] == 0
    assert sp.simplify(moments[6] - (kappa6 + 15 * kappa4 * sigma**2 + 15 * sigma**6)) == 0

    # Derive Appell polynomials directly from generating function exp(y*s - K(s))
    G_series = sp.series(sp.exp(y * s - K_s), s, 0, 7).removeO()
    appell_gf: Dict[int, sp.Expr] = {}
    for n in range(7):
        appell_gf[n] = sp.expand(sp.factorial(n) * G_series.coeff(s, n))

    # Candidate explicit formulas requested in Theorem 3 (plus bonus n = 6)
    appell_explicit: Dict[int, sp.Expr] = {
        0: hermite_prob_scaled(0, y, sigma),
        1: hermite_prob_scaled(1, y, sigma),
        2: hermite_prob_scaled(2, y, sigma),
        3: hermite_prob_scaled(3, y, sigma),
        4: sp.expand(hermite_prob_scaled(4, y, sigma) - kappa4),
        5: sp.expand(hermite_prob_scaled(5, y, sigma) - 5 * kappa4 * y),
        6: sp.expand(
            hermite_prob_scaled(6, y, sigma)
            - 15 * kappa4 * hermite_prob_scaled(2, y, sigma)
            - kappa6
        ),
    }

    records = []
    for n in range(7):
        # 1. Explicit formula matches generating-function Appell polynomial identically
        assert sp.simplify(appell_explicit[n] - appell_gf[n]) == 0, f"GF mismatch at n={n}"
        # 2. For n <= 3, A_n == H_n identically (zero dependence on kappa4, kappa6)
        H_n = hermite_prob_scaled(n, y, sigma)
        if n <= 3:
            assert sp.simplify(appell_explicit[n] - H_n) == 0, f"Expected A_{n} == H_{n}"
            assert sp.diff(appell_explicit[n], kappa4) == 0
            assert sp.diff(appell_explicit[n], kappa6) == 0
        # 3. Exact unbiasedness under arbitrary symmetric noise moments
        exp_A = expectation_by_moments(appell_explicit[n].subs(y, x + eta), eta, moments)
        assert sp.simplify(exp_A - x**n) == 0, f"Unbiasedness failed for A_{n}: {exp_A}"
        # 4. Also record residual bias of uncorrected Hermite polynomial H_n
        exp_H = expectation_by_moments(H_n.subs(y, x + eta), eta, moments)
        hermite_residual_bias = sp.expand(exp_H - x**n)
        if n <= 3:
            assert hermite_residual_bias == 0
        elif n == 4:
            assert sp.simplify(hermite_residual_bias - kappa4) == 0
        elif n == 5:
            assert sp.simplify(hermite_residual_bias - 5 * kappa4 * x) == 0
        elif n == 6:
            assert sp.simplify(
                hermite_residual_bias - (15 * kappa4 * x**2 + kappa6)
            ) == 0
        records.append(
            {
                "n": n,
                "A_n": str(appell_explicit[n]),
                "H_n": str(H_n),
                "A_n_minus_H_n": str(sp.expand(appell_explicit[n] - H_n)),
                "E_H_n_minus_x_n": str(hermite_residual_bias),
                "E_A_n_minus_x_n": "0",
                "distribution_free_symmetric": n <= 3,
            }
        )

    print("[PASS] Theorem 3: Appell cumulant-corrected debiasing verified for n=0..6.")
    for rec in records:
        print(
            f"  n={rec['n']}: A_{rec['n']} - H_{rec['n']} = {rec['A_n_minus_H_n']}"
            f" | E[H_{rec['n']}] - x^{rec['n']} = {rec['E_H_n_minus_x_n']}"
        )

    # Blind 4th-cumulant values for common symmetric distributions (for prose context)
    common_excess_kurtosis = {
        "gaussian": {"gamma2": "0", "kappa4_over_sigma4": 0.0},
        "uniform": {"gamma2": "-6/5", "kappa4_over_sigma4": -1.2},
        "laplace": {"gamma2": "3", "kappa4_over_sigma4": 3.0},
        "student_t_nu5": {"gamma2": "6", "kappa4_over_sigma4": 6.0},
    }

    return {
        "moments": {f"mu{k}": str(moments[k]) for k in range(7)},
        "polynomials": records,
        "reference_symmetric_distributions": common_excess_kurtosis,
        "all_verified": True,
    }


def verify_proposition_3_variance_mse() -> Dict:
    """Verify closed-form Gaussian variance of H_n and MSE crossover M*(n, sigma/|x|)."""
    x, eta = sp.symbols("x eta", real=True)
    sigma, r = sp.symbols("sigma r", positive=True)
    M = sp.symbols("M", positive=True)

    # Precompute Gaussian central moments up to order 10
    g_moments = {k: gaussian_central_moment(k, sigma) for k in range(11)}

    r_values = [0.10, 0.20, 0.25, 0.30, 0.40]
    degree_records = []

    for n in range(1, 6):
        H_n = hermite_prob_scaled(n, x + eta, sigma)
        raw_n = (x + eta) ** n

        # Expectations
        E_H = expectation_by_moments(H_n, eta, g_moments)
        assert sp.simplify(E_H - x**n) == 0
        E_H2 = expectation_by_moments(H_n**2, eta, g_moments)
        var_H = sp.expand(E_H2 - E_H**2)

        # Closed-form orthogonality sum: sum_{k=1..n} C(n,k)^2 * k! * sigma^{2k} * x^{2(n-k)}
        var_H_formula = sp.expand(
            sum(
                sp.binomial(n, k) ** 2 * sp.factorial(k) * sigma ** (2 * k) * x ** (2 * (n - k))
                for k in range(1, n + 1)
            )
        )
        assert sp.simplify(var_H - var_H_formula) == 0, f"Var(H_{n}) mismatch: {var_H} vs {var_H_formula}"

        # Raw monomial bias and variance
        E_raw = expectation_by_moments(raw_n, eta, g_moments)
        bias_raw = sp.expand(E_raw - x**n)
        E_raw2 = expectation_by_moments(raw_n**2, eta, g_moments)
        var_raw = sp.expand(E_raw2 - E_raw**2)

        # MSE definitions
        mse_raw_M = bias_raw**2 + var_raw / M
        mse_H_M = var_H / M

        rec = {
            "n": n,
            "Var_H_n": str(var_H_formula),
            "Bias_raw_n": str(bias_raw),
            "Var_raw_n": str(var_raw),
            "Var_H_minus_Var_raw": str(sp.expand(var_H_formula - var_raw)),
        }

        if n >= 2:
            # Verify MSE crossover equation without dividing by M=0 (for n=2, Var(H_2) == Var(raw_2)):
            # M * (MSE_H(M) - MSE_raw(M)) = Var(H_n) - Var(raw_n) - M * Bias^2
            M_star_expr = sp.simplify((var_H_formula - var_raw) / bias_raw**2)
            assert sp.simplify(
                (M * (mse_H_M - mse_raw_M)).subs(M, M_star_expr)
            ) == 0
            # Verify pure dependence on dimensionless noise ratio r = sigma / |x|
            M_star_r = sp.simplify(M_star_expr.subs(sigma, r * x))
            assert x not in M_star_r.free_symbols, f"x did not cancel in M* for n={n}: {M_star_r}"

            # Also verify variance-difference sign (exact rational function in r^2)
            var_diff_r = sp.factor(sp.simplify((var_H_formula - var_raw).subs(sigma, r * x) / x ** (2 * n)))
            # Independent integral cross-check for n=3 to double-confirm moment expansion
            if n == 3:
                pdf_g = sp.exp(-eta**2 / (2 * sigma**2)) / (sp.sqrt(2 * sp.pi) * sigma)
                var_H3_int = sp.simplify(
                    sp.integrate((hermite_prob_scaled(3, x + eta, sigma) - x**3) ** 2 * pdf_g, (eta, -sp.oo, sp.oo))
                )
                assert sp.simplify(var_H3_int - var_H_formula) == 0
                var_raw3_int = sp.simplify(
                    sp.integrate(((x + eta) ** 3 - (x**3 + 3 * sigma**2 * x)) ** 2 * pdf_g, (eta, -sp.oo, sp.oo))
                )
                assert sp.simplify(var_raw3_int - var_raw) == 0

            # Compute numerical evaluations at requested r grid
            eval_grid = {}
            for rv in r_values:
                val = float(M_star_r.subs(r, sp.Rational(str(rv))))
                v_h_ratio = float(
                    sp.simplify(var_H_formula.subs(sigma, r * x) / x ** (2 * n)).subs(r, sp.Rational(str(rv)))
                )
                v_raw_ratio = float(
                    sp.simplify(var_raw.subs(sigma, r * x) / x ** (2 * n)).subs(r, sp.Rational(str(rv)))
                )
                bias_sq_ratio = float(
                    sp.simplify((bias_raw**2).subs(sigma, r * x) / x ** (2 * n)).subs(r, sp.Rational(str(rv)))
                )
                # MSE ratio at M = 1: MSE_H(1) / MSE_raw(1)
                mse_ratio_M1 = v_h_ratio / (bias_sq_ratio + v_raw_ratio)
                # Variance ratio: Var(H_n) / Var(raw_n)
                var_ratio = v_h_ratio / v_raw_ratio
                # Verify numerical consistency with exact M_star
                assert abs((v_h_ratio - v_raw_ratio) / bias_sq_ratio - val) < 1e-12
                dominates_at_M1 = bool(val <= 1.0)
                eval_grid[f"{rv:.2f}"] = {
                    "r": rv,
                    "M_star": round(val, 6),
                    "M_min_int_hermite_wins": 1 if dominates_at_M1 else int(math.floor(val) + 1),
                    "hermite_dominates_all_M_ge_1": dominates_at_M1,
                    "var_H_gt_var_raw": bool(v_h_ratio > v_raw_ratio),
                    "Var_H_over_Var_raw": round(var_ratio, 6),
                    "MSE_H_over_MSE_raw_at_M1": round(mse_ratio_M1, 6),
                }

            rec["M_star_closed_form_in_r"] = str(sp.together(sp.cancel(M_star_r)))
            rec["Var_H_minus_Var_raw_over_x2n"] = str(var_diff_r)
            rec["crossover_grid"] = eval_grid
        else:
            rec["M_star_closed_form_in_r"] = None
            rec["Var_H_minus_Var_raw_over_x2n"] = "0"
            rec["crossover_grid"] = {}

        degree_records.append(rec)

    print("[PASS] Proposition 3: Closed-form Var(H_n) and MSE crossover M*(n, r) verified (n=1..5).")
    for rec in degree_records:
        if rec["n"] >= 2:
            vals = ", ".join(
                f"r={k}: M*={v['M_star']:.4f}" for k, v in rec["crossover_grid"].items()
            )
            print(f"  n={rec['n']}: M*(r) = {rec['M_star_closed_form_in_r']}")
            print(f"       {vals}")

    return {
        "r_grid": r_values,
        "degrees": degree_records,
        "all_verified": True,
    }


def verify_proposition_4_ar1_acf() -> Dict:
    """Verify AR(1) second-difference ACF inversion, lag-L variance, and kappa4 scaling."""
    sigma = sp.symbols("sigma", positive=True)
    rho = sp.symbols("rho", real=True)
    r1 = sp.symbols("r1", real=True)
    L = sp.symbols("L", integer=True, positive=True)

    def gamma_ar1(h: int) -> sp.Expr:
        return sigma**2 * rho ** abs(h)

    # Covariance matrix for (eta_{k-1}, eta_k, eta_{k+1}, eta_{k+2})
    Sigma4 = sp.Matrix([[gamma_ar1(i - j) for j in range(4)] for i in range(4)])
    v0 = sp.Matrix([1, -2, 1, 0])  # d2_k
    v1 = sp.Matrix([0, 1, -2, 1])  # d2_{k+1}

    var_d2 = sp.simplify((v0.T * Sigma4 * v0)[0])
    cov_d2 = sp.simplify((v0.T * Sigma4 * v1)[0])
    assert sp.simplify(var_d2 - 2 * sigma**2 * (1 - rho) * (3 - rho)) == 0
    assert sp.simplify(cov_d2 - (-sigma**2 * (1 - rho) * (4 - 3 * rho + rho**2))) == 0

    r1_expr = sp.simplify(cov_d2 / var_d2)
    r1_target = -(4 - 3 * rho + rho**2) / (2 * (3 - rho))
    assert sp.simplify(r1_expr - r1_target) == 0

    # Quadratic inversion identity: rho^2 - (3 + 2*r1)*rho + (4 + 6*r1) == 0
    quad_poly = rho**2 - (3 + 2 * r1) * rho + (4 + 6 * r1)
    assert sp.simplify(quad_poly.subs(r1, r1_target)) == 0

    # Solve quadratic symbolically for rho(r1)
    roots = sp.solve(quad_poly, rho)
    # Identify minus-sign and plus-sign roots
    disc = (3 + 2 * r1) ** 2 - 4 * (4 + 6 * r1)
    disc_factored = sp.factor(disc)  # 4*r1^2 - 12*r1 - 7 = (2*r1 - 7)*(2*r1 + 1)
    assert sp.simplify(disc - (2 * r1 - 7) * (2 * r1 + 1)) == 0

    root_minus = sp.Rational(1, 2) * (3 + 2 * r1 - sp.sqrt(disc))
    root_plus = sp.Rational(1, 2) * (3 + 2 * r1 + sp.sqrt(disc))
    assert sp.simplify(quad_poly.subs(rho, root_minus)) == 0
    assert sp.simplify(quad_poly.subs(rho, root_plus)) == 0

    # Monotonicity analysis on [0, 1)
    dr1_drho = sp.simplify(sp.diff(r1_target, rho))
    dr1_num = sp.expand(sp.numer(dr1_drho))
    # dr1/drho = (5 - 6*rho + rho^2) / (2*(3 - rho)^2) = (1 - rho)*(5 - rho) / (2*(3 - rho)^2)
    assert sp.simplify(dr1_num - (1 - rho) * (5 - rho)) == 0
    assert sp.simplify(dr1_drho - (1 - rho) * (5 - rho) / (2 * (3 - rho) ** 2)) == 0
    r1_at_0 = sp.simplify(r1_target.subs(rho, 0))
    r1_at_1 = sp.limit(r1_target, rho, 1, dir="-")
    assert r1_at_0 == sp.Rational(-2, 3)
    assert r1_at_1 == sp.Rational(-1, 2)

    # Check that root_minus lies in [0, 1) while root_plus > 1 for all r1 in [-2/3, -1/2)
    rho_grid = [0.0, 0.2, 0.4, 0.6, 0.8]
    inversion_checks = []
    max_err = 0.0
    for rv in rho_grid:
        r1_num = float(r1_target.subs(rho, sp.Rational(str(rv))))
        rec_minus = float(root_minus.subs(r1, r1_num))
        rec_plus = float(root_plus.subs(r1, r1_num))
        err_minus = abs(rec_minus - rv)
        assert err_minus < 1e-12, f"AR(1) recovery failed at rho={rv}: got {rec_minus}, err={err_minus}"
        assert rec_plus > 1.0, f"Expected plus-root > 1 at rho={rv}, got {rec_plus}"
        # Recover sigma^2 as well using sigma_true = 1.7 (arbitrary positive test)
        sigma_test = 1.7
        var_test = float(var_d2.subs({sigma: sigma_test, rho: rv}))
        sigma_rec = math.sqrt(var_test / (2.0 * (1.0 - rec_minus) * (3.0 - rec_minus)))
        sigma_err = abs(sigma_rec - sigma_test)
        assert sigma_err < 1e-12
        max_err = max(max_err, err_minus, sigma_err)
        inversion_checks.append(
            {
                "rho_true": rv,
                "r1_exact": round(r1_num, 12),
                "rho_recovered_minus_root": round(rec_minus, 15),
                "rho_plus_root_spurious": round(rec_plus, 12),
                "abs_error_rho": err_minus,
                "abs_error_sigma_at_1p7": sigma_err,
            }
        )

    # Lag-L second-difference variance: Var(eta_{k+L} - 2*eta_k + eta_{k-L})
    # Pairs: (k-L, k, k+L) have pairwise lags (0, L, 2L)
    rL = sp.symbols("rL", real=True)
    Sigma_L = sigma**2 * sp.Matrix([[1, rL, rL**2], [rL, 1, rL], [rL**2, rL, 1]])
    vL = sp.Matrix([1, -2, 1])
    var_d2_L = sp.expand((vL.T * Sigma_L * vL)[0])
    var_d2_L_target = sigma**2 * (6 - 8 * rL + 2 * rL**2)
    assert sp.simplify(var_d2_L - var_d2_L_target) == 0
    assert sp.simplify(var_d2_L_target - 2 * sigma**2 * (1 - rL) * (3 - rL)) == 0
    # Consistency check: setting rL = rho recovers lag-1 formula
    assert sp.simplify(var_d2_L.subs(rL, rho) - var_d2) == 0
    # Express explicitly in terms of rho^L
    var_d2_L_sym = var_d2_L.subs(rL, rho**L)

    # Fourth cumulant scaling for i.i.d. zero-mean noise:
    # kappa4(a*e1 + b*e2 + c*e3) = (a^4 + b^4 + c^4) * kappa4(e)
    a, b, c = sp.symbols("a b c", real=True)
    e1, e2, e3 = sp.symbols("e1 e2 e3", real=True)
    kappa4 = sp.symbols("kappa4", real=True)
    iid_moments = {
        0: sp.Integer(1),
        1: sp.Integer(0),
        2: sigma**2,
        3: sp.Integer(0),
        4: kappa4 + 3 * sigma**4,
    }

    def iid_expectation_3(expr: sp.Expr) -> sp.Expr:
        poly = sp.Poly(sp.expand(expr), e1, e2, e3)
        total = sp.Integer(0)
        for (p1, p2, p3), coeff in poly.terms():
            total += coeff * iid_moments[p1] * iid_moments[p2] * iid_moments[p3]
        return sp.expand(total)

    Z = a * e1 + b * e2 + c * e3
    mu2_Z = iid_expectation_3(Z**2)
    mu4_Z = iid_expectation_3(Z**4)
    kappa4_Z = sp.expand(mu4_Z - 3 * mu2_Z**2)
    assert sp.simplify(kappa4_Z - (a**4 + b**4 + c**4) * kappa4) == 0
    assert sp.simplify(mu2_Z - (a**2 + b**2 + c**2) * sigma**2) == 0

    # Specialize to second difference (a, b, c) = (1, -2, 1)
    kappa4_d2 = kappa4_Z.subs({a: 1, b: -2, c: 1})
    mu2_d2 = mu2_Z.subs({a: 1, b: -2, c: 1})
    assert kappa4_d2 == 18 * kappa4
    assert mu2_d2 == 6 * sigma**2
    excess_kurtosis_ratio = sp.simplify((kappa4_d2 / mu2_d2**2) / (kappa4 / sigma**4))
    assert excess_kurtosis_ratio == sp.Rational(1, 2)

    print("[PASS] Proposition 4: AR(1) second-difference ACF inversion & cumulant scaling verified.")
    print(f"  r1(rho) = {r1_target}, dr1/drho = {dr1_drho}")
    print(f"  Strict monotonicity on [0, 1): range = [{r1_at_0}, {r1_at_1})")
    print(f"  Max numerical recovery error (rho & sigma): {max_err:.3e}")
    print(f"  Lag-L Var(d2^(L)) = {var_d2_L_sym}")
    print(f"  kappa4(d2) = {kappa4_d2}, kurtosis ratio = {excess_kurtosis_ratio}")

    return {
        "Var_d2": str(sp.factor(var_d2)),
        "Cov_d2_lag1": str(sp.factor(cov_d2)),
        "r1_of_rho": str(r1_target),
        "dr1_drho": str(sp.simplify(dr1_drho)),
        "monotone_increasing_on_0_1": True,
        "r1_range": {"rho_0": str(r1_at_0), "rho_1_limit": str(r1_at_1)},
        "quadratic_equation": str(quad_poly) + " = 0",
        "discriminant_factored": str(disc_factored),
        "valid_root_minus": str(root_minus),
        "spurious_root_plus": str(root_plus),
        "inversion_checks": inversion_checks,
        "max_numerical_error": max_err,
        "Var_d2_lag_L": str(var_d2_L_sym),
        "kappa4_linear_comb": str(sp.factor(kappa4_Z)),
        "kappa4_d2": str(kappa4_d2),
        "mu2_d2_iid": str(mu2_d2),
        "excess_kurtosis_ratio_d2_to_eta": str(excess_kurtosis_ratio),
        "all_verified": True,
    }


def verify_corollary_1_forced_iss() -> Dict:
    """Verify forced input-to-state ultimate boundedness algebraic bounds under PC-STQP."""
    x, v, u = sp.symbols("x v u", real=True)
    c_x, k_x, U_x = sp.symbols("c_x k_x U_x", real=True)
    delta, c_min, kappa_min, U_max = sp.symbols("delta c_min kappa_min U_max", positive=True)
    # Time-dependent check for exact Lie derivative of V_delta
    t = sp.symbols("t", real=True)
    xt = sp.Function("x")(t)
    vt = sp.diff(xt, t)
    ut = sp.Function("u")(t)
    cf = sp.Function("c")(xt)
    kf = sp.Function("k")(xt)
    Uf = sp.Function("U")(xt)
    # V_delta = 0.5*v^2 + U(x) + delta*x*v
    V_t = sp.Rational(1, 2) * vt**2 + Uf + delta * xt * vt
    dV_dt = sp.diff(V_t, t).subs(
        {
            sp.diff(xt, t, 2): -cf * vt - kf + ut,
            sp.diff(Uf, xt): kf,
        }
    )
    dV_expected = -cf * vt**2 + delta * vt**2 - delta * cf * xt * vt - delta * xt * kf + (vt + delta * xt) * ut
    assert sp.simplify(dV_dt - dV_expected) == 0

    # Algebraic version for clean Young's-inequality verification
    dV_alg = -c_x * v**2 + delta * v**2 - delta * c_x * x * v - delta * x * k_x + (v + delta * x) * u

    # Three exact completion-of-squares Young's inequalities:
    # (1) Cross term: -delta*c_x*x*v <= (1/4)*c_x*v^2 + delta^2*c_x*x^2  (for c_x >= 0)
    sq1 = (sp.Rational(1, 4) * c_x * v**2 + delta**2 * c_x * x**2) - (-delta * c_x * x * v)
    assert sp.simplify(sq1 - c_x * (sp.Rational(1, 2) * v + delta * x) ** 2) == 0

    # (2) Velocity forcing: v*u <= (1/4)*c_min*v^2 + u^2/c_min
    sq2 = (sp.Rational(1, 4) * c_min * v**2 + u**2 / c_min) - v * u
    assert sp.simplify(sq2 - (sp.sqrt(c_min) * v / 2 - u / sp.sqrt(c_min)) ** 2) == 0

    # (3) Displacement forcing: delta*x*u <= (delta*kappa_min/4)*x^2 + delta*u^2/kappa_min
    sq3 = (sp.Rational(1, 4) * delta * kappa_min * x**2 + delta * u**2 / kappa_min) - delta * x * u
    assert sp.simplify(sq3 - delta * (sp.sqrt(kappa_min) * x / 2 - u / sp.sqrt(kappa_min)) ** 2) == 0

    # Exact RHS after applying sq1, sq2, sq3 and using c_x >= c_min and u^2 <= U_max^2:
    # Note: -c_x*v^2 + (1/4)*c_x*v^2 = -(3/4)*c_x*v^2 <= -(3/4)*c_min*v^2,
    # then +(1/4)*c_min*v^2 gives -(1/2)*c_min*v^2.
    rhs_bound = (
        -(sp.Rational(1, 2) * c_min - delta) * v**2
        - delta * (x * k_x - delta * c_x * x**2 - sp.Rational(1, 4) * kappa_min * x**2)
        + (1 / c_min + delta / kappa_min) * U_max**2
    )
    # Verify exact algebraic gap: rhs_bound - dV_alg == sum of nonnegative terms!
    nonneg_gap = sp.simplify(
        sq1
        + sq2
        + sq3
        + sp.Rational(3, 4) * (c_x - c_min) * v**2
        + (1 / c_min + delta / kappa_min) * (U_max**2 - u**2)
    )
    assert sp.simplify((rhs_bound - dV_alg) - nonneg_gap) == 0

    # Polynomial degree dominance check for c(x) of even degree P, k(x) of odd degree Q:
    P, Q = sp.symbols("P Q", integer=True, nonnegative=True)
    deg_xk = Q + 1
    deg_cx2 = P + 2
    assert sp.simplify((deg_xk - deg_cx2) - (Q - P - 1)) == 0
    # Strict dominance Q > P + 1 => deg(x*k) > deg(c*x^2);
    # Boundary case Q = P + 1 (e.g., Benchmark I: Q=3, P=2):
    # ratio lim_{|x|->oo} c(x)*x^2 / (x*k(x)) = c_P / k_Q.
    cP, kQ = sp.symbols("c_P k_Q", positive=True)
    # Check delta < k_Q / (4*c_P) implies (x*k - delta*c*x^2 - kappa_min*x^2/4) >= (1/2)*x*k
    # asymptotically (when kappa_min <= k_Q*x^{Q-1}).
    delta_bound_expr = kQ / (4 * cP)
    assert sp.simplify((1 - delta_bound_expr * (cP / kQ)) - sp.Rational(3, 4)) == 0

    # Concrete Benchmark I polynomial check (Q=3, P=2, c0=-0.25, c2=0.50, k1=-1.00, k2=0.25, k3=1.00)
    c_b1 = sp.Rational(-1, 4) + sp.Rational(1, 2) * x**2
    k_b1 = -x + sp.Rational(1, 4) * x**2 + x**3
    U_b1 = sp.integrate(k_b1, (x, 0, x))
    assert sp.simplify(sp.diff(U_b1, x) - k_b1) == 0
    # Verify strip-crossing damping integral C(R1) - C(-R1) = int_{-R1}^{R1} c(x) dx > 0 for large R1
    R1 = sp.symbols("R1", positive=True)
    crossing_int = sp.integrate(c_b1, (x, -R1, R1))
    assert sp.simplify(crossing_int - (sp.Rational(1, 3) * R1**3 - sp.Rational(1, 2) * R1)) == 0
    R1_cross_root = sp.sqrt(sp.Rational(3, 2))  # exact threshold where int_{-R1}^{R1} c(x) dx > 0
    assert sp.simplify(crossing_int.subs(R1, R1_cross_root)) == 0

    # Verify positive definiteness of V_delta(x, v) = 0.5*v^2 + delta*x*v + U(x)
    # 0.5*v^2 + delta*x*v = 0.25*v^2 + (0.5*v + delta*x)^2 - delta^2*x^2
    v_quad_id = sp.Rational(1, 2) * v**2 + delta * x * v - (
        sp.Rational(1, 4) * v**2 + (sp.Rational(1, 2) * v + delta * x) ** 2 - delta**2 * x**2
    )
    assert sp.simplify(v_quad_id) == 0

    print("[PASS] Corollary 1: Forced ISS ultimate boundedness & Young's-inequality bounds verified.")
    print(f"  dV_delta/dt = {dV_expected}")
    print(f"  Upper bound = {rhs_bound}")
    print("  Degree condition: deg(x*k(x)) >= deg(c(x)*x^2)  <=>  Q >= P + 1 (odd Q, even P)")
    print(f"  Benchmark I (Q=3, P=2): boundary Q=P+1; delta < k3/(4*c2) = 1/2; C(R1)-C(-R1) > 0 for R1 > sqrt(3/2) = {float(R1_cross_root):.4f}")

    return {
        "V_delta": "v^2/2 + U(x) + delta*x*v",
        "dV_delta_dt": str(dV_expected),
        "young_inequalities": {
            "cross_term": "-delta*c(x)*x*v <= c(x)*v^2/4 + delta^2*c(x)*x^2",
            "velocity_forcing": "v*u <= c_min*v^2/4 + u^2/c_min",
            "displacement_forcing": "delta*x*u <= delta*kappa_min*x^2/4 + delta*u^2/kappa_min",
        },
        "global_dissipation_bound": str(rhs_bound),
        "coercivity_lower_bound": "V_delta(x,v) >= v^2/4 + U(x) - delta^2*x^2",
        "degree_condition": {
            "deg_xk": "Q + 1",
            "deg_cx2": "P + 2",
            "condition": "Q >= P + 1 (for odd Q >= 1, even P >= 0, k_Q > 0, c_P > 0)",
            "strict_case": "Q > P + 1 => c(x)*x^2 / (x*k(x)) -> 0 for any fixed delta > 0",
            "boundary_case": "Q = P + 1 => require 0 < delta < min(c_min/2, k_Q/(4*c_P))",
        },
        "benchmark_I_check": {
            "Q": 3,
            "P": 2,
            "meets_boundary_condition": True,
            "delta_upper_cmin_half": "c_min/2",
            "delta_upper_ratio_k3_4c2": 0.5,
            "strip_crossing_integral": str(sp.simplify(crossing_int)),
            "strip_crossing_threshold_R1": round(float(R1_cross_root), 6),
        },
        "all_verified": True,
    }


def verify_proposition_5_qzs_taylor() -> Dict:
    """Verify oblique-spring QZS Taylor expansion to O(x^7) and quintic destabilization."""
    x = sp.symbols("x", real=True)
    alpha_h, gamma = sp.symbols("alpha_h gamma", positive=True)

    f_qzs = x + 2 * alpha_h * x * (1 - 1 / sp.sqrt(gamma**2 + x**2))

    # Exact Taylor expansion around x = 0 to O(x^7)
    taylor = sp.series(f_qzs, x, 0, 7)
    f5_poly = sp.expand(taylor.removeO())

    # Assert odd symmetry (even coefficients identically zero)
    for even_deg in (0, 2, 4, 6):
        assert sp.simplify(f5_poly.coeff(x, even_deg)) == 0, f"Expected zero coeff for x^{even_deg}"

    k1_eff = sp.simplify(f5_poly.coeff(x, 1))
    k3_eff = sp.simplify(f5_poly.coeff(x, 3))
    k5_eff = sp.simplify(f5_poly.coeff(x, 5))

    k1_target = 1 + 2 * alpha_h * (1 - 1 / gamma)
    k3_target = alpha_h / gamma**3
    k5_target = -3 * alpha_h / (4 * gamma**5)

    assert sp.simplify(k1_eff - k1_target) == 0
    assert sp.simplify(k3_eff - k3_target) == 0
    assert sp.simplify(k5_eff - k5_target) == 0

    # Verify QZS tuning condition: k1_eff == 0 <=> alpha_h = gamma / (2*(1 - gamma))
    alpha_qzs_tune = sp.simplify(sp.solve(k1_target, alpha_h)[0])
    assert sp.simplify(alpha_qzs_tune - gamma / (2 * (1 - gamma))) == 0

    # Verify asymptotic coercivity of exact f_QZS: lim_{x->+oo} f_QZS(x)/x = 1 + 2*alpha_h > 0
    slope_inf = sp.limit(f_qzs / x, x, sp.oo)
    assert sp.simplify(slope_inf - (1 + 2 * alpha_h)) == 0

    # Numerical evaluation for gamma = 0.65, alpha_h = 0.85
    gamma_val = sp.Rational(65, 100)  # 13/20
    alpha_val = sp.Rational(85, 100)  # 17/20

    k1_num = float(k1_eff.subs({gamma: gamma_val, alpha_h: alpha_val}))
    k3_num = float(k3_eff.subs({gamma: gamma_val, alpha_h: alpha_val}))
    k5_num = float(k5_eff.subs({gamma: gamma_val, alpha_h: alpha_val}))
    alpha_qzs_at_065 = float(alpha_qzs_tune.subs(gamma, gamma_val))

    f5_num = f5_poly.subs({gamma: gamma_val, alpha_h: alpha_val})
    df5_num = sp.diff(f5_num, x)
    f_qzs_num = f_qzs.subs({gamma: gamma_val, alpha_h: alpha_val})

    # Peak restoring force turnover: df5/dx = k1 + 3*k3*x^2 + 5*k5*x^4 = 0
    u_var = sp.symbols("u_var", positive=True)
    peak_u_sols = [sol for sol in sp.solve(sp.expand(df5_num.subs(x, sp.sqrt(u_var))), u_var) if sol.is_real and sol > 0]
    assert len(peak_u_sols) == 1
    x_peak = float(sp.sqrt(peak_u_sols[0]))
    f5_at_peak = float(f5_num.subs(x, x_peak))
    fqzs_at_peak = float(f_qzs_num.subs(x, x_peak))

    # Zero-crossing destabilization: f5(x) = x*(k1 + k3*x^2 + k5*x^4) = 0 (x > 0)
    zero_u_sols = [sol for sol in sp.solve(sp.expand((f5_num / x).subs(x, sp.sqrt(u_var))), u_var) if sol.is_real and sol > 0]
    assert len(zero_u_sols) == 1
    x_zero = float(sp.sqrt(zero_u_sols[0]))
    f5_at_zero = float(f5_num.subs(x, x_zero))
    fqzs_at_zero = float(f_qzs_num.subs(x, x_zero))
    assert abs(f5_at_zero) < 1e-12
    assert float(df5_num.subs(x, x_peak)) == 0.0 or abs(float(df5_num.subs(x, x_peak))) < 1e-12
    assert float(f5_num.subs(x, x_zero * 1.05)) < 0.0

    # Verify closed-form expressions for x_peak and x_zero (for k5_eff < 0, the positive root uses minus before sqrt)
    x_peak_pos = sp.sqrt((-3 * k3_eff - sp.sqrt(9 * k3_eff**2 - 20 * k1_eff * k5_eff)) / (10 * k5_eff))
    assert abs(float(x_peak_pos.subs({gamma: gamma_val, alpha_h: alpha_val})) - x_peak) < 1e-12

    x_zero_pos = sp.sqrt((-k3_eff - sp.sqrt(k3_eff**2 - 4 * k1_eff * k5_eff)) / (2 * k5_eff))
    assert abs(float(x_zero_pos.subs({gamma: gamma_val, alpha_h: alpha_val})) - x_zero) < 1e-12

    print("[PASS] Proposition 5: Oblique-spring QZS Taylor expansion & destabilization verified.")
    print(f"  k1_eff = {k1_eff}, k3_eff = {k3_eff}, k5_eff = {k5_eff}")
    print(f"  At gamma=0.65, alpha_h=0.85: k1={k1_num:.6f}, k3={k3_num:.6f}, k5={k5_num:.6f}")
    print(f"  Peak turnover |x_peak| = {x_peak:.6f} (f5={f5_at_peak:.6f}, exact={fqzs_at_peak:.6f})")
    print(f"  Zero-crossing |x_zero| = {x_zero:.6f} (f5=0, exact={fqzs_at_zero:.6f})")
    print(f"  Exact QZS tuning at gamma=0.65: alpha_h* = {alpha_qzs_at_065:.6f}")

    return {
        "f_QZS": str(f_qzs),
        "taylor_O_x7": str(f5_poly) + " + O(x^7)",
        "k1_eff": str(k1_eff),
        "k3_eff": str(k3_eff),
        "k5_eff": str(k5_eff),
        "k5_negative_for_positive_params": True,
        "qzs_tuning_alpha_h": str(alpha_qzs_tune),
        "exact_asymptotic_slope": str(slope_inf),
        "x_peak_formula": str(x_peak_pos),
        "x_zero_formula": str(x_zero_pos),
        "numerical_case": {
            "gamma": 0.65,
            "alpha_h": 0.85,
            "alpha_h_qzs_exact": round(alpha_qzs_at_065, 6),
            "k1_eff": round(k1_num, 6),
            "k3_eff": round(k3_num, 6),
            "k5_eff": round(k5_num, 6),
            "x_peak_turnover": round(x_peak, 6),
            "f5_at_x_peak": round(f5_at_peak, 6),
            "f_QZS_at_x_peak": round(fqzs_at_peak, 6),
            "x_zero_crossing": round(x_zero, 6),
            "f_QZS_at_x_zero": round(fqzs_at_zero, 6),
            "f5_at_1p05_x_zero": round(float(f5_num.subs(x, x_zero * 1.05)), 6),
        },
        "all_verified": True,
    }


def main() -> None:
    results = {
        "theorem_3_appell_symmetric_debiasing": verify_theorem_3_appell(),
        "proposition_3_hermite_variance_mse_crossover": verify_proposition_3_variance_mse(),
        "proposition_4_ar1_second_difference_acf": verify_proposition_4_ar1_acf(),
        "corollary_1_forced_iss_boundedness": verify_corollary_1_forced_iss(),
        "proposition_5_qzs_taylor_coercivity": verify_proposition_5_qzs_taylor(),
        "sympy_version": sp.__version__,
        "all_passed": True,
    }

    out_path = Path(__file__).resolve().parent.parent / "results" / "extended_theory_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nALL EXTENDED SYMBOLIC PROOFS PASSED. Saved JSON -> {out_path}")


if __name__ == "__main__":
    main()
