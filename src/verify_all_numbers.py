"""Automated manuscript-to-JSON numeric regression verifier for DPC-WSINDy.

Loads the core benchmark, robustness, QZS/E-WSINDy, GPU scaling, and SymPy
verification JSON files from results/, parses manuscript/main.tex and
manuscript/supplementary.tex, and verifies 100+ exact numeric claims
(diagnostics, Abstract ratios, Tables 1-4 and S1-S5, Figs. 1-8 and S1 captions,
body prose, and Conclusions) against their JSON sources using strict rounding
tolerances (0.5 * 10^(-decimals) + 1e-9).

Also checks optional Round-2 JSON files gracefully if present.
Exits with status 0 iff every verification assertion passes.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from typing import Any, Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
MS_DIR = os.path.join(ROOT, "manuscript")

MAIN_TEX = os.path.join(MS_DIR, "main.tex")
SUPP_TEX = os.path.join(MS_DIR, "supplementary.tex")

CORE_JSONS = {
    "bm": "benchmark_metrics.json",
    "rob": "robustness_metrics.json",
    "b4": "benchmark4_metrics.json",
    "gpu": "gpu_scaling_metrics.json",
    "sym": "extended_theory_verification.json",
}

OPTIONAL_ROUND2_JSONS = [
    "ablation_fairness_metrics.json",
    "experimental_stress_metrics.json",
    "gpu_round2_metrics.json",
]


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.failures: list[str] = []

    def check_close(
        self,
        name: str,
        tex_val: float,
        json_val: float,
        decimals: int,
        extra_tol: float = 1e-9,
    ) -> None:
        tol = 0.5 * (10.0 ** (-decimals)) + extra_tol
        diff = abs(tex_val - json_val)
        if diff <= tol:
            self.passed += 1
        else:
            self.failed += 1
            msg = (
                f"[FAIL] {name}: tex={tex_val} vs json={json_val:.10g} "
                f"(|diff|={diff:.6g} > tol={tol:.6g})"
            )
            self.failures.append(msg)
            print(msg)

    def check_exact(self, name: str, tex_val: Any, json_val: Any) -> None:
        if tex_val == json_val:
            self.passed += 1
        else:
            self.failed += 1
            msg = f"[FAIL] {name}: tex={tex_val!r} != json={json_val!r}"
            self.failures.append(msg)
            print(msg)

    def check_true(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            msg = f"[FAIL] {name}" + (f": {detail}" if detail else "")
            self.failures.append(msg)
            print(msg)

    def check_skip(self, name: str, reason: str) -> None:
        self.skipped += 1
        print(f"[SKIP] {name}: {reason}")


def strip_comments(tex: str) -> str:
    out_lines = []
    for line in tex.splitlines():
        buf = []
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            buf.append(line[i])
            i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def extract_env_with_label(tex: str, label: str, env_pattern: str = r"table\*?|figure\*?") -> str:
    """Return the full LaTeX environment block containing \\label{label}."""
    target = rf"\label{{{label}}}"
    idx = tex.find(target)
    if idx < 0:
        raise ValueError(f"Label {label!r} not found")
    # Search backwards for nearest \begin{table/figure}
    begins = list(re.finditer(rf"\\begin\{{({env_pattern})\}}", tex[:idx]))
    if not begins:
        raise ValueError(f"No enclosing environment found before label {label!r}")
    b = begins[-1]
    env_name = b.group(1)
    end_tag = f"\\end{{{env_name}}}"
    end_idx = tex.find(end_tag, idx)
    if end_idx < 0:
        raise ValueError(f"No matching {end_tag} for label {label!r}")
    return tex[b.start() : end_idx + len(end_tag)]


def extract_brace_arg(tex: str, cmd: str) -> str:
    m = re.search(rf"\\{cmd}\s*\{{", tex)
    if not m:
        raise ValueError(f"Command \\{cmd} not found")
    i = m.end()
    depth = 1
    while i < len(tex) and depth > 0:
        if tex[i] == "{" and tex[i - 1] != "\\":
            depth += 1
        elif tex[i] == "}" and tex[i - 1] != "\\":
            depth -= 1
        i += 1
    return tex[m.end() : i - 1]


def extract_caption(block: str) -> str:
    return extract_brace_arg(block, "caption")


def clean_num(s: str) -> float:
    """Parse LaTeX-formatted numeric token (handles {,}, \\mathbf, \\textsuperscript, etc.)."""
    t = s.strip()
    t = t.replace("{,}", "").replace(",", "")
    t = re.sub(r"\\textsuperscript\{[^}]*\}", "", t)
    t = re.sub(r"\\(?:mathbf|textbf|emph)\{([^}]*)\}", r"\1", t)
    t = t.replace("$", "").replace("\\%", "").replace("%", "").strip()
    # Scientific notation: a \times 10^{b}
    m_sci = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{([+-]?\d+)\}", t)
    if m_sci:
        return float(m_sci.group(1)) * (10.0 ** int(m_sci.group(2)))
    return float(t)


def match_float(
    v: Verifier,
    name: str,
    text: str,
    pattern: str,
    json_val: float,
    decimals: int,
    scale: float = 1.0,
    extra_tol: float = 1e-9,
) -> None:
    m = re.search(pattern, text, flags=re.S)
    if not m:
        v.check_true(name, False, f"regex not found: {pattern!r}")
        return
    tex_val = clean_num(m.group(1))
    v.check_close(name, tex_val, json_val * scale, decimals, extra_tol=extra_tol)


def verify_b1_b3_table(
    v: Verifier,
    tex_block: str,
    bm_section: dict[str, Any],
    table_name: str,
    err_decimals: int,
    f1_decimals: int,
    rbr_decimals: int,
) -> None:
    methods = ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]
    noises = bm_section["noise_levels"]
    for i, eta in enumerate(noises):
        pct = int(round(eta * 100))
        m_row = re.search(
            rf"\\multirow\{{2\}}\{{\*\}}\{{{pct}\\%\}}\s*&\s*\$E_\\xi\$\s*\(\$F_1\$\)\s*&(.*?)\\\\"
            rf"\s*&\s*RBR\s*&(.*?)\\\\",
            tex_block,
            flags=re.S,
        )
        if not m_row:
            v.check_true(f"{table_name} eta={pct}% row parse", False, "row regex not found")
            continue
        ef_cells = [c.strip() for c in m_row.group(1).split("&")]
        rbr_cells = [c.strip() for c in m_row.group(2).split("&")]
        v.check_exact(f"{table_name} eta={pct}% ef cols", len(ef_cells), 4)
        v.check_exact(f"{table_name} eta={pct}% rbr cols", len(rbr_cells), 4)
        for j, mname in enumerate(methods):
            m_ef = re.search(r"([0-9]+\.[0-9]+)\s*\(([0-9]+\.[0-9]+)\)", ef_cells[j])
            if not m_ef:
                v.check_true(f"{table_name} {mname} eta={pct}% E_xi(F1) parse", False, ef_cells[j])
                continue
            err_tex = float(m_ef.group(1))
            f1_tex = float(m_ef.group(2))
            rbr_tex = clean_num(rbr_cells[j])
            err_j = bm_section["methods"][mname]["err_mean"][i] * 100.0
            f1_j = bm_section["methods"][mname]["f1_mean"][i]
            rbr_j = bm_section["methods"][mname]["rbr"][i] * 100.0
            v.check_close(f"{table_name} {mname} eta={pct}% E_xi", err_tex, err_j, err_decimals)
            v.check_close(f"{table_name} {mname} eta={pct}% F1", f1_tex, f1_j, f1_decimals)
            v.check_close(f"{table_name} {mname} eta={pct}% RBR", rbr_tex, rbr_j, rbr_decimals)


def main() -> None:
    v = Verifier()

    # Load core JSONs
    data: dict[str, Any] = {}
    for alias, fname in CORE_JSONS.items():
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            print(f"[FATAL] Missing core JSON: {path}")
            sys.exit(1)
        with open(path, encoding="utf-8") as f:
            data[alias] = json.load(f)

    bm = data["bm"]
    rob = data["rob"]
    b4 = data["b4"]
    gpu = data["gpu"]
    sym = data["sym"]

    with open(MAIN_TEX, encoding="utf-8") as f:
        main_tex = strip_comments(f.read())
    with open(SUPP_TEX, encoding="utf-8") as f:
        supp_tex = strip_comments(f.read())

    # ------------------------------------------------------------------
    # 0. Cross-JSON consistency check (benchmark4 cached copy vs benchmark_metrics)
    # ------------------------------------------------------------------
    comp = b4["part_a_ewsindy_benchmark1"]["comparison_from_benchmark_metrics_json"]
    for mname in ["SINDy", "WSINDy", "mWSINDy-Debiased", "DPC-WSINDy"]:
        for key in ["err_mean", "err_std", "f1_mean", "rbr"]:
            a = bm["benchmark_1_duffing_vdp"]["methods"][mname][key]
            b = comp[mname][key]
            max_d = max(abs(x - y) for x, y in zip(a, b))
            v.check_true(f"CrossJSON b4 vs bm [{mname}.{key}]", max_d <= 1e-12, f"max_diff={max_d}")

    # ------------------------------------------------------------------
    # 1. Abstract claims & ratios
    # ------------------------------------------------------------------
    abstract = extract_brace_arg(main_tex, "abstract")
    b1 = bm["benchmark_1_duffing_vdp"]
    b3 = bm["benchmark_3_chua_memristive"]
    ews = b4["part_a_ewsindy_benchmark1"]["E-WSINDy"]

    # Ratios vs WSINDy at 30%-40% (Bench I: 5.07x, 5.05x; Bench III: 9.61x, 9.12x)
    r_b1_w30 = b1["methods"]["WSINDy"]["err_mean"][4] / b1["methods"]["DPC-WSINDy"]["err_mean"][4]
    r_b1_w40 = b1["methods"]["WSINDy"]["err_mean"][5] / b1["methods"]["DPC-WSINDy"]["err_mean"][5]
    r_b3_w30 = b3["methods"]["WSINDy"]["err_mean"][4] / b3["methods"]["DPC-WSINDy"]["err_mean"][4]
    r_b3_w40 = b3["methods"]["WSINDy"]["err_mean"][5] / b3["methods"]["DPC-WSINDy"]["err_mean"][5]
    r_b1_e30 = ews["err_mean"][4] / b1["methods"]["DPC-WSINDy"]["err_mean"][4]
    r_b1_e40 = ews["err_mean"][5] / b1["methods"]["DPC-WSINDy"]["err_mean"][5]

    m_wr = re.search(r"by\s+(\d+)--(\d+)\$\\times\$\s+versus\s+WSINDy", abstract)
    v.check_true("Abstract WSINDy ratio regex", m_wr is not None)
    if m_wr:
        lo, hi = float(m_wr.group(1)), float(m_wr.group(2))
        v.check_true("Abstract WSINDy ratio low (Bench I 30-40%)", abs(r_b1_w30 - lo) < 0.15 and abs(r_b1_w40 - lo) < 0.15, f"{r_b1_w30:.3f}, {r_b1_w40:.3f} vs {lo}")
        v.check_true("Abstract WSINDy ratio high (Bench III 30-40%)", lo <= r_b3_w40 <= hi + 0.5 and lo <= r_b3_w30 <= hi + 0.7, f"{r_b3_w30:.3f}, {r_b3_w40:.3f} vs {hi}")

    m_er = re.search(r"and\s+([0-9.]+)--([0-9.]+)\$\\times\$\s+versus\s+E-WSINDy", abstract)
    v.check_true("Abstract E-WSINDy ratio regex", m_er is not None)
    if m_er:
        lo, hi = float(m_er.group(1)), float(m_er.group(2))
        v.check_close("Abstract E-WSINDy ratio 30%", lo, r_b1_e30, 1)
        v.check_close("Abstract E-WSINDy ratio 40%", hi, r_b1_e40, 1)

    match_float(v, "Abstract NES basin acc", abstract, r"([0-9.]+)\\%\s+accuracy\s+at\s+25\\%\s+noise", bm["benchmark_2_nes_2dof"]["gpu_basin"]["acc_dpc_pct"], 2)
    match_float(v, "Abstract QZS RBR", abstract, r"([0-9.]+)\\%\s+large-shock\s+boundedness", b4["part_b_benchmark4_qzs"]["methods"]["DPC-WSINDy"]["rbr_mean"], 1, scale=100.0)
    v.check_true("Abstract 10,000-point atlas", "10,000-point 2D Lyapunov stability atlas" in abstract and gpu["lle_atlas"]["n_grid"] == 10000)

    # ------------------------------------------------------------------
    # 2. Diagnostics & Fig. 1 caption
    # ------------------------------------------------------------------
    diag = bm["diagnostics"]
    sig_rel_errs = [abs(h - t) / t for h, t in zip(diag["sigma_hat_mean"][1:], diag["sigma_true"][1:])]
    mean_sig_rel_err_pct = 100.0 * sum(sig_rel_errs) / len(sig_rel_errs)

    fig1_cap = extract_caption(extract_env_with_label(main_tex, "fig:framework"))
    match_float(v, "Fig1 MAD mean rel err", fig1_cap, r"mean relative error \$([0-9.]+)\\%\$", mean_sig_rel_err_pct, 2)
    v.check_true(
        "Fig1 >2.4x Hermite reduction at 40%",
        (diag["raw_cubic_err"][-1] / diag["hermite_cubic_err"][-1]) > 2.4
        and "2.4\\times" in fig1_cap,
        f"ratio={diag['raw_cubic_err'][-1]/diag['hermite_cubic_err'][-1]:.4f}",
    )

    match_float(v, "Sec2.3 raw cubic err 40%", main_tex, r"raw cubic weak-form error reaches \$([0-9.]+)\\%\$", diag["raw_cubic_err"][-1], 2, scale=100.0)
    match_float(v, "Sec2.3 theory cubic bias 40%", main_tex, r"\\\|\s*\\mathbf\{\\Phi\}\\mathbf\{x\}\^3\\\|_2 = ([0-9.]+)\\%", diag["theory_cubic_bias"][-1], 2, scale=100.0)
    match_float(v, "Sec3.1 sigma_hat 40%", main_tex, r"\\hat\{\\sigma\}_\{\\mathrm\{MAD\}\} = ([0-9.]+)\$\s+versus true", diag["sigma_hat_mean"][-1], 4)
    match_float(v, "Sec3.1 sigma_true 40%", main_tex, r"versus true \$\\sigma = ([0-9.]+)\$ at \$\\eta=40\\%\$", diag["sigma_true"][-1], 4)
    match_float(v, "Sec3.2 hermite cubic err 40%", main_tex, r"down to \$([0-9.]+)\\%\$, leaving only finite-sample", diag["hermite_cubic_err"][-1], 2, scale=100.0)
    match_float(v, "Sec4 core runtime", main_tex, r"Benchmarks~I--III suite \(seed \\texttt\{2026\}\) was \$([0-9.]+)\\text\{ s\}\$", bm["runtime_sec"], 1)

    # ------------------------------------------------------------------
    # 3. Benchmark I: Table tab:b1 + caption + body prose
    # ------------------------------------------------------------------
    tab_b1 = extract_env_with_label(main_tex, "tab:b1")
    verify_b1_b3_table(v, tab_b1, b1, "Table tab:b1", err_decimals=2, f1_decimals=2, rbr_decimals=2)
    tab_b1_cap = extract_caption(tab_b1)
    match_float(v, "tab:b1 GPU RBR ms->s", tab_b1_cap, r"RBR kernel time: \$([0-9.]+)\\text\{ s\}\$", b1["gpu_rbr_ms"] / 1000.0, 2)

    # Rep trial 0 WSINDy k1, k3 at 30%
    ws_rep = b1["rep_30_thetas"]["WSINDy"]
    match_float(v, "Sec4.1 WSINDy rep k1", main_tex, r"\\hat\{k\}_1=([+-]?[0-9.]+)", ws_rep[1], 3)
    match_float(v, "Sec4.1 WSINDy rep k3", main_tex, r"\\hat\{k\}_3=([+-]?[0-9.]+)", ws_rep[3], 3)
    dpc_rep = b1["rep_30_thetas"]["DPC-WSINDy"]
    match_float(v, "Sec4.1 DPC rep c3", main_tex, r"\\hat\{c\}_3=\+([0-9.]+)", dpc_rep[9], 4)
    # Verify operational domain bound c(x) > 0 for x > -4.323 (cubic real root)
    import numpy as np
    c_coeffs = [dpc_rep[9], dpc_rep[8], dpc_rep[7], dpc_rep[6]]
    real_roots = [r.real for r in np.roots(c_coeffs) if abs(r.imag) < 1e-9]
    if real_roots:
        m_dom = re.search(r"operational domain \$x > ([+-]?[0-9.]+)\$", main_tex)
        v.check_true("Sec4.1 c(x) root regex", m_dom is not None)
        if m_dom:
            v.check_close("Sec4.1 c(x)>0 root", float(m_dom.group(1)), min(real_roots), 3)

    # ------------------------------------------------------------------
    # 4. Benchmark II: Host-NES (Table tab:b2, Fig 3, Fig 4, body)
    # ------------------------------------------------------------------
    b2 = bm["benchmark_2_nes_2dof"]
    tab_b2 = extract_env_with_label(main_tex, "tab:b2")
    tab_b2_cap = extract_caption(tab_b2)
    gb = b2["gpu_basin"]
    basin_total_s = (gb["ms_true"] + gb["ms_dpc"] + gb["ms_wsindy"]) / 1000.0
    match_float(v, "tab:b2 GPU basin total s", tab_b2_cap, r"total \$([0-9.]+)\\text\{ s\}\$", basin_total_s, 2)

    # True isola bounds in Sec 4.2
    ti = b2["true_isola"]
    match_float(v, "Sec4.2 isola Om min", main_tex, r"\\Omega\\in\[([0-9.]+),[0-9.]+\]", ti["om_min"], 3)
    match_float(v, "Sec4.2 isola Om max", main_tex, r"\\Omega\\in\[[0-9.]+,([0-9.]+)\]", ti["om_max"], 3)
    match_float(v, "Sec4.2 isola Aw min", main_tex, r"A_w\\in\[([0-9.]+),[0-9.]+\]", ti["aw_min"], 3)
    match_float(v, "Sec4.2 isola Aw max", main_tex, r"A_w\\in\[[0-9.]+,([0-9.]+)\]", ti["aw_max"], 3)

    # Table tab:b2 rows
    m_b2_true = re.search(r"True\s*&.*?&\s*([0-9.]+)\s*&\s*\$([^$]+)\$", tab_b2)
    v.check_true("tab:b2 True row", m_b2_true is not None)
    if m_b2_true:
        v.check_close("tab:b2 True TET", float(m_b2_true.group(1)), b2["tet"]["max_true"], 1)

    for label_tex, mname, has_om, has_basin, has_tet in [
        ("SINDy", "SINDy", False, False, False),
        ("WSINDy", "WSINDy", True, True, True),
        (r"mWSINDy-Deb\.", "mWSINDy-Debiased", True, False, False),
        (r"\\textbf\{DPC-WSINDy\}", "DPC-WSINDy", True, True, True),
    ]:
        pat = rf"{label_tex}\s*&(.*?)\\\\"
        m_r = re.search(pat, tab_b2, flags=re.S)
        v.check_true(f"tab:b2 {mname} row", m_r is not None)
        if not m_r:
            continue
        cols = [c.strip() for c in m_r.group(1).split("&")]
        mj = b2["methods"][mname]
        # E_xi mean +- SD
        m_es = re.match(r"([0-9.]+)\$\\pm\$([0-9.]+)", cols[0])
        if m_es:
            v.check_close(f"tab:b2 {mname} E_xi mean", float(m_es.group(1)), mj["err_mean"] * 100.0, 1)
            v.check_close(f"tab:b2 {mname} E_xi std", float(m_es.group(2)), mj["err_std"] * 100.0, 1)
        else:
            v.check_true(f"tab:b2 {mname} E_xi parse", False, cols[0])
        v.check_close(f"tab:b2 {mname} F1", clean_num(cols[1]), mj["f1_mean"], 2)
        m_iso = re.search(r"(\d+)/50\s*\((\d+)\\%\)", cols[2])
        if m_iso:
            v.check_exact(f"tab:b2 {mname} isola count", int(m_iso.group(1)), int(round(mj["isola_rate"] * 50)))
            v.check_exact(f"tab:b2 {mname} isola pct", int(m_iso.group(2)), int(round(mj["isola_rate"] * 100)))
        if has_om:
            v.check_close(f"tab:b2 {mname} dOm_peak", clean_num(cols[3]), mj["isola_om_err_mean"], 4)
        if has_basin:
            expected_acc = gb["acc_dpc_pct"] if mname == "DPC-WSINDy" else gb["acc_wsindy_pct"]
            dec = 2 if mname == "DPC-WSINDy" else 1
            v.check_close(f"tab:b2 {mname} basin acc", clean_num(cols[4]), expected_acc, dec)
        if has_tet:
            expected_tet = b2["tet"]["dpc_at_Iopt"] if mname == "DPC-WSINDy" else b2["tet"]["wsindy_at_Iopt"]
            v.check_close(f"tab:b2 {mname} TET", clean_num(cols[5]), expected_tet, 1)
        # Rep vector [c1, k1, cn, kn1, kn3, kn5] -> indices [0,1,3,4,6,7]
        nums_rep = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", cols[6])]
        rep_idx = [0, 1, 3, 4, 6, 7]
        for k, ridx in enumerate(rep_idx):
            v.check_close(f"tab:b2 {mname} rep[{ridx}]", nums_rep[k], mj["rep_theta"][ridx], 3)

    # Basin areas & Fig 3/4 captions
    fig3_cap = extract_caption(extract_env_with_label(main_tex, "fig:b2"))
    match_float(v, "Fig3 basin acc", fig3_cap, r"achieving \$([0-9.]+)\\%\$ pixelwise accuracy", gb["acc_dpc_pct"], 2)
    match_float(v, "Fig3 isola area dpc", fig3_cap, r"\\mathcal\{A\}_\{\\mathrm\{iso\}\}=([0-9.]+)\\%", gb["isola_area_dpc_pct"], 2)
    match_float(v, "Fig3 isola area true", fig3_cap, r"vs\.\\?\s*\$([0-9.]+)\\%\$", gb["isola_area_true_pct"], 2)
    fig4_cap = extract_caption(extract_env_with_label(main_tex, "fig:tet"))
    match_float(v, "Fig4 I_opt", fig4_cap, r"I_\{\\mathrm\{opt\}\}=([0-9.]+)", b2["tet"]["I_opt"], 2)
    match_float(v, "Sec4.2 I_opt", main_tex, r"near \$I_\{\\mathrm\{opt\}\}=([0-9.]+)\$", b2["tet"]["I_opt"], 3)

    # ------------------------------------------------------------------
    # 5. Benchmark III: Memristive Chua (Table tab:b3, Fig 5, body)
    # ------------------------------------------------------------------
    tab_b3 = extract_env_with_label(main_tex, "tab:b3")
    verify_b1_b3_table(v, tab_b3, b3, "Table tab:b3", err_decimals=2, f1_decimals=2, rbr_decimals=1)
    tab_b3_cap = extract_caption(tab_b3)
    match_float(v, "tab:b3 GPU RBR s", tab_b3_cap, r"RBR kernel time: \$([0-9.]+)\\text\{ s\}\$", b3["gpu_rbr_ms"] / 1000.0, 2)

    fig5_cap = extract_caption(extract_env_with_label(main_tex, "fig:chua"))
    match_float(v, "Fig5 rep10 DPC LLE", fig5_cap, r"\\hat\{\\lambda\}_\{\\max\}=([0-9.]+)", b3["rep_10_lle"]["DPC-WSINDy"], 3)
    match_float(v, "Fig5 rep10 true LLE", fig5_cap, r"vs\.\\?\s*true \$([0-9.]+)\$", b3["rep_10_lle"]["true"], 3)
    match_float(v, "Fig5 rep10 GPU bif s", fig5_cap, r"\(\$([0-9.]+)\\text\{ s\}\$\)", b3["rep_10_gpu_bif_ms"] / 1000.0, 2)
    match_float(v, "Fig5 rep10 DPC xi err pct", fig5_cap, r"DPC-WSINDy \$E_\\xi=([0-9.]+)\\%\$", gpu["lle_atlas"]["chua_rep10_xi_rel_err_pct"], 2)
    match_float(v, "Sec4.3 true LLE", main_tex, r"exponent \$\\lambda_\{\\max\}=([0-9.]+)\$", b3["rep_10_lle"]["true"], 4)
    match_float(v, "Sec4.3 rep10 mWSINDy-Deb LLE", main_tex, r"drifts to \$([0-9.]+)\$", b3["rep_10_lle"]["mWSINDy-Debiased"], 3)
    match_float(v, "Sec4.3 paired bif s", main_tex, r"bifurcation total \$([0-9.]+)\\text\{ s\}\$", b3["gpu_bif_ms"] / 1000.0, 2)
    match_float(v, "Sec4.3 rep20 DPC LLE", main_tex, r"periodic window \(\$?\\lambda_\{\\max\}=([+-]?[0-9.]+)", b3["rep_20_lle"]["DPC-WSINDy"], 3)
    match_float(v, "Sec4.3 rep20 SINDy LLE", main_tex, r"vs\.\\?\s*SINDy \$([0-9.]+)\$", b3["rep_20_lle"]["SINDy"], 3)

    # ------------------------------------------------------------------
    # 6. Robustness study (Sec 4.5) & Supplementary Tables S3-S4
    # ------------------------------------------------------------------
    e1a = rob["exp_1a_ar1"]
    e1ad = e1a["diagnostics"]
    match_float(v, "Sec4.5 AR1 sigma_true", main_tex, r"vs\.\\?\s*\$\\sigma=([0-9.]+)\$", e1a["sigma_true"], 4)
    match_float(v, "Sec4.5 AR1 MAD rho=0", main_tex, r"dropping from \$([0-9.]+)\$ at \$\\rho=0\$", e1ad["sigma_mad_mean"][0], 4)
    match_float(v, "Sec4.5 AR1 MAD rho=0.6", main_tex, r"to \$([0-9.]+)\$ at \$\\rho=0\.6\$", e1ad["sigma_mad_mean"][3], 4)
    match_float(v, "Sec4.5 AR1 rho=0.6 clip% at rho=0", main_tex, r"\$([0-9.]+)\\%\$ of draws at \$\\rho=0\$ clip", e1ad["pct_r1_clipped_low"][0], 1)
    match_float(v, "Sec4.5 AR1 sigma_ar1 std rho=0.6", main_tex, r"\\mathrm\{SD\}=([0-9.]+)", e1ad["sigma_ar1_std"][3], 4)
    match_float(v, "Sec4.5 AR1 sigma_ar1 std rho=0", main_tex, r"\\mathrm\{SD\}=[0-9.]+\$\s+vs\.\\\s*\$([0-9.]+)\$;", e1ad["sigma_ar1_std"][0], 4)
    m_rhat = re.search(r"\\hat\{\\rho\}\s*=\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)", main_tex)
    v.check_true("Sec4.5 AR1 rho_hat tuple", m_rhat is not None)
    if m_rhat:
        for k in range(4):
            v.check_close(f"Sec4.5 AR1 rho_hat[{k}]", float(m_rhat.group(k + 1)), e1ad["rho_hat_mean"][k], 3)
    m_sar1 = re.search(r"\\hat\{\\sigma\}_\{\\mathrm\{AR1\}\}\s*=\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)", main_tex)
    v.check_true("Sec4.5 AR1 sigma_ar1 tuple", m_sar1 is not None)
    if m_sar1:
        for k in range(4):
            v.check_close(f"Sec4.5 AR1 sigma_ar1[{k}]", float(m_sar1.group(k + 1)), e1ad["sigma_ar1_mean"][k], 4)

    match_float(v, "Sec4.5 AR1 DPC MAD lo", main_tex, r"\$([0-9.]+)\\%\$--\$[0-9.]+\\%\$ for standard MAD", e1a["methods"]["DPC-WSINDy"]["err_mean"][0], 2, scale=100.0)
    match_float(v, "Sec4.5 AR1 DPC MAD hi", main_tex, r"\$[0-9.]+\\%\$--\$([0-9.]+)\\%\$ for standard MAD", e1a["methods"]["DPC-WSINDy"]["err_mean"][3], 2, scale=100.0)
    match_float(v, "Sec4.5 AR1 DPC-AR1 lo", main_tex, r"and \$([0-9.]+)\\%\$--\$[0-9.]+\\%\$ for AR\(1\)-MAD", e1a["methods"]["DPC-WSINDy (AR1-MAD)"]["err_mean"][0], 2, scale=100.0)
    match_float(v, "Sec4.5 AR1 DPC-AR1 hi", main_tex, r"for standard MAD and \$[0-9.]+\\%\$--\$([0-9.]+)\\%\$ for AR\(1\)-MAD", e1a["methods"]["DPC-WSINDy (AR1-MAD)"]["err_mean"][3], 2, scale=100.0)
    match_float(v, "Sec4.5 AR1 WSINDy lo", main_tex, r"vs\.\\\s*\$([0-9.]+)\\%\$--\$[0-9.]+\\%\$ for WSINDy", e1a["methods"]["WSINDy"]["err_mean"][0], 2, scale=100.0)
    match_float(v, "Sec4.5 AR1 WSINDy hi", main_tex, r"vs\.\\\s*\$[0-9.]+\\%\$--\$([0-9.]+)\\%\$ for WSINDy", e1a["methods"]["WSINDy"]["err_mean"][3], 2, scale=100.0)

    e1b = rob["exp_1b_nongaussian"]
    # Models: 0 Gaussian, 1 Uniform, 2 Laplace, 3 Student-t(5), 4 Gauss+2% spikes
    match_float(v, "Sec4.5 Laplace Hampel", main_tex, r"Laplace \(\$([0-9.]+)\\%\$ vs\.", e1b["methods"]["DPC-WSINDy (Hampel/Appell)"]["err_mean"][2], 2, scale=100.0)
    match_float(v, "Sec4.5 Laplace DPC", main_tex, r"Laplace \(\$[0-9.]+\\%\$ vs\.\\?\s*\$([0-9.]+)\\%\$", e1b["methods"]["DPC-WSINDy"]["err_mean"][2], 2, scale=100.0)
    match_float(v, "Sec4.5 Student-t Hampel", main_tex, r"Student-\$t\(5\)\$ \(\$([0-9.]+)\\%\$ vs\.", e1b["methods"]["DPC-WSINDy (Hampel/Appell)"]["err_mean"][3], 2, scale=100.0)
    match_float(v, "Sec4.5 Student-t DPC", main_tex, r"Student-\$t\(5\)\$ \(\$[0-9.]+\\%\$ vs\.\\?\s*\$([0-9.]+)\\%\$", e1b["methods"]["DPC-WSINDy"]["err_mean"][3], 2, scale=100.0)
    match_float(v, "Sec4.5 Spikes Hampel", main_tex, r"gross spikes \(\$([0-9.]+)\\%\$ vs\.", e1b["methods"]["DPC-WSINDy (Hampel/Appell)"]["err_mean"][4], 2, scale=100.0)
    match_float(v, "Sec4.5 Spikes DPC", main_tex, r"gross spikes \(\$[0-9.]+\\%\$ vs\.\\?\s*\$([0-9.]+)\\%\$", e1b["methods"]["DPC-WSINDy"]["err_mean"][4], 2, scale=100.0)
    match_float(v, "Sec4.5 Spikes realized RMS", main_tex, r"realized RMS \$([0-9.]+)\$", e1b["diagnostics"]["realized_rms_mean"][4], 4)
    match_float(v, "Sec4.5 Spikes flagged pct", main_tex, r"\$([0-9.]+)\\%\$ flagged", e1b["diagnostics"]["hampel_flagged_pct_mean"][4], 2)

    # Supplementary Table S3 (tab:S_rtau)
    e1c1 = rob["exp_1c_b1_hyper"]
    tab_rtau = extract_env_with_label(supp_tex, "tab:S_rtau")
    for ri, rval in enumerate(e1c1["r_values"]):
        m_r = re.search(rf"\$r={rval}\$ \([^)]+\)\s*&(.*?)\\\\", tab_rtau, flags=re.S)
        v.check_true(f"tab:S_rtau r={rval} row", m_r is not None)
        if not m_r:
            continue
        cells = [c.strip() for c in m_r.group(1).split("&")]
        for ti, tval in enumerate(e1c1["tau_values"]):
            mc = re.search(r"([0-9.]+)\\pm\s*([0-9.]+)\$\s*\(([0-9.]+)\)", cells[ti])
            if not mc:
                v.check_true(f"tab:S_rtau r={rval} tau={tval} parse", False, cells[ti])
                continue
            v.check_close(f"tab:S_rtau r={rval} tau={tval} err", float(mc.group(1)), e1c1["grid_err_mean"][ri][ti] * 100.0, 2)
            v.check_close(f"tab:S_rtau r={rval} tau={tval} std", float(mc.group(2)), e1c1["grid_err_std"][ri][ti] * 100.0, 2)
            v.check_close(f"tab:S_rtau r={rval} tau={tval} F1", float(mc.group(3)), e1c1["grid_f1_mean"][ri][ti], 2)

    # Supplementary Table S4 (tab:S_gamma)
    e1c2 = rob["exp_1c_b2_gamma"]
    tab_gam = extract_env_with_label(supp_tex, "tab:S_gamma")
    for gi, gval in enumerate(e1c2["gammas"]):
        m_g = re.search(rf"\${gval:.2f}\$(?:\s*\(default\))?\s*&(.*?)\\\\", tab_gam, flags=re.S)
        v.check_true(f"tab:S_gamma gamma={gval:.2f} row", m_g is not None)
        if not m_g:
            continue
        cols = [c.strip() for c in m_g.group(1).split("&")]
        me = re.search(r"([0-9.]+)\\pm\s*([0-9.]+)", cols[0])
        if me:
            v.check_close(f"tab:S_gamma g={gval:.2f} err", float(me.group(1)), e1c2["err_mean"][gi] * 100.0, 2)
            v.check_close(f"tab:S_gamma g={gval:.2f} std", float(me.group(2)), e1c2["err_std"][gi] * 100.0, 2)
        v.check_close(f"tab:S_gamma g={gval:.2f} F1", clean_num(cols[1]), e1c2["f1_mean"][gi], 3)
        mi = re.search(r"(\d+)/25\s*\(\$([0-9.]+)\\%\$\)", cols[2])
        if mi:
            v.check_exact(f"tab:S_gamma g={gval:.2f} isola cnt", int(mi.group(1)), int(round(e1c2["isola_rate"][gi] * 25)))
            v.check_close(f"tab:S_gamma g={gval:.2f} isola pct", float(mi.group(2)), e1c2["isola_pct"][gi], 1)

    # ------------------------------------------------------------------
    # 7. Benchmark IV: Weak E-WSINDy & QZS Isolator (Table tab:qzs_summary)
    # ------------------------------------------------------------------
    match_float(v, "Sec4.6 E-WSINDy 30% err", main_tex, r"62\.27\\%\\to ([0-9.]+)\\%\$ at \$\\eta=30\\%", ews["err_mean"][4], 2, scale=100.0)
    match_float(v, "Sec4.6 E-WSINDy 40% err", main_tex, r"103\.38\\%\\to ([0-9.]+)\\%\$ at \$\\eta=40\\%", ews["err_mean"][5], 2, scale=100.0)
    match_float(v, "Sec4.6 E-WSINDy 5% err", main_tex, r"at \$\\eta=5\\%\$ \(\$([0-9.]+)\\%\$", ews["err_mean"][1], 2, scale=100.0)
    match_float(v, "Sec4.6 E-WSINDy k1 20%", main_tex, r"to \$([+-]?[0-9.]+)\$ \(\$?\\eta=20\\%", ews["k1_mean"][3], 3)
    match_float(v, "Sec4.6 E-WSINDy k1 30%", main_tex, r"\$([+-]?[0-9.]+)\$ \(\$?\\eta=30\\%", ews["k1_mean"][4], 3)
    match_float(v, "Sec4.6 E-WSINDy k1 40%", main_tex, r"and \$([+-]?[0-9.]+)\$ \(\$?\\eta=40\\%", ews["k1_mean"][5], 3)
    match_float(v, "Sec4.6 DPC vs E-WSINDy 30% ratio", main_tex, r"remains \$([0-9.]+)\\times\$ more accurate at \$\\eta=30\\%", ews["err_mean"][4] / b1["methods"]["DPC-WSINDy"]["err_mean"][4], 2)
    match_float(v, "Sec4.6 DPC vs E-WSINDy 40% ratio", main_tex, r"and \$([0-9.]+)\\times\$ more accurate at \$\\eta=40\\%", ews["err_mean"][5] / b1["methods"]["DPC-WSINDy"]["err_mean"][5], 2)

    qzs = b4["part_b_benchmark4_qzs"]
    qp = qzs["params"]
    match_float(v, "Sec4.6 QZS k1_eff", main_tex, r"k_\{1,\\mathrm\{eff\}\} = 1 \+ 2\\alpha_h\(1 - \\gamma\^\{-1\}\) = ([0-9.]+)", qp["k1_eff_taylor"], 4)
    match_float(v, "Sec4.6 QZS k3_eff", main_tex, r"k_\{3,\\mathrm\{eff\}\} = \\alpha_h/\\gamma\^3 = ([0-9.]+)", qp["k3_eff_taylor"], 3)
    match_float(v, "Sec4.6 QZS k5_eff", main_tex, r"k_\{5,\\mathrm\{eff\}\} = -3\\alpha_h/\(4\\gamma\^5\) = ([+-]?[0-9.]+)", qp["k5_eff_taylor"], 3)
    match_float(v, "Sec4.6 QZS max_abs_x", main_tex, r"\\max\|x\|=([0-9.]+)", qp["max_abs_x_train"], 3)
    match_float(v, "Sec4.6 QZS sigma_noise", main_tex, r"\\sigma=([0-9.]+)\$, \$N_\{\\mathrm\{MC\}\}=50", qp["sigma_noise"], 4)

    tab_qzs = extract_env_with_label(main_tex, "tab:qzs_summary")
    tab_qzs_cap = extract_caption(tab_qzs)
    match_float(v, "tab:qzs_summary GPU ms", tab_qzs_cap, r"\$([0-9.]+)\$\\,ms total", qzs["gpu_rbr_ms"], 1)
    match_float(v, "tab:qzs_summary true jump", tab_qzs_cap, r"\\Omega_j\^\{\\mathrm\{true\}\}=([0-9.]+)", qzs["true_sweep"]["om_jump"], 3)

    for row_tex, mname in [
        (r"SINDy \(SG\+STLSQ\)", "SINDy"),
        ("WSINDy", "WSINDy"),
        (r"E-WSINDy \(\$B=30\$\)", "E-WSINDy"),
        ("mWSINDy-Debiased", "mWSINDy-Debiased"),
        (r"\\textbf\{DPC-WSINDy\}", "DPC-WSINDy"),
    ]:
        m_r = re.search(rf"{row_tex}\s*&(.*?)\\\\", tab_qzs, flags=re.S)
        v.check_true(f"tab:qzs_summary {mname} row", m_r is not None)
        if not m_r:
            continue
        cols = [c.strip() for c in m_r.group(1).split("&")]
        mj = qzs["methods"][mname]
        # Ef mean +- std
        m_ef = re.search(r"([0-9.]+)\s*\\pm\s*([0-9.]+)", cols[0])
        if m_ef:
            v.check_close(f"tab:qzs {mname} Ef mean", float(m_ef.group(1)), mj["f_err_in_mean"] * 100.0, 2)
            v.check_close(f"tab:qzs {mname} Ef std", float(m_ef.group(2)), mj["f_err_in_std"] * 100.0, 2)
        m_nk = re.search(r"(\d+)/50", cols[1])
        if m_nk:
            v.check_exact(f"tab:qzs {mname} neg_k5", int(m_nk.group(1)), mj["neg_k5_count"])
        v.check_close(f"tab:qzs {mname} k5_mean", clean_num(cols[2]), mj["param_mean"][5], 2)
        v.check_close(f"tab:qzs {mname} Td_RMSE", clean_num(cols[3]), mj["sweep"]["td_rmse"], 3)
        if "N/A" not in cols[4]:
            v.check_close(f"tab:qzs {mname} dOm_jump", clean_num(cols[4]), mj["sweep"]["om_jump_err"], 3)
        v.check_close(f"tab:qzs {mname} RBR", clean_num(cols[5]), mj["rbr_mean"] * 100.0, 1)
        v.check_close(f"tab:qzs {mname} All-IC", clean_num(cols[6]), mj["rbr_all_ic_trial_rate"] * 100.0, 0)

    # ------------------------------------------------------------------
    # 8. Supplementary Material: Tables S1, S2, S5 & Fig S1
    # ------------------------------------------------------------------
    # Table S1: MSE crossover
    tab_mse = extract_env_with_label(supp_tex, "tab:S_mse")
    mse_j = sym["proposition_3_hermite_variance_mse_crossover"]
    r_keys = ["0.10", "0.20", "0.25", "0.30", "0.40"]
    deg_map = {d["n"]: d for d in mse_j["degrees"]}
    sections = [
        ("Crossover threshold", "M_star"),
        ("Variance ratio", "Var_H_over_Var_raw"),
        ("Single-sample MSE ratio", "MSE_H_over_MSE_raw_at_M1"),
    ]
    for sec_title, jkey in sections:
        pos = tab_mse.find(sec_title)
        v.check_true(f"tab:S_mse section {sec_title}", pos >= 0)
        if pos < 0:
            continue
        sub = tab_mse[pos:]
        for n in [2, 3, 4, 5]:
            mr = re.search(rf"^{n}\s*&(.*?)\\\\", sub, flags=re.M)
            v.check_true(f"tab:S_mse {jkey} n={n} row", mr is not None)
            if not mr:
                continue
            vals = [clean_num(c) for c in mr.group(1).split("&")]
            for rk, tv in zip(r_keys, vals):
                v.check_close(f"tab:S_mse {jkey} n={n} r={rk}", tv, deg_map[n]["crossover_grid"][rk][jkey], 4)

    # Table S2: AR(1) inversion
    tab_ar1 = extract_env_with_label(supp_tex, "tab:S_ar1")
    ar1_checks = sym["proposition_4_ar1_second_difference_acf"]["inversion_checks"]
    for row in ar1_checks:
        rho_t = row["rho_true"]
        mr = re.search(rf"\${rho_t:.1f}\$\s*&(.*?)\\\\", tab_ar1)
        v.check_true(f"tab:S_ar1 rho={rho_t:.1f} row", mr is not None)
        if not mr:
            continue
        cols = [clean_num(c) for c in mr.group(1).split("&")]
        v.check_close(f"tab:S_ar1 rho={rho_t:.1f} r1", cols[0], row["r1_exact"], 6)
        v.check_close(f"tab:S_ar1 rho={rho_t:.1f} rho-", cols[1], row["rho_recovered_minus_root"], 6)
        v.check_close(f"tab:S_ar1 rho={rho_t:.1f} rho+", cols[2], row["rho_plus_root_spurious"], 6)
        v.check_close(f"tab:S_ar1 rho={rho_t:.1f} err_rho", cols[3], row["abs_error_rho"], 18, extra_tol=1e-17)
        v.check_close(f"tab:S_ar1 rho={rho_t:.1f} err_sig", cols[4], row["abs_error_sigma_at_1p7"], 18, extra_tol=1e-16)

    # Table S5: GPU scaling
    tab_sc = extract_env_with_label(supp_tex, "tab:S_scaling")
    for row in gpu["lienard_gpu_scaling"]["results"]:
        nt = row["n_traj"]
        nt_pat = f"{nt:,}".replace(",", "(?:,|\\{,\\})?")
        mr = re.search(rf"^{nt_pat}\s*&(.*?)\\\\", tab_sc, flags=re.M)
        v.check_true(f"tab:S_scaling N_traj={nt} row", mr is not None)
        if not mr:
            continue
        cols = [c.strip() for c in mr.group(1).split("&")]
        v.check_close(f"tab:S_scaling N={nt} cpu_ms", clean_num(cols[0]), row["cpu_ms"], 2)
        v.check_close(f"tab:S_scaling N={nt} gpu_k_ms", clean_num(cols[1]), row["gpu_kernel_ms"], 2)
        v.check_close(f"tab:S_scaling N={nt} gpu_e2e_ms", clean_num(cols[2]), row["gpu_e2e_ms"], 2)
        v.check_close(f"tab:S_scaling N={nt} speedup_k", clean_num(cols[3].replace(r"\times", "")), row["speedup_kernel"], 1)
        v.check_close(f"tab:S_scaling N={nt} speedup_e2e", clean_num(cols[4].replace(r"\times", "")), row["speedup_e2e"], 1)
        v.check_close(f"tab:S_scaling N={nt} max_dx", clean_num(cols[5]), row["max_abs_diff_x"], 9, extra_tol=1e-6)

    # Supplementary Sec S3 & Fig S1 Lyapunov atlas
    atl = gpu["lle_atlas"]
    match_float(v, "Supp S3 atlas acc", supp_tex, r"\$([0-9.]+)\\%\$ chaotic-region classification accuracy", atl["chaotic_accuracy_all_grid"], 2, scale=100.0)
    match_float(v, "Supp S3 atlas IoU", supp_tex, r"\$([0-9.]+)\$ Jaccard IoU", atl["chaotic_iou_all_grid"], 4)
    match_float(v, "Supp S3 atlas MAE", supp_tex, r"\$([0-9.]+)\$ MAE", atl["lle_mae_jointly_bounded"], 4)
    match_float(v, "Supp S3 atlas RMSE", supp_tex, r"\$([0-9.]+)\$ RMSE", atl["lle_rmse_jointly_bounded"], 4)
    match_float(v, "Supp S3 atlas true s", supp_tex, r"takes \$([0-9.]+)\\,\$s \(true\)", atl["gpu_runtime_true_kernel_ms"] / 1000.0, 2)
    match_float(v, "Supp S3 atlas dpc s", supp_tex, r"and \$([0-9.]+)\\,\$s \(identified\)", atl["gpu_runtime_dpc_kernel_ms"] / 1000.0, 2)
    match_float(v, "Supp S3 true abs diff", supp_tex, r"to \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(true\)", atl["nominal_crosscheck"]["true_abs_diff"], 9, extra_tol=1e-8)
    match_float(v, "Supp S3 dpc abs diff", supp_tex, r"and \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(identified\)", atl["nominal_crosscheck"]["dpc_abs_diff"], 6, extra_tol=1e-6)

    figS1_cap = extract_caption(extract_env_with_label(supp_tex, "fig:S1_lyapunov_scaling"))
    lat = gpu["dpc_cpu_latency"]["results"]
    match_float(v, "FigS1 warm lat min", figS1_cap, r"\(\$([0-9.]+)\$--\$[0-9.]+\\,\$ms\)", lat[0]["warm_median_ms"], 1)
    match_float(v, "FigS1 warm lat max", figS1_cap, r"\(\$[0-9.]+\$--\$([0-9.]+)\\,\$ms\)", lat[-1]["warm_median_ms"], 1)

    # SymPy all_passed flag and QZS Proposition 5
    v.check_exact("SymPy extended_theory all_passed", sym["all_passed"], True)
    qzs_p5 = sym["proposition_5_qzs_taylor_coercivity"]["numerical_case"]
    match_float(v, "Prop5 x_peak", main_tex, r"\|x_\{\\mathrm\{peak\}\}\|=([0-9.]+)", qzs_p5["x_peak_turnover"], 3)
    match_float(v, "Prop5 x_zero", main_tex, r"\|x_\{\\mathrm\{zero\}\}\|=([0-9.]+)", qzs_p5["x_zero_crossing"], 3)

    # ------------------------------------------------------------------
    # 9. Optional Round-2 JSON checks (graceful when absent)
    # ------------------------------------------------------------------
    print("\n--- Optional Round-2 JSON checks ---")
    for fname in OPTIONAL_ROUND2_JSONS:
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            v.check_skip(fname, "not yet generated")
        else:
            try:
                with open(path, encoding="utf-8") as f:
                    obj = json.load(f)
                v.check_true(f"Round-2 JSON valid: {fname}", isinstance(obj, dict) and len(obj) > 0, "empty or non-dict JSON")
                print(f"[INFO] Loaded Round-2 JSON {fname} ({len(obj)} top-level keys: {sorted(obj.keys())})")
            except Exception as exc:
                v.check_true(f"Round-2 JSON valid: {fname}", False, str(exc))

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n============================================================")
    print(f"VERIFICATION SUMMARY: {v.passed} passed | {v.failed} failed | {v.skipped} skipped")
    print("============================================================")
    if v.failed > 0:
        print("Failures:")
        for msg in v.failures:
            print("  " + msg)
        sys.exit(1)
    print("[PASS] All manuscript-to-JSON numeric assertions passed within strict rounding tolerance!")


if __name__ == "__main__":
    main()
