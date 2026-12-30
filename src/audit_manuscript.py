"""Automated manuscript consistency and LaTeX structure auditor.

Checks:
  1. Abstract word count (150-250 words) and zero \\cite commands inside abstract.
  2. Keywords count (4-6 keywords).
  3. Balanced braces and \\begin{env}/\\end{env} pairs in main.tex.
  4. Bidirectional consistency of \\cite{...} vs references.bib entries.
  5. Every \\ref{...}/\\eqref{...} resolves to a defined \\label{...}.
  6. Every \\includegraphics target exists on disk (.pdf and .png).
  7. Mandatory Manuscript Declarations subheadings present.
"""

from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS_DIR = os.path.join(ROOT, "manuscript")
TEX_PATH = os.path.join(MS_DIR, "main.tex")
BIB_PATH = os.path.join(MS_DIR, "references.bib")


def strip_comments(tex: str) -> str:
    lines = []
    for line in tex.splitlines():
        out = []
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            out.append(line[i])
            i += 1
        lines.append("".join(out))
    return "\n".join(lines)


def extract_brace_arg(tex: str, cmd: str) -> str | None:
    m = re.search(rf"\\{cmd}\s*\{{", tex)
    if not m:
        return None
    i = m.end()
    depth = 1
    while i < len(tex) and depth > 0:
        if tex[i] == "{" and tex[i - 1] != "\\":
            depth += 1
        elif tex[i] == "}" and tex[i - 1] != "\\":
            depth -= 1
        i += 1
    return tex[m.end() : i - 1]


def main() -> None:
    errors: list[str] = []
    warnings: list[str] = []

    with open(TEX_PATH, encoding="utf-8") as f:
        raw_tex = f.read()
    with open(BIB_PATH, encoding="utf-8") as f:
        raw_bib = f.read()

    tex = strip_comments(raw_tex)

    # 1. Abstract check
    abstract = extract_brace_arg(tex, "abstract")
    if not abstract:
        errors.append("Missing \\abstract{...}.")
    else:
        abs_words = len(re.findall(r"[A-Za-z0-9\-']+", abstract))
        print(f"[INFO] Abstract word count: {abs_words} (target: 150-250)")
        if not (150 <= abs_words <= 250):
            errors.append(f"Abstract word count {abs_words} outside 150-250.")
        if "\\cite" in abstract:
            errors.append("Abstract must not contain \\cite commands.")

    # 2. Keywords check
    kw = extract_brace_arg(tex, "keywords")
    if not kw:
        errors.append("Missing \\keywords{...}.")
    else:
        kws = [k.strip() for k in kw.split(",") if k.strip()]
        print(f"[INFO] Keywords count: {len(kws)} -> {kws}")
        if not (4 <= len(kws) <= 6):
            errors.append(f"Keywords count {len(kws)} outside 4-6.")

    # 3. Brace & environment pairing
    depth = 0
    for i, ch in enumerate(tex):
        if ch == "{" and (i == 0 or tex[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or tex[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                errors.append(f"Unmatched '}}' near char {i}.")
                break
    if depth != 0:
        errors.append(f"Unbalanced braces: net depth = {depth}.")

    envs = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, name = m.group(1), m.group(2)
        if kind == "begin":
            envs.append(name)
        else:
            if not envs or envs[-1] != name:
                errors.append(f"Mismatched \\end{{{name}}} (stack top: {envs[-1] if envs else 'EMPTY'}).")
            else:
                envs.pop()
    if envs:
        errors.append(f"Unclosed LaTeX environments: {envs}")

    # 4. Citations vs BibTeX
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", raw_bib))
    cite_keys = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            if k.strip():
                cite_keys.add(k.strip())
    missing_bib = sorted(cite_keys - bib_keys)
    unused_bib = sorted(bib_keys - cite_keys)
    print(f"[INFO] BibTeX entries: {len(bib_keys)} | Cited keys: {len(cite_keys)}")
    if missing_bib:
        errors.append(f"Citations missing from .bib: {missing_bib}")
    if unused_bib:
        warnings.append(f"Unused .bib entries (harmless or can be cited): {unused_bib}")

    # 5. Labels vs Refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set()
    for m in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", tex):
        refs.add(m.group(1).strip())
    missing_labels = sorted(refs - labels)
    print(f"[INFO] Labels: {len(labels)} | Refs/Eqrefs: {len(refs)}")
    if missing_labels:
        errors.append(f"Undefined \\ref/\\eqref targets: {missing_labels}")

    # 6. Figures existence
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    print(f"[INFO] Included graphics: {len(figs)} -> {figs}")
    for fg in figs:
        base = os.path.join(MS_DIR, fg)
        exists_exact = os.path.exists(base)
        exists_pdf = os.path.exists(base + ".pdf")
        exists_png = os.path.exists(base + ".png")
        if not (exists_exact or exists_pdf or exists_png):
            errors.append(f"Missing graphic file: {fg}")

    # 7. Declarations check
    required_decl = [
        "Funding",
        "Competing interests",
        "Ethics approval",
        "Consent for publication",
        "Data availability",
        "Code availability",
        "Use of artificial intelligence",
    ]
    for rd in required_decl:
        if rd.lower() not in tex.lower():
            errors.append(f"Missing Declarations heading: {rd}")

    # 8. Supplementary Material checks (braces, envs, refs, graphics)
    supp_path = os.path.join(MS_DIR, "supplementary.tex")
    if os.path.exists(supp_path):
        with open(supp_path, encoding="utf-8") as f:
            supp_tex = strip_comments(f.read())
        sd = 0
        for i, ch in enumerate(supp_tex):
            if ch == "{" and (i == 0 or supp_tex[i - 1] != "\\"):
                sd += 1
            elif ch == "}" and (i == 0 or supp_tex[i - 1] != "\\"):
                sd -= 1
                if sd < 0:
                    errors.append(f"Supplementary unmatched '}}' near char {i}.")
                    break
        if sd != 0:
            errors.append(f"Supplementary unbalanced braces: net depth = {sd}.")
        s_envs = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", supp_tex):
            kind, name = m.group(1), m.group(2)
            if kind == "begin":
                s_envs.append(name)
            else:
                if not s_envs or s_envs[-1] != name:
                    errors.append(f"Supplementary mismatched \\end{{{name}}}.")
                else:
                    s_envs.pop()
        if s_envs:
            errors.append(f"Supplementary unclosed envs: {s_envs}")
        s_labels = set(re.findall(r"\\label\{([^}]+)\}", supp_tex))
        s_refs = set(m.group(1).strip() for m in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", supp_tex))
        s_missing = sorted(s_refs - s_labels)
        if s_missing:
            errors.append(f"Supplementary undefined refs: {s_missing}")
        s_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", supp_tex)
        print(f"[INFO] Supplementary labels: {len(s_labels)} | refs: {len(s_refs)} | graphics: {len(s_figs)} -> {s_figs}")
        for fg in s_figs:
            base = os.path.join(MS_DIR, fg)
            if not (os.path.exists(base) or os.path.exists(base + ".pdf") or os.path.exists(base + ".png")):
                errors.append(f"Missing supplementary graphic: {fg}")

    # 9. Print summary
    print(f"[INFO] Approximate manuscript body word count: {len(re.findall(r'[A-Za-z]+', tex))}")
    for w in warnings:
        print(f"[WARN] {w}")
    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        sys.exit(1)

    print("[PASS] All manuscript & supplementary audits passed!")


if __name__ == "__main__":
    main()
