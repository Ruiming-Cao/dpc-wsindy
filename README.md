# DPC-WSINDy: Debiased Passivity-Constrained Multi-Scale Weak-Form Sparse Identification

Reproducible source code, symbolic proofs, FP64 CUDA kernels, benchmark datasets, figure-generation scripts, and complete LaTeX preprint project for:

> **Debiased Passivity-Constrained Multi-Scale Weak-Form Sparse Identification of Nonlinear Oscillators: Preserving Bifurcations, Detached Isolas, and Strange Attractors under Heavy Noise**

## Paper PDF

[![Build preprint PDF](https://github.com/Ruiming-Cao/dpc-wsindy/actions/workflows/build-pdf.yml/badge.svg)](https://github.com/Ruiming-Cao/dpc-wsindy/actions/workflows/build-pdf.yml)

The manuscript and supplementary material are compiled automatically from `manuscript/` by GitHub Actions on every change:

- **Main manuscript:** [main.pdf](https://github.com/Ruiming-Cao/dpc-wsindy/releases/download/preprint-latest/main.pdf)
- **Supplementary material:** [supplementary.pdf](https://github.com/Ruiming-Cao/dpc-wsindy/releases/download/preprint-latest/supplementary.pdf)

## Overview

**DPC-WSINDy** addresses two fundamental failure modes of weak-form sparse regression under heavy measurement noise (10%--40% relative RMS):

1. **Persistent errors-in-variables (EIV) bias** in nonlinear candidate terms evaluated on noisy states, which neither long records nor bootstrap bagging removes.
2. **Loss of global dissipativity** causing long-horizon rollout blow-up, corrupted bifurcations, or destroyed detached resonance curves (isolas).

Key components implemented in this repository:

- **Displacement-only Liénard antiderivative weak form** (`Proposition 1`) identifying nonlinear stiffness and state-dependent damping without velocity sensors or numerical differentiation.
- **Blind noise estimation** via second-difference MAD (`sigma_hat_MAD`), closed-form AR(1) lag-1 ACF inversion (`Proposition 2`), and fourth-cumulant scaling for Appell corrections (`Theorem 2`).
- **Scaled probabilists' Hermite & Appell polynomial debiasing** (`Theorems 1–2`, `Proposition 4`) removing additive EIV bias while strictly reducing variance relative to raw monomials.
- **Variance-additive relative-displacement debiasing** (`Proposition 3`), **interleaved odd--even cross-Gram IV** for strongly collinear cubic NES couplings, and **blind debiased channel standardization** for multi-scale 3D chaotic systems.
- **Passivity-constrained STQP (PC-STQP)** (`Theorem 3`, `Corollary 1`) promoting bounded autonomous and forced rollouts.
- **FP64 CUDA 12.4 verification kernels** for 64-IC rollout boundedness (RBR), 220×220 (48,400-trajectory) NES detached-isola and QZS bistable basins, 600-slice period-doubling bifurcations, 50-trial chaotic LLE/onset ensembles, and 10,000-point 2D Lyapunov stability atlases.

## Repository Structure

```text
dpc-wsindy/
├── .github/workflows/build-pdf.yml      # Cloud LaTeX build & PDF release
├── Makefile                             # End-to-end build, benchmark, figure & CI targets
├── README.md                            # Repository documentation
├── requirements.txt                     # Pinned Python package versions
├── src/
│   ├── dpc_wsindy.py                    # Core DPC-WSINDy solver & basis library
│   ├── verify_symbolic.py               # SymPy proofs (Prop. 1, 3, Thm. 1, HBM)
│   ├── verify_extended_theory.py        # SymPy proofs (Appell n<=6, MSE, AR(1), ISS, QZS)
│   ├── cuda_kernels.cu                  # FP64 CUDA: RBR, 2D NES basin, 600-slice bifurcation
│   ├── cuda_qzs_and_scaling.cu          # FP64 CUDA: 2D Lyapunov atlas & RK4 scaling
│   ├── cuda_round2_verify.cu            # FP64 CUDA: 50-trial LLE/alpha_c & 2D QZS basins
│   ├── gpu_accel.py                     # Python ctypes wrapper for libdpc_cuda.so
│   ├── run_benchmarks.py                # Benchmarks I–III (50 MC trials, seed 2026)
│   ├── add_chua_rep10.py                # Independent eta=10% Chua run (seed 202610)
│   ├── run_robustness_study.py          # AR(1), non-Gaussian/spikes, sensitivity & Fig. 7
│   ├── run_benchmark4_qzs_and_esindy.py # Benchmark IV (QZS) & weak E-WSINDy & Fig. 8
│   ├── run_gpu_scaling.py               # 10,000-pt 2D Lyapunov atlas, scaling & Fig. S1
│   ├── run_ablation_and_fairness.py     # Factorial ablation, matched-tau audit & Fig. S2
│   ├── run_experimental_stress.py       # HBM/t90, sensor stress, clearance & Fig. S3
│   ├── run_gpu_round2.py                # 50-trial Chua LLE/alpha_c, QZS basins & Fig. S4
│   ├── generate_figures.py              # Figures 1–6 generator (PDF & 600 DPI PNG)
│   ├── verify_all_numbers.py            # Automated manuscript-to-JSON regression test
│   └── audit_manuscript.py              # LaTeX structure, BibTeX, label & graphic auditor
├── results/
│   ├── benchmark_metrics.json           # Core Benchmarks I–III & EIV diagnostics
│   ├── robustness_metrics.json          # AR(1), non-Gaussian & sensitivity metrics
│   ├── benchmark4_metrics.json          # Benchmark IV (QZS) & E-WSINDy metrics
│   ├── gpu_scaling_metrics.json         # 2D Lyapunov atlas & CPU/GPU scaling metrics
│   ├── ablation_fairness_metrics.json   # Factorial ablation & matched-threshold audit
│   ├── experimental_stress_metrics.json # HBM/t90, sensor noise/ADC & clearance tests
│   ├── gpu_round2_metrics.json          # 50-trial Chua LLE/alpha_c & 2D QZS basins
│   ├── extended_theory_verification.json # SymPy extended symbolic proof outputs
│   └── *.npz                            # Raw cached arrays for figure regeneration
└── manuscript/
    ├── main.tex                         # Main manuscript (journal-neutral preprint class)
    ├── supplementary.tex                # Supplementary material (proofs, tables, Figs. S1–S4)
    ├── references.bib                   # BibTeX bibliography (40 verified references)
    ├── preprint.cls                     # Generic academic preprint class
    └── figures/                         # Vector PDF (Type 42) & 600 DPI PNG (fig1–8, figS1–S4)
```

## Quickstart Installation

Verified environment: **Python 3.12.3** on Linux (`x86_64`).

```bash
git clone https://github.com/Ruiming-Cao/dpc-wsindy.git
cd dpc-wsindy
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Hardware & CUDA Note

GPU verification kernels were compiled and benchmarked on:
- **GPU:** NVIDIA GeForce RTX 3050 (`sm_86`, 20 SMs, 8,191 MiB VRAM)
- **CUDA Toolkit:** CUDA `12.4` (`nvcc V12.4.99`, FP64 double precision)

> **Note:** `src/gpu_accel.py` optionally preloads WSL2/CUDA runtime libraries when present. On native Linux or different CUDA versions, ensure `libcudart.so` is on `LD_LIBRARY_PATH` and pass `CUDA_ARCH=<arch>` to `make cuda`. Symbolic proofs (`make symbolic`), cached figure regeneration (`make figures`), numeric verification (`make verify`), and LaTeX auditing (`make audit`) require **no GPU**.

## Key Verified Results

All values below are verified programmatically against `results/*.json` by `make verify` (`604 passed | 0 failed`):

| Benchmark / Metric | Baseline | Comparison | **DPC-WSINDy** |
| :--- | :--- | :--- | :--- |
| Cubic EIV weak-form error ($\eta=40\%$) | Raw: `23.73%` (theory `21.44%`) | — | Hermite: **`9.62%`** |
| **Bench. I** Duffing–VdP, $E_\xi$ ($\eta=30\%$) | WSINDy: `62.27%` (RBR `99.41%`) | E-WSINDy: `30.44%` (RBR `100.00%`) | **`12.28%`** (`Strict`: **`9.12%`**, RBR **`100.00%`**) |
| **Bench. I** Duffing–VdP, $E_\xi$ ($\eta=40\%$) | WSINDy: `103.38%` (RBR `98.31%`) | E-WSINDy: `58.50%` (RBR `99.97%`) | **`20.45%`** (`Strict`: **`14.85%`**, RBR **`100.00%`**) |
| **Bench. II** Host–NES isola basin ($\eta=25\%$) | WSINDy: `0.0%` acc. | mWSINDy-Deb.: `6%` isola rate | **`90.71%`** acc. (`62%` isola rate) |
| **Bench. II** Impulsive TET ($I_{\mathrm{opt}}=0.585$) | WSINDy: `789.5%` (runaway) | True: `93.7%` | **`99.8%`** (ringdown $c_1=0.003$: **`95.9%`**) |
| **Bench. III** Memristive Chua, $E_\xi$ ($\eta=10\%$) | WSINDy: `66.66%` (`48%` chaotic) | mWSINDy-Deb.: `2.12%` | **`1.93%`** (**`98%`** chaotic survival) |
| **Bench. III** Memristive Chua, $E_\xi$ ($\eta=20\%$) | WSINDy: `105.42%` (`18%` chaotic) | SINDy: `48.44%` (`26%` chaotic) | **`9.38%`** (**`86%`** chaotic, **`100%`** bounded) |
| **Bench. III** 2D $(\alpha,\beta)$ Lyapunov atlas ($10^4$ pts) | — | True: `3.31 s` | **`93.09%`** acc., **`0.8768`** IoU (`3.41 s`) |
| **Bench. IV** QZS isolator ($E_f$ / 64-IC RBR) | WSINDy: `17.06%` / `43.9%` | mWSINDy-Deb.: `2.47%` / `40.0%` | `3.80%` / **`100.0%`** (0/50 neg. $k_5$) |
| **Bench. IV** 2D QZS jump basin ($\Omega=0.66$) | mWSINDy-Deb.: `38.61%` blow-up | True upper: `59.99%` | **`59.87%`**, **`0.00%`** blow-up, **`83.38%`** acc. |
| Non-smooth clearance oscillator ($\eta=20\%$) | Poly WSINDy: `6.97%` / `65.6%` RBR | Raw deadzone: `1.41%` | Neumann: **`0.45%`**, **`100.0%`** RBR |
| FP64 RK4 GPU speedup ($N_{\mathrm{traj}}=100$–$48{,}400$) | CPU NumPy: `17.69 s` ($48.4\text{k}$) | GPU kernel: `2.04 s` ($48.4\text{k}$) | **`4.2×`–`10.6×`** (**`8.7×`** at $48.4\text{k}$) |

## Reproduction Commands

```bash
# 1. Verify all SymPy symbolic proofs (CPU only)
make symbolic

# 2. Verify numeric consistency between LaTeX manuscripts and results/*.json (CPU only)
make verify

# 3. Audit LaTeX structure, BibTeX, cross-references, and graphics (CPU only)
make audit

# 4. Compile all three FP64 CUDA shared libraries (requires CUDA nvcc)
make cuda CUDA_ARCH=sm_86

# 5. Re-run core and supplementary experiments (requires GPU for CUDA targets)
make benchmarks
make chua-rep10
make robustness
make qzs
make gpu-scaling
make ablation
make stress
make gpu-round2

# 6. Regenerate publication figures (PDF & 600 DPI PNG)
make figures

# Note: Figures 7, 8, and S1–S4 support fast regeneration from cached results/*.npz via:
#   python3 src/run_gpu_scaling.py --plot-only
#   python3 src/run_ablation_and_fairness.py --plot-only
#   python3 src/run_gpu_round2.py --plot-only
```

## Compiling the LaTeX Preprint

The `manuscript/` directory is completely self-contained and journal-neutral (`preprint.cls`):

```bash
cd manuscript
pdflatex main && bibtex main && pdflatex main && pdflatex main
pdflatex supplementary && pdflatex supplementary
```

Pre-built PDFs are published automatically to the `preprint-latest` release (see *Paper PDF* above).

## Status

The manuscript is a research draft. It was prepared with substantial assistance from an AI coding agent, as stated in the paper, and awaits author verification of the analysis, references, and declarations.
