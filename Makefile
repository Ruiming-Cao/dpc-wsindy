# Reproducible build, benchmark, figure, and verification pipeline for DPC-WSINDy.
# Override tools or GPU architecture on the command line, e.g.:
#   make cuda CUDA_ARCH=sm_86
#   make verify PYTHON=/usr/bin/python3

PYTHON    ?= python3
NVCC      ?= nvcc
CUDA_ARCH ?= sm_86
NVCCFLAGS ?= -O3 -arch=$(CUDA_ARCH) -shared -Xcompiler -fPIC

SRC_DIR   := src

.PHONY: help symbolic cuda benchmarks chua-rep10 robustness qzs gpu-scaling ablation stress gpu-round2 figures verify audit all

help:
	@echo "DPC-WSINDy reproducible pipeline targets:"
	@echo "  symbolic     Run SymPy symbolic proofs (verify_symbolic.py & verify_extended_theory.py)"
	@echo "  cuda         Compile all three FP64 CUDA kernels into src/libdpc_*.so"
	@echo "  benchmarks   Run core 50-trial Benchmarks I-III (Duffing-VdP, Host-NES, Chua)"
	@echo "  chua-rep10   Run independent eta=10% Chua double-scroll & 600-slice bifurcation run"
	@echo "  robustness   Run AR(1), non-Gaussian/outlier, and hyperparameter sensitivity studies (Fig. 7)"
	@echo "  qzs          Run Benchmark IV (QZS isolator) & weak E-WSINDy comparison (Fig. 8)"
	@echo "  gpu-scaling  Run 10,000-point 2D Lyapunov atlas & CPU/GPU RK4 scaling benchmarks (Fig. S1)"
	@echo "  ablation     Run factorial ablation, matched-threshold audit, & strict DPC check (Fig. S2)"
	@echo "  stress       Run NES HBM/t90, sensor noise/ADC/drift, & clearance oscillator tests (Fig. S3)"
	@echo "  gpu-round2   Run 50-trial Chua LLE/alpha_c & 220x220 QZS bistable jump basins (Fig. S4)"
	@echo "  figures      Regenerate main publication PDF/PNG figures (Figs. 1-6)"
	@echo "  verify       Verify numeric claims in LaTeX manuscripts against results/*.json"
	@echo "  audit        Run LaTeX structural, BibTeX, label, and figure audit"
	@echo "  all          Execute full end-to-end reproduction and verification pipeline"

symbolic:
	$(PYTHON) $(SRC_DIR)/verify_symbolic.py
	$(PYTHON) $(SRC_DIR)/verify_extended_theory.py

cuda:
	$(NVCC) $(NVCCFLAGS) $(SRC_DIR)/cuda_kernels.cu -o $(SRC_DIR)/libdpc_cuda.so
	$(NVCC) $(NVCCFLAGS) $(SRC_DIR)/cuda_qzs_and_scaling.cu -o $(SRC_DIR)/libdpc_ext_cuda.so
	$(NVCC) $(NVCCFLAGS) $(SRC_DIR)/cuda_round2_verify.cu -o $(SRC_DIR)/libdpc_r2_cuda.so

benchmarks:
	$(PYTHON) $(SRC_DIR)/run_benchmarks.py

chua-rep10:
	$(PYTHON) $(SRC_DIR)/add_chua_rep10.py

robustness:
	$(PYTHON) $(SRC_DIR)/run_robustness_study.py

qzs:
	$(PYTHON) $(SRC_DIR)/run_benchmark4_qzs_and_esindy.py

gpu-scaling:
	$(PYTHON) $(SRC_DIR)/run_gpu_scaling.py

ablation:
	$(PYTHON) $(SRC_DIR)/run_ablation_and_fairness.py

stress:
	$(PYTHON) $(SRC_DIR)/run_experimental_stress.py

gpu-round2:
	$(PYTHON) $(SRC_DIR)/run_gpu_round2.py

figures:
	$(PYTHON) $(SRC_DIR)/generate_figures.py

verify:
	$(PYTHON) $(SRC_DIR)/verify_all_numbers.py

audit:
	$(PYTHON) $(SRC_DIR)/audit_manuscript.py

all: symbolic cuda benchmarks chua-rep10 robustness qzs gpu-scaling ablation stress gpu-round2 figures verify audit
