# Checks run here; experiments only print their command (they need the GPU,
# take a long time, and must queue on the shared lock).

PY_TEST = uv run --no-project --with numpy --with pytest python -m pytest -q tests
GPU_PY  = flock /tmp/heavy-compute.lock experiments/gpu_env.sh .venv/bin/python

.PHONY: help lean test paper realcheck sparse-eval

help:
	@echo "make lean         Lean build + axiom audit"
	@echo "make test         Python unit tests (numpy; torch tests run if torch is installed)"
	@echo "make paper        build paper/main.pdf"
	@echo "make realcheck    print the impute-vs-drop command (Qwen2.5-1.5B, GPU)"
	@echo "make sparse-eval  print the end-to-end sparse evaluation command (GPU)"

lean:
	LEAN_NUM_THREADS=$$(nproc) lake exe cache get
	LEAN_NUM_THREADS=$$(nproc) lake build
	lake env lean checks/AuditAxioms.lean

test:
	$(PY_TEST)

paper:
	nix run .#paper

realcheck:
	@echo "# Not run automatically. Results are cached per prompt; check ps and"
	@echo "# experiments/results/impute/ before launching."
	@echo "$(GPU_PY) experiments/impute_vs_drop.py --max-tokens 4096 --passkey-prompts 4 --text-prompts 4 --out experiments/results/impute/impute_vs_drop_qwen25.json"
	@echo "$(GPU_PY) experiments/impute_vs_drop.py --max-tokens 8192 --passkey-prompts 0 --text-prompts 8 --out experiments/results/impute/impute_vs_drop_qwen25_8k.json"

sparse-eval:
	@echo "# Not run automatically. Tasks: smoke (quick), ppl, needle; see --help."
	@echo "$(GPU_PY) experiments/sparse_eval.py --task smoke"
	@echo "$(GPU_PY) experiments/sparse_eval.py --task ppl --ctx 4096 --docs 8"
	@echo "$(GPU_PY) experiments/sparse_eval.py --task needle --ctx 4096 --trials 50"
