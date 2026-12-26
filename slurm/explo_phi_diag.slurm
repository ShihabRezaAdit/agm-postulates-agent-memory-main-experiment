#!/bin/bash
# EXPLORATORY (not in the analysis plan; decided by the authors on 26 December 2026): Phi-4-mini diagnosis. Reruns
# KernelWrite (model decides the writes, v2) for Phi-4-mini on test seed 1000 only, saving every write prompt, raw
# reply and parsed decision (--save-raw, allowed in test mode only with --raw-test-diagnosis, one seed, one system and
# an explo_ tag), then rereads its contexts with the frozen reader e2. The stored final_e2_phi4-mini rows are not
# touched; the reproduction check and the classification run afterwards on the login node.
# Time: 42 cases x 1.5 min (Phi KernelWrite, final rows) = about 1.1 h, reread about 5 min, two model loads; limit 4 h.
# Submit from the repository on the login node (priority tier):
#   sbatch --nice=0 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/explo_phi_diag.slurm
# After it, on the login node (CPU, minutes):
#   python llm/reread.py rows --reread results_llm/explo_phi_diag_e2/reread --variant e2 --model phi4-mini \
#       --inline-rows results_llm/explo_phi_diag --out results_llm/explo_phi_diag_e2/rows
#   python llm/explo_tables.py phi-check --rerun results_llm/explo_phi_diag_e2/rows --final results_llm/final_e2_phi4-mini
#   python llm/explo_tables.py phi-classify --rerun results_llm/explo_phi_diag_e2/rows --final results_llm/final_e2_phi4-mini \
#       --raw results_llm/explo_phi_diag/raw --rerun-contexts results_llm/explo_phi_diag --out results_llm/explo_phi_diag_e2/summary
#SBATCH --job-name=agm-explo-phi-diag
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
echo "EXPLORATORY Phi-4-mini KernelWrite diagnosis, seed 1000; commit ${GIT_COMMIT} (changed files at submission: ${GIT_DIRTY:-unknown})"
source slurm/common_env.sh
export HF_HUB_OFFLINE=1
python test_case_determinism.py
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/run_llm.py --mode test --model phi4-mini --embedder minilm --systems "KernelWrite (model decides the writes)" \
  --seed-start 1000 --seeds 1 --per-class 6 --tag explo_phi_diag --save-contexts --save-raw --raw-test-diagnosis
python llm/reread.py read --contexts results_llm/explo_phi_diag/contexts_phi4-mini_none_seed1000.jsonl --model phi4-mini \
  --variants e2 --seeds 1000 --test-seeds-ok --label seed1000 --out results_llm/explo_phi_diag_e2/reread
echo "end $(date -u +%FT%TZ)"
