#!/bin/bash
# Reread of the second reader diagnosis's saved contexts with the twelve reread variants (llm_backend.REREAD_VARIANTS:
# a-f as before, a2/c2/e2 summed with the answer prefix, b2/d2/f2 lettered with the answer prefix and averaging over
# four option orders). Diagnostic only; debugging seeds 2000-2001; decided by the PM on 23 December 2026 before any
# test output, with the admissibility conditions recorded in the decisions log first.
# Array of 8 tasks on gpu-a100: task = model x seed x system (models Qwen3-8B, Llama-3.1-8B-Instruct; seeds 2000,
# 2001; KernelWrite with exact writes, full-context agent); 210 reads per task, 24 forward passes per read.
# Expected time: full-context tasks 1.5-2 hours, KernelWrite tasks about 0.5 hour (the first diagnosis took 0.74 s per
# pass on average on an A100, longer for the full-context memory block); limit 3 hours. About 8 GPU-hours in all.
# Submit from the repository on the login node:
#   sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/reread_diag_variants.slurm
# After all 8 tasks have finished, on the login node:
#   python llm/analyze_reread.py results_llm/diag_variants/reread --out results_llm/diag_variants/reread/selection
#SBATCH --job-name=agm-reread-variants
#SBATCH --account=proj-606
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
source slurm/common_env.sh
MODELS=(qwen3-8b llama3.1-8b); SEEDS=(2000 2001)
SYSTEMS=("KernelWrite with exact writes (upper bound)" "FullContext"); SHORT=(kwexact fullcontext)
T="${SLURM_ARRAY_TASK_ID:-0}"
MODEL="${MODELS[$((T / 4))]}"; SEED="${SEEDS[$(((T / 2) % 2))]}"; SYS="${SYSTEMS[$((T % 2))]}"; LABEL="seed${SEED}_${SHORT[$((T % 2))]}"
echo "task ${T}: model ${MODEL}, seed ${SEED}, system ${SYS}; commit ${GIT_COMMIT} (changed files at submission: ${GIT_DIRTY:-unknown})"
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/reread.py read --contexts "results_llm/diag_variants/variants_${MODEL}_seeds2000-2001.jsonl" --model "${MODEL}" \
  --seeds "${SEED}" --systems "${SYS}" --label "${LABEL}" --out results_llm/diag_variants/reread
nvidia-smi --query-gpu=memory.used --format=csv
echo "end $(date -u +%FT%TZ)"
