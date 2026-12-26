#!/bin/bash
# EXPLORATORY (not in the analysis plan; decided by the authors on 26 December 2026): "Last-write-wins store"
# baseline. Deterministic writes, no model in the write path, no kernels: a new note replaces every stored note about
# the same person and the same attribute, otherwise it is appended (llm_backend.LastWriteWins). Read with the frozen
# reader e2 on the same store-context format as KernelWrite. Test seeds, the same cases (fingerprint checked first).
# Array of 22 tasks, one per model and test seed (same mapping as slurm/explo_recency_reread.slurm). At most 2 at once
# (%2) to stay within the 10-GPU cap. Each task: run (inline reads with the current reader, contexts saved), then the
# e2 reread of its own contexts.
# Time per task: 42 cases, reads only (like KernelWrite with exact writes: 0.1-0.3 s per call, about 0.1-0.2 min per
# case) = about 10 min, plus the e2 reread about 5 min and two model loads; limit 2 h.
# Submit from the repository on the login node (nice tier):
#   sbatch --nice=100 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/explo_lww.slurm
# After all tasks, on the login node (CPU), per model M:
#   python llm/reread.py rows --reread results_llm/explo_lww_e2/reread --variant e2 --model M --inline-rows results_llm/explo_lww \
#       --out results_llm/explo_lww_e2/rows_M
#   python llm/explo_tables.py lww --model M --lww results_llm/explo_lww_e2/rows_M --final results_llm/final_e2_M \
#       --out results_llm/explo_lww_e2/summary_M
#SBATCH --job-name=agm-explo-lww
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-21%2
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
T="${SLURM_ARRAY_TASK_ID:-0}"
if [ "${T}" -lt 20 ]; then
  MODELS=(qwen3-8b llama3.1-8b mistral-7b phi4-mini); MODEL="${MODELS[$((T / 5))]}"; SEED=$((1000 + T % 5))
else
  MODEL=qwen3-14b; SEED=$((1000 + T - 20))
fi
echo "EXPLORATORY last-write-wins store, task ${T}: model ${MODEL}, seed ${SEED}; commit ${GIT_COMMIT} (changed files at submission: ${GIT_DIRTY:-unknown})"
source slurm/common_env.sh
export HF_HUB_OFFLINE=1
python test_case_determinism.py
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/run_llm.py --mode test --model "${MODEL}" --embedder minilm --systems "Last-write-wins store" \
  --seed-start "${SEED}" --seeds 1 --per-class 6 --tag explo_lww --save-contexts
python llm/reread.py read --contexts "results_llm/explo_lww/contexts_${MODEL}_none_seed${SEED}.jsonl" --model "${MODEL}" \
  --variants e2 --seeds "${SEED}" --test-seeds-ok --label "seed${SEED}" --out results_llm/explo_lww_e2/reread
echo "end $(date -u +%FT%TZ)"
