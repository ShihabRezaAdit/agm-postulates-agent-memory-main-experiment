#!/bin/bash
# EXPLORATORY (not in the analysis plan; decided by the authors on 26 December 2026): stronger full-context baseline,
# "Full-context agent with recency instruction". No new generation: the saved read contexts of the full-context agent
# (results_llm/main/shards, minilm block) are reread with variant e2r = the frozen reader e2 plus one fixed instruction
# (llm_backend.RECENCY_INSTRUCTION) on its own line right before the memories. Everything else is as e2.
# Array of 22 tasks, one per model and test seed: 0-4 Qwen3-8B, 5-9 Llama-3.1-8B, 10-14 Mistral-7B, 15-19 Phi-4-mini
# (seeds 1000-1004), 20-21 Qwen3-14B (seeds 1000-1001). At most 3 at once (%3) to stay within the 10-GPU cap.
# Time per task: 42 cases x about 30 reads, one forward pass each, under 0.5 s on an H200 = about 10 min, model load
# about 5 min; limit 2 h.
# Submit from the repository on the login node (nice tier):
#   sbatch --nice=100 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/explo_recency_reread.slurm
# After all tasks, on the login node (CPU), per model M:
#   python llm/reread.py rows --reread results_llm/explo_recency/reread_e2r --variant e2r --model M \
#       --system-label "FullContext=Full-context agent with recency instruction" --inline-rows results_llm/main \
#       --out results_llm/explo_recency/rows_M
#   python llm/explo_tables.py recency --model M --recency results_llm/explo_recency/rows_M --final results_llm/final_e2_M \
#       --out results_llm/explo_recency/summary_M
#SBATCH --job-name=agm-explo-recency
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-21%3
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
echo "EXPLORATORY recency reread, task ${T}: model ${MODEL}, seed ${SEED}; commit ${GIT_COMMIT} (changed files at submission: ${GIT_DIRTY:-unknown})"
source slurm/common_env.sh
export HF_HUB_OFFLINE=1
python test_case_determinism.py
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/reread.py read --contexts results_llm/main/shards --model "${MODEL}" --variants e2r --seeds "${SEED}" \
  --systems FullContext --embedder minilm --test-seeds-ok --label "seed${SEED}" --out results_llm/explo_recency/reread_e2r
echo "end $(date -u +%FT%TZ)"
