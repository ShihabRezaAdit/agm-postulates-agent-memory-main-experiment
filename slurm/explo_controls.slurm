#!/bin/bash
# EXPLORATORY (not in the analysis plan; decided by the authors on 26 December 2026, after an outside review):
#   (A) "Person-filtered append-only store": every message stored, nothing replaced or deleted, no model in the write
#       path; questions read from every stored note about the person asked about (KernelWrite's store-context format).
#       Control for review point 1 (KernelWrite reads only the person's notes, the full-context agent the whole history).
#   (B) "Random deletion matched to KernelWrite": the same store, cut at random at each read to the number of notes about
#       that person that KernelWrite (model decides the writes, v2) held at the same read, from KernelWrite's saved read
#       contexts (llm/explo_kw_sizes.py). Tests "does KernelWrite just forget?".
# Both read with the frozen reader e2 (reread of their own saved contexts). Test seeds, same cases (fingerprint checked).
# Array of 22 tasks, one per model and test seed: 0-4 Qwen3-8B, 5-9 Llama-3.1-8B, 10-14 Mistral-7B, 15-19 Phi-4-mini
# (seeds 1000-1004), 20-21 Qwen3-14B (seeds 1000-1001).
# KernelWrite contexts: results_llm/main_kwv2/shards when it holds this model and seed (the v2 rerun that the final rows
# use), otherwise results_llm/main/shards; a case found twice stops the task.
# Time per task: 42 cases x 2 systems x about 30 reads (0.1-0.3 s per read) = 5-15 min, e2 reread about the same, two
# model loads; about 20-45 min; limit 1 h 30 min (set at submission).
# Submit from the repository on the login node (see the CHANGELOG for the settings used):
#   sbatch --cpus-per-task=2 --nice=0 --time=01:30:00 --array=0-21%10 --dependency=afterany:<running jobs> \
#       --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/explo_controls.slurm
# After all tasks, on the login node (CPU), per model M:
#   python llm/reread.py rows --reread results_llm/explo_controls_e2/reread --variant e2 --model M \
#       --inline-rows results_llm/explo_controls --out results_llm/explo_controls_e2/rows_M
#   python llm/explo_tables.py controls --model M --controls results_llm/explo_controls_e2/rows_M \
#       --final results_llm/final_e2_M --out results_llm/explo_controls_e2/summary_M
#SBATCH --job-name=agm-explo-controls
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-21%10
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
echo "EXPLORATORY controls, task ${T}: model ${MODEL}, seed ${SEED}; commit ${GIT_COMMIT} (changed files at submission: ${GIT_DIRTY:-unknown})"
source slurm/common_env.sh
export HF_HUB_OFFLINE=1
python test_case_determinism.py
shopt -s nullglob
KWCTX=(results_llm/main_kwv2/shards/contexts_${MODEL}_none_seed${SEED}*.jsonl)
[ ${#KWCTX[@]} -gt 0 ] || KWCTX=(results_llm/main/shards/contexts_${MODEL}_none_seed${SEED}*.jsonl)
[ ${#KWCTX[@]} -gt 0 ] || { echo "no KernelWrite contexts for ${MODEL} seed ${SEED}" >&2; exit 2; }
echo "KernelWrite contexts: ${KWCTX[*]}"
SIZES="results_llm/explo_controls_sizes/kw_sizes_${MODEL}_seed${SEED}.json"
python llm/explo_kw_sizes.py --contexts "${KWCTX[@]}" --model "${MODEL}" --expect-cases 42 --out "${SIZES}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/run_llm.py --mode test --model "${MODEL}" --embedder minilm \
  --systems "Person-filtered append-only store,Random deletion matched to KernelWrite" \
  --seed-start "${SEED}" --seeds 1 --per-class 6 --tag explo_controls --save-contexts --matched-sizes "${SIZES}"
python llm/reread.py read --contexts "results_llm/explo_controls/contexts_${MODEL}_none_seed${SEED}.jsonl" --model "${MODEL}" \
  --variants e2 --seeds "${SEED}" --test-seeds-ok --label "seed${SEED}" --out results_llm/explo_controls_e2/reread
echo "end $(date -u +%FT%TZ)"
