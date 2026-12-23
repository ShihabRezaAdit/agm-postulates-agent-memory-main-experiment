#!/bin/bash
# Smoke job for a new model or encoder, to run BEFORE its main array (debugging seed 2002, the first 2 cases of the
# case list, read contexts saved). Defaults: array task 0 Mistral-7B-Instruct-v0.3, task 1 Phi-4-mini-instruct, all
# five systems, all-MiniLM-L6-v2. MODEL, EMBEDDER and SYSTEMS at submission override this (one task, --array=0), e.g.
#   Qwen3-14B:           --array=0 --export=ALL,MODEL=qwen3-14b,...
#   bge-small (Qwen3-8B): SYSTEMS=AppendRAG,Mem0-style sbatch --array=0 --export=ALL,MODEL=qwen3-8b,EMBEDDER=bge-small,...
#   (SYSTEMS holds a comma, so it is set in the shell and passed by --export=ALL, not inside --export)
# Each task:
#   1. llm/check_model_reader.py: chat template (every prompt is one user turn; no system role is used, so the
#      Mistral template's lack of one does not matter), single-token letters, the "Answer:" prefix tokenization;
#   2. run_llm.py on 2 cases, then llm/trial_check.py (expected 2 cases) and the per-call timing;
#   3. llm/reread.py read of the KernelWrite-with-exact-writes contexts of the first case with all twelve reread
#      variants (exercises the lettered and prefixed readers on this model end to end).
# Expected time on an H200: model load a few minutes; 2 cases x up to 2,439 s (Qwen3-8B A100 timing, an upper bound)
# = up to 1.4 h; reread 30 reads x 24 passes, about 10 minutes; limit 3 hours.
# Submit from the repository on the login node:
#   sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/smoke_should_models.slurm
# Output tag: TAG (default smoke_<model>); a rerun needs a new tag.
#SBATCH --job-name=agm-smoke-should
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-1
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
MODELS=(mistral-7b phi4-mini)
MODEL="${MODEL:-${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}}"
EMBEDDER="${EMBEDDER:-minilm}"; SYSTEMS="${SYSTEMS:-all}"
TAG="${TAG:-smoke_${MODEL}_${EMBEDDER}}"
echo "model ${MODEL}, encoder ${EMBEDDER}, systems ${SYSTEMS}; commit ${GIT_COMMIT} (changed files at submission: ${GIT_DIRTY:-unknown})"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "== reader checks"
python llm/check_model_reader.py --model "${MODEL}"
echo "== two debug cases"
python llm/run_llm.py --mode debug --model "${MODEL}" --embedder "${EMBEDDER}" --systems "${SYSTEMS}" --seed-start 2002 --seeds 1 \
  --per-class 1 --max-cases 2 --save-contexts --tag "${TAG}"
python llm/trial_check.py --tag "${TAG}" --expected-cases 2 --systems "${SYSTEMS}"   # a failure ends the job with an error,
# so a main array submitted with --dependency=afterok on this job does not start
if [ -f "results_llm/${TAG}/contexts_${MODEL}_none_seed2002.jsonl" ]; then
  echo "== reread of one case with all variants"
  python llm/reread.py read --contexts "results_llm/${TAG}/contexts_${MODEL}_none_seed2002.jsonl" --model "${MODEL}" \
    --systems "KernelWrite with exact writes (upper bound)" --seeds 2002 --label case0 --out "results_llm/${TAG}/reread" --max-cases 1
fi
nvidia-smi --query-gpu=memory.used --format=csv
echo "end $(date -u +%FT%TZ)"
