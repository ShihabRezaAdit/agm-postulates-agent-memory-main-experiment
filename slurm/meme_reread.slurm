#!/bin/bash
# Benchmark transfer to MEME: reread of the saved contexts with the frozen reader of the main study, then the summary.
# VARIANT (required: the reader variant frozen after the main reread selection) and MODEL (default qwen3-8b) at
# submission. Gated by the full run: --dependency=afterok:<array job>. Refuses to start without GIT_COMMIT or VARIANT.
# Time limit: 100 episodes x 4 systems x 3.84 questions = 1,536 reads, at most 4 calls each under 0.2 s = 0.3 h; model
# load 0.1 h; x 1.5 + 0.5 h = 1.1 h -> 2 h.
# Submit from the repository on the login node (nice tier):
#   sbatch --nice=200 --dependency=afterok:<array job id> --export=ALL,VARIANT=<frozen variant>,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/meme_reread.slurm
#SBATCH --job-name=agm-meme-reread
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
if [ -z "${VARIANT:-}" ]; then
  echo "VARIANT is not set: the frozen reader variant must be given at submission" >&2
  exit 2
fi
echo "commit ${GIT_COMMIT} (changed or untracked files at submission: ${GIT_DIRTY:-unknown})"
MODEL="${MODEL:-qwen3-8b}"
RUN="results_llm/${TAG:-meme_${MODEL}}"
source slurm/common_env.sh
export HF_HUB_OFFLINE=1
# KernelWrite v2 rerun (25 December 2026): if ${RUN}_kwv2 exists, its contexts are read after the main run's, so for
# a (system, episode) in both the rerun replaces the main run (llm/meme_transfer.py load_contexts keeps the later one).
CTX=("${RUN}")
if [ -d "${RUN}_kwv2" ]; then CTX+=("${RUN}_kwv2"); fi
echo "contexts, in order: ${CTX[*]}"
python llm/meme_transfer.py reread --contexts "${CTX[@]}" --model "${MODEL}" --variant "${VARIANT}" --out "${RUN}/reread"
python llm/meme_transfer.py summary --rows "${RUN}/reread/meme_reread_${MODEL}_${VARIANT}.csv" --out "${RUN}/summary" --label "${MODEL}_${VARIANT}"
echo "end $(date -u +%FT%TZ)"
