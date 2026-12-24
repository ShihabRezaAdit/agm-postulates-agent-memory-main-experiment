#!/bin/bash
# MEME transfer: KernelWrite v2 rerun of "KernelWrite (model decides the writes)" only, for the shards of the MEME
# array that ran KernelWrite v1 (tasks started before the v2 pull; check from provenance: decision_tokens 256 = v1,
# 512 = v2). Same shard rule as slurm/meme_array.slurm (shard t of 4: episodes at positions t, t+4, ...), contexts
# saved, separate tag meme_<model>_kwv2. Array task id = shard index: submit with --array=<shards that ran v1>
# (for example --array=0). The v1 KernelWrite rows of those shards are superseded: in the reread and the summary give
# the main run first and this rerun after it (llm/meme_transfer.py summary keeps the last row for the same question).
# Time: 25 episodes x about 26 messages = 650 KernelWrite decisions, at most about 10 s each with up to 512 tokens:
# 1.8 h; x 1.5 + 0.5 h = 3.2 h -> 4 h. Refuses to start without GIT_COMMIT.
# Submit from the repository on the login node (nice tier):
#   sbatch --array=0 --nice=200 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/meme_kwv2_rerun.slurm
#SBATCH --job-name=agm-meme-kwv2
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
echo "commit ${GIT_COMMIT} (changed or untracked files at submission: ${GIT_DIRTY:-unknown})"
MODEL="${MODEL:-qwen3-8b}"
EMBEDDER="${EMBEDDER:-minilm}"
MEME_DATA="${MEME_DATA:-/N/lustre/project/proj-606/rezamb/meme/meme_nofiller.json}"
SHARD="${SLURM_ARRAY_TASK_ID:?submit as an array: --array=<shard indices>}"
source slurm/common_env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/meme_transfer.py run --model "${MODEL}" --embedder "${EMBEDDER}" --data "${MEME_DATA}" \
  --systems "KernelWrite (model decides the writes)" --tag "${TAG:-meme_${MODEL}_kwv2}" --shard "${SHARD}/4"
echo "end $(date -u +%FT%TZ)"
