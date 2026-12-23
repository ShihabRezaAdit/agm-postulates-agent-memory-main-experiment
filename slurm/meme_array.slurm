#!/bin/bash
# Benchmark transfer to MEME, full run (nice tier; PM decision, 23 December 2026): all 100 no-filler episodes, four
# systems, contexts saved; inline reading with variant a; the reported reading is the reread with the frozen reader
# (slurm/meme_reread.slurm) once the reader is chosen. Job array: 4 tasks, task t runs the episodes at positions
# t, t+4, ... (shard t/4); one GPU each; a resubmitted task skips (system, episode) pairs already written.
# Gated by the smoke job: submit with --dependency=afterok:<smoke job>. MODEL (default qwen3-8b; llama3.1-8b if time
# allows) and EMBEDDER (default minilm) at submission. Refuses to start without GIT_COMMIT.
# Time limit per task (to be revised from the smoke job's seconds per episode): 25 episodes x about 26 messages = 650
# Mem0-style decisions x 8.2 s = 1.5 h, 650 KernelWrite decisions x 4 s = 0.7 h, reads under 0.1 h: 2.3 h; x 1.5 +
# 0.5 h = 4 h; + 1 h because MEME messages and windows are longer than the main study's (not measured) -> 5 h -> 6 h.
# Submit from the repository on the login node (nice tier), after the smoke job:
#   sbatch --nice=200 --dependency=afterok:<smoke job id> --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/meme_array.slurm
#SBATCH --job-name=agm-meme
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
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
source slurm/common_env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/meme_transfer.py run --model "${MODEL}" --embedder "${EMBEDDER}" --data "${MEME_DATA}" \
  --tag "${TAG:-meme_${MODEL}}" --shard "${SLURM_ARRAY_TASK_ID}/4"
echo "end $(date -u +%FT%TZ)"
