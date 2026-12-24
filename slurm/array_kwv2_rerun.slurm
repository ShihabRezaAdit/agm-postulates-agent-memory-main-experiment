#!/bin/bash
# KernelWrite v2 rerun (PM decision, 24 December 2026): only "KernelWrite (model decides the writes)", test seeds
# 1000-1004 (210 cases), the same shards and cases as the main arrays (TASKS=4, P=2, N=8; task t runs shards t, t+4),
# read contexts saved, separate tag main_kwv2. The KernelWrite v1 rows of the main run (tag main) are kept and
# superseded; Table 6 and the rereads use these rows (slurm/reread_main.slurm). MODEL at submission: qwen3-8b or
# llama3.1-8b (any model whose main run used version 1; Qwen3-14B: SEEDS=2, as its main array). The encoder is loaded but not used (rows under the label "none").
# Gated by the v2 validation job of the same model (slurm/diag_kernel_raw.slurm, which fails above 5% malformed):
# submit with --dependency=afterok:<that job>.
# Time: KernelWrite (model decides) took 528.8 s per case on an A100 at up to 256 tokens (Qwen3-8B trial); with up to
# 512 tokens at most twice that, 1,057.6 s; n_max = 27 cases per shard, s(P) = 2: wall = 27 x 1,057.6 x 2 = 15.9 h;
# x 1.5 + 0.5 h = 24.3 h -> 1-01:00:00. A100 timings are an upper bound for the H200.
# After all tasks (login node):
#   python llm/merge_shards.py --tag main_kwv2 --model <m> --embedder minilm --systems "KernelWrite (model decides the writes)" \
#       --seed-start 1000 --seeds 5 --per-class 6
# Submit from the repository on the login node:
#   sbatch --dependency=afterok:<v2 validation job of MODEL> --export=ALL,MODEL=<m>,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_kwv2_rerun.slurm
#SBATCH --job-name=agm-kwv2-rerun
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-01:00:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,MODEL=...,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
: "${MODEL:?set MODEL at submission (qwen3-8b or llama3.1-8b)}"
source slurm/common_env.sh
echo "commit ${GIT_COMMIT} (changed or untracked files at submission: ${GIT_DIRTY:-unknown})"
echo "array job ${SLURM_ARRAY_JOB_ID} task ${SLURM_ARRAY_TASK_ID}; model ${MODEL}; KernelWrite version $(python -c 'import sys; sys.path.insert(0, "llm"); import llm_backend as L; print(L.KERNEL_WRITE_VERSION)')"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
MODEL="${MODEL}" EMBEDDER=minilm MODE=test SEED_START=1000 SEEDS="${SEEDS:-5}" PER_CLASS=6 TAG="${TAG:-main_kwv2}" \
  SYSTEMS="KernelWrite (model decides the writes)" ENC_LABELS=none \
  TASKS=4 P=2 G=1 MERGE=0 STAGGER=30 SAVE_CONTEXTS=1 bash slurm/launch_parallel.sh
nvidia-smi --query-gpu=index,memory.used --format=csv
