#!/bin/bash
# Real-model runs as a job array: Llama-3.1-8B-Instruct, all-MiniLM-L6-v2, test seeds 1000-1004 (210 cases), five systems.
# Every main run of this model runs entirely on gpu-h200 (user decision, 23 December 2026).
# One array task = one H200 running P processes (default P=2), each on its own shard; TASKS tasks cover all
# N = TASKS x P shards; task t runs shards t, t+TASKS, ... Each task starts as soon as one H200 is free. Tasks never
# merge; after every task has finished, run the merge command in README.md ("Job arrays").
#
# Filled on 23 December 2026 from the trial timings (python llm/plan_array.py --rows results_llm/trial_after_fix
# --rows results_llm/trial_mem0_released --tasks 4 --p 2; Qwen3-8B on an A100, one process per GPU):
#   c = model seconds per case summed over the five systems = 2,439.4 s (Mem0-style 1,832.2 with the released
#       prompt, about 9.7 s per decision; KernelWrite (model decides) 528.8, about 2.8 s per decision; full-context
#       64.9; KernelWrite with exact writes 8.4; Append-only RAG 5.1)
#   TASKS = 4, P = 2, N = 8 shards; n_max = ceil(210 / 8) = 27 cases; s(P) = P = 2 (not measured)
#   wall = 27 x 2,439.4 s x 2 = 36.6 h; --time = 36.6 x 1.5 + 0.5 = 55.4 h -> 2-08:00:00 (whole hours up)
#   A100 timings are an upper bound for the H200. Llama-3.1-8B has no trial yet: the Qwen3-8B timings are used.
#   If the partition's time limit is below 56 hours, sbatch refuses the job: then use TASKS=8 (N=16, n_max=14,
#   wall 19.0 h, --time=1-05:00:00, --array=0-7, TASKS=8 below) or measure s(P).
# Read contexts are saved (SAVE_CONTEXTS=1): the rows are rebuilt with the frozen reader afterwards (llm/reread.py).
# Submit from the repository on the login node, passing the commit (git is not available inside jobs):
#   sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_llama31_8b_minilm.slurm
# Resume one task (same TASKS and P):
#   sbatch --array=2 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_llama31_8b_minilm.slurm
#SBATCH --job-name=agm-llama31_8b-minilm
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-08:00:00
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
TASKS="${TASKS:-4}"; P="${P:-2}"
case "${TASKS}" in ''|*[!0-9]*) echo "TASKS must be a number" >&2; exit 2;; esac
echo "commit ${GIT_COMMIT} (changed or untracked files at submission: ${GIT_DIRTY:-unknown})"
echo "array job ${SLURM_ARRAY_JOB_ID} task ${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c "import torch, transformers, sentence_transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'sentence-transformers', sentence_transformers.__version__)"

MODEL=llama3.1-8b EMBEDDER=minilm MODE=test SEED_START=1000 SEEDS=5 PER_CLASS=6 TAG=main \
  TASKS="${TASKS}" P="${P}" G=1 MERGE=0 STAGGER=30 SAVE_CONTEXTS=1 bash slurm/launch_parallel.sh

nvidia-smi --query-gpu=index,memory.used --format=csv
