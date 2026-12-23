#!/bin/bash
# Real-model runs as a job array (nice tier): Qwen3-14B, all-MiniLM-L6-v2, test seeds 1000-1001 (84 cases, fixed in the plan), five systems.
# All runs on gpu-h200 (user decision, 23 December 2026). One array task = one H200 running P processes (default P=2),
# each on its own shard; TASKS tasks cover all N = TASKS x P shards; task t runs shards t, t+TASKS, ... Tasks never
# merge; after every task has finished, run the merge command in README.md ("Job arrays") with --seed-start 1000 --seeds 2.
#
# Time (python llm/plan_array.py --case-seconds 4403 --cases 84 --tasks 4 --p 2):
#   c = 4,403 s per case: the Qwen3-8B value 2,439.4 s scaled by the parameter count 14.8 / 8.2 (no 14B timing yet).
#   TASKS = 4, P = 2, N = 8; n_max = ceil(84 / 8) = 11; s(P) = 2; wall = 11 x 4,403 s x 2 = 26.9 h -> 40.9 h -> 1-17:00:00.
#   Memory: float16 weights about 29.5 GB per process; P = 2 is about 59 GB plus the KV cache of the longest prompts
#   (full-context memory blocks, a few thousand tokens) and the 2,000-token Mem0-style replies: well inside 141 GB.
#   --time = wall x 1.5 + 0.5 h, whole hours up. A100 timings are an upper bound for the H200.
# Read contexts are saved (SAVE_CONTEXTS=1): the rows are rebuilt with the frozen reader afterwards (llm/reread.py).
# Run first: python llm/check_model_reader.py --model qwen3-14b (tokenizer as Qwen3-8B; memory as estimated).
# Submit from the repository on the login node, passing the commit (git is not available inside jobs):
#   sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_qwen3_14b_minilm.slurm
# Resume one task (same TASKS and P):
#   sbatch --array=2 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_qwen3_14b_minilm.slurm
#SBATCH --job-name=agm-qwen3_14b-minilm
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=1-17:00:00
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

MODEL=qwen3-14b EMBEDDER=minilm MODE=test SEED_START=1000 SEEDS=2 PER_CLASS=6 TAG=main \
  TASKS="${TASKS}" P="${P}" G=1 MERGE=0 STAGGER=30 SAVE_CONTEXTS=1 bash slurm/launch_parallel.sh

nvidia-smi --query-gpu=index,memory.used --format=csv
