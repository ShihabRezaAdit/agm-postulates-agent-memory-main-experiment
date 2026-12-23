#!/bin/bash
# Real-model runs as a job array (should tier): Qwen3-8B, bge-small-en-v1.5, test seeds 1000-1004 (210 cases), only the encoder-dependent systems Append-only RAG and Mem0-style (the full-context and both KernelWrite rows use no encoder and are reused from the all-MiniLM-L6-v2 run, label none).
# All runs on gpu-h200 (user decision, 23 December 2026). One array task = one H200 running P processes (default P=2),
# each on its own shard; TASKS tasks cover all N = TASKS x P shards; task t runs shards t, t+TASKS, ... Tasks never
# merge; after every task has finished, run the merge command in README.md ("Job arrays") with --embedder bge-small --systems AppendRAG,Mem0-style.
#
# Time (python llm/plan_array.py --case-seconds 1837.3 --tasks 4 --p 2):
#   c = 1,837.3 s per case (Qwen3-8B trial on an A100: Mem0-style 1,832.2 + Append-only RAG 5.1).
#   TASKS = 4, P = 2, N = 8; n_max = 27; s(P) = 2; wall = 27 x 1,837.3 s x 2 = 27.6 h -> 41.8 h -> 1-18:00:00.
#   --time = wall x 1.5 + 0.5 h, whole hours up. A100 timings are an upper bound for the H200.
# Read contexts are saved (SAVE_CONTEXTS=1): the rows are rebuilt with the frozen reader afterwards (llm/reread.py).
# Run first: the main Qwen3-8B run (same model; nothing new to check).
# Submit from the repository on the login node, passing the commit (git is not available inside jobs):
#   sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_qwen3_8b_bge.slurm
# Resume one task (same TASKS and P):
#   sbatch --array=2 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_qwen3_8b_bge.slurm
#SBATCH --job-name=agm-qwen3_8b-bge
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-18:00:00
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

MODEL=qwen3-8b EMBEDDER=bge-small MODE=test SEED_START=1000 SEEDS=5 PER_CLASS=6 TAG=main SYSTEMS="AppendRAG,Mem0-style" ENC_LABELS=bge-small \
  TASKS="${TASKS}" P="${P}" G=1 MERGE=0 STAGGER=30 SAVE_CONTEXTS=1 bash slurm/launch_parallel.sh

nvidia-smi --query-gpu=index,memory.used --format=csv
