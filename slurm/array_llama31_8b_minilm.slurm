#!/bin/bash
# Real-model runs as a job array: Llama-3.1-8B-Instruct, all-MiniLM-L6-v2, test seeds 1000-1004 (210 cases), five systems.
# One array task = one H200 running P processes (default P=2), each on its own shard; TASKS tasks (default 4) cover
# all N = TASKS x P shards (default 8); task t runs shards t, t+TASKS, ... Each task starts as soon as one H200 is
# free. Tasks never merge; after every task has finished, run the merge command in README.md ("Job arrays").
# Submit:            sbatch slurm/array_llama31_8b_minilm.slurm
# Other sizes:       sbatch --array=0-7 --export=ALL,TASKS=8,P=1 slurm/array_llama31_8b_minilm.slurm  (--array must be 0..TASKS-1)
# Resume one task:   sbatch --array=2 slurm/array_llama31_8b_minilm.slurm   (TASKS and P as in the first submission)
# Time limit per task: pessimistic case time from the H200 trial (job 4332281, Qwen3-8B, one process per GPU):
# 380 write decisions x 2.9 s + 150 questions x 0.43 s = 1,166.5 s. Shards hold 27 (shards 0, 1) or 26 cases, so
# the busiest task (shards 0 and 4, or 1 and 5) holds 53 cases. Assuming the second process on the GPU adds no
# throughput at all: 53 x 1,166.5 s = 17.2 h; x 1.5 margin = 25.8 h; + 0.5 h for model loading = 26.3 h -> 27 h.
#SBATCH --job-name=agm-llama31_8b-minilm
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-03:00:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/common_env.sh
echo "array job ${SLURM_ARRAY_JOB_ID} task ${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c "import torch, transformers, sentence_transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'sentence-transformers', sentence_transformers.__version__)"

MODEL=llama3.1-8b EMBEDDER=minilm MODE=test SEED_START=1000 SEEDS=5 PER_CLASS=6 TAG=main \
  TASKS="${TASKS:-4}" P="${P:-2}" G=1 MERGE=0 STAGGER=30 bash slurm/launch_parallel.sh

nvidia-smi --query-gpu=index,memory.used --format=csv
