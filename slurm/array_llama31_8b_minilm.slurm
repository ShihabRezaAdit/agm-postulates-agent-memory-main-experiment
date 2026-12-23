#!/bin/bash
# Real-model runs as a job array: Llama-3.1-8B-Instruct, all-MiniLM-L6-v2, test seeds 1000-1004 (210 cases), five systems.
# Every main run of this model runs entirely on gpu-h200 (user decision, 23 December 2026).
# One array task = one H200 running P processes (default P=2), each on its own shard; TASKS tasks cover all
# N = TASKS x P shards; task t runs shards t, t+TASKS, ... Each task starts as soon as one H200 is free. Tasks never
# merge; after every task has finished, run the merge command in README.md ("Job arrays").
#
# NOT READY TO SUBMIT: the time limit and the number of tasks are placeholders to be filled from the trial timings.
# Until they are filled, sbatch rejects the two #SBATCH lines marked PLACEHOLDER and the guard below stops the job.
# Fill them with:  python llm/plan_array.py --rows results_llm/<trial tag> --rows results_llm/<Mem0 trial tag> --tasks T --p 2
#   N = TASKS x P;  n_max = ceil(210 / N);  wall = n_max x c x s(P);  --time = wall x 1.5 + 0.5 h (whole hours up)
#   c = model seconds per case summed over the five systems (trial, one process per GPU; A100 timings are an upper
#   bound for the H200); s(P) = slowdown per process when P share a GPU (P if not measured).
# Then replace PLACEHOLDER_TASKS_MINUS_1 by TASKS-1 in --array, PLACEHOLDER_TIME by the --time value, and
# PLACEHOLDER_TASKS by TASKS in the TASKS= line below.
# Submit (after filling):  sbatch slurm/array_llama31_8b_minilm.slurm
# Resume one task:         sbatch --array=2 slurm/array_llama31_8b_minilm.slurm   (TASKS and P as in the first submission)
#SBATCH --job-name=agm-llama31_8b-minilm
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --array=0-PLACEHOLDER_TASKS_MINUS_1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=PLACEHOLDER_TIME
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/common_env.sh
TASKS="${TASKS:-PLACEHOLDER_TASKS}"; P="${P:-2}"
case "${TASKS}" in ''|*[!0-9]*) echo "TASKS is not set (placeholder): fill it from the trial timings first" >&2; exit 2;; esac
echo "array job ${SLURM_ARRAY_JOB_ID} task ${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c "import torch, transformers, sentence_transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'sentence-transformers', sentence_transformers.__version__)"

MODEL=llama3.1-8b EMBEDDER=minilm MODE=test SEED_START=1000 SEEDS=5 PER_CLASS=6 TAG=main \
  TASKS="${TASKS}" P="${P}" G=1 MERGE=0 STAGGER=30 bash slurm/launch_parallel.sh

nvidia-smi --query-gpu=index,memory.used --format=csv
