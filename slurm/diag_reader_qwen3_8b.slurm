#!/bin/bash
# Reader diagnosis (23 December 2026; the trial showed answer-level inconsistency for the full-context agent and
# KernelWrite with exact writes): Qwen3-8B, debugging seed 2000, the 7 trial cases (one per input class), the
# full-context agent and KernelWrite with exact writes only (exact stores, so every wrong answer is a reading error).
# For every question and probe the log holds the memory block, the options, every option's summed and
# length-normalised score, the lettered reading (letter log-probabilities), all three answers and the exact
# reasoner's answer (llm/diag_reader.py). The analysis (llm/analyze_diag_reader.py) runs at the end.
# One GPU, one process. Runs on gpu-a100 (default here, A100 40 GB is enough for an 8B model in float16) or on
# gpu-h200 (sbatch --partition=gpu-h200 ...). Expected run time 15-25 minutes on an A100 (420 summed readings and
# 420 lettered readings; the trial's full-context questions took 0.3-0.9 s each); limit 1 hour.
# Output tag: TAG (default diag_reader_seed2000); a rerun needs a new tag (the log is never overwritten).
#SBATCH --job-name=agm-diag-reader-qwen3-8b
#SBATCH --account=proj-606
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/common_env.sh
TAG="${TAG:-diag_reader_seed2000}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
git rev-parse HEAD || true

echo "== reader diagnosis"
python llm/diag_reader.py --model qwen3-8b --seed 2000 --per-class 1 --tag "${TAG}" --save-raw

echo "== analysis"
python llm/analyze_diag_reader.py "results_llm/${TAG}/diag_qwen3-8b_seed2000.jsonl"
ls -l "results_llm/${TAG}/"
nvidia-smi --query-gpu=memory.used --format=csv
echo "end $(date -u +%FT%TZ)"
