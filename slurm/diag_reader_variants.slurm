#!/bin/bash
# Second reader diagnosis (diagnostic only; decided by the PM on 23 December 2026, debugging seeds 2000 and 2001,
# before any test output): six reader variants (llm_backend.READER_VARIANTS: current prompt / + unknown rule /
# + rule and worked example, each read by summed option scores and by lettered options; lettered also with
# "unknown" shown first) on the same calls, for KernelWrite with exact writes and the full-context agent, 14 cases.
# Array task 0: Qwen3-8B; task 1: Llama-3.1-8B-Instruct (gated; HF_TOKEN via common_env.sh). One A100 per task.
# Expected time per task: about 1.5-2 hours (the first diagnosis read 840 single passes in 10 minutes on an A100;
# this one reads 840 questions x 9 passes per model, three of them batched over the options); limit 3.5 hours.
# Submit from the repository on the login node, passing the commit (git is not available inside jobs):
#   sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/diag_reader_variants.slurm
# Each task prints a provisional one-model selection at the end. After BOTH tasks have finished, on the login node:
#   python llm/analyze_reader_variants.py results_llm/${TAG}/variants_qwen3-8b_seeds2000-2001.jsonl \
#       results_llm/${TAG}/variants_llama3.1-8b_seeds2000-2001.jsonl --out results_llm/${TAG}/selection
# Output tag: TAG (default diag_variants); a rerun needs a new tag (logs are never overwritten).
#SBATCH --job-name=agm-diag-variants
#SBATCH --account=proj-606
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --array=0-1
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
TAG="${TAG:-diag_variants}"
MODELS=(qwen3-8b llama3.1-8b)
MODEL="${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}"
echo "model ${MODEL}; commit ${GIT_COMMIT} (changed or untracked files at submission: ${GIT_DIRTY:-unknown})"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

python llm/diag_reader_variants.py --model "${MODEL}" --seeds 2000,2001 --tag "${TAG}"

echo "== provisional selection for ${MODEL} alone"
python llm/analyze_reader_variants.py "results_llm/${TAG}/variants_${MODEL}_seeds2000-2001.jsonl" --out "results_llm/${TAG}/provisional_${MODEL}"
nvidia-smi --query-gpu=memory.used --format=csv
echo "end $(date -u +%FT%TZ)"
