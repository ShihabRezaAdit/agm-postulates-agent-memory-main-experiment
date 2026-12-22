#!/bin/bash
# Diagnosis of unparsed answers and malformed write decisions: Qwen3-8B, all-MiniLM-L6-v2, all five systems,
# debugging seed 2001 (not the trial's seed 2000), the first 2 cases (classes direct and indirect), with every
# call's prompt, raw output and parse result saved to results_llm/<TAG>/raw/ (never into the result rows).
# Two processes on one H200, one case each. Expected run time 15-25 minutes (trial: 10-19 minutes per case on one
# process); time limit 50 minutes. Prints the chat-template check and a summary of the failure types at the end.
# Output tag: TAG (default diag_raw_seed2001); a rerun needs a new tag.
#SBATCH --job-name=agm-diag-raw-qwen3-8b
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/common_env.sh
TAG="${TAG:-diag_raw_seed2001}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

echo "== chat template check"
python llm/check_chat_template.py --model qwen3-8b || echo "chat template check reported a problem (see above)"

echo "== two debug cases with raw outputs"
mkdir -p "logs/${SLURM_JOB_ID}-diag"
for k in 0 1; do
  OMP_NUM_THREADS=2 python llm/run_llm.py --mode debug --model qwen3-8b --embedder minilm --seed-start 2001 --seeds 1 \
    --per-class 1 --max-cases 2 --shard "${k}/2" --save-raw --tag "${TAG}" > "logs/${SLURM_JOB_ID}-diag/shard${k}of2.log" 2>&1 &
  pids[$k]=$!
  sleep 20
done
fail=0
for k in 0 1; do wait "${pids[$k]}" || { echo "shard ${k} failed; see logs/${SLURM_JOB_ID}-diag/shard${k}of2.log"; fail=1; }; done
tail -n 2 logs/"${SLURM_JOB_ID}"-diag/shard*of2.log

echo "== failure summary"
python llm/raw_summary.py --tag "${TAG}" --examples 4 | tee "results_llm/${TAG}/raw_summary.txt"
echo "raw files:"; ls -l "results_llm/${TAG}/raw/"
nvidia-smi --query-gpu=memory.used --format=csv
echo "end $(date -u +%FT%TZ)"
exit "${fail}"
