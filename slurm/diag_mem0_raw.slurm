#!/bin/bash
# Diagnosis of malformed Mem0-style decisions (explanation for the paper; the released prompt and parser stay as they
# are; requested 25 December 2026 after Llama-3.1-8B's main run showed 54.3% malformed Mem0-style decisions, Qwen3-8B's
# trial 0%). Mem0-style only, debugging seed 2002 (no test seed), the first 2 cases, encoder all-MiniLM-L6-v2, every
# call's prompt, raw output and parse result saved to results_llm/<TAG>/raw/; then llm/analyze_mem0_raw.py classifies
# the replies the released parser rejects (truncated at 2,000 tokens, empty, code instead of JSON, JSON with text
# around it, no JSON object, invalid JSON) with examples. MODEL (default llama3.1-8b; qwen3-8b for the comparison).
# Two processes on one H200, one case each. Time: about 190 decisions per case at up to 2,000 tokens; at most about
# 30 s each with two processes on one GPU: 1.6 h; x 1.5 + 0.5 h -> 3 h.
# Output tag: TAG (default diag_mem0_<model>_seed2002). Refuses to start without GIT_COMMIT.
#   sbatch --nice=100 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/diag_mem0_raw.slurm
#SBATCH --job-name=agm-diag-mem0-raw
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
echo "commit ${GIT_COMMIT} (changed or untracked files at submission: ${GIT_DIRTY:-unknown})"
MODEL="${MODEL:-llama3.1-8b}"
TAG="${TAG:-diag_mem0_${MODEL}_seed2002}"
source slurm/common_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/test_analyze_mem0_raw.py
mkdir -p "logs/${SLURM_JOB_ID}-diag"
for k in 0 1; do
  OMP_NUM_THREADS=2 python llm/run_llm.py --mode debug --model "${MODEL}" --embedder minilm --systems "Mem0-style" \
    --seed-start 2002 --seeds 1 --per-class 1 --max-cases 2 --shard "${k}/2" --save-raw --tag "${TAG}" \
    > "logs/${SLURM_JOB_ID}-diag/shard${k}of2.log" 2>&1 &
  pids[$k]=$!
  sleep 20
done
fail=0
for k in 0 1; do wait "${pids[$k]}" || { echo "shard ${k} failed; see logs/${SLURM_JOB_ID}-diag/shard${k}of2.log"; fail=1; }; done
tail -n 2 logs/"${SLURM_JOB_ID}"-diag/shard*of2.log
python llm/analyze_mem0_raw.py --raw "results_llm/${TAG}" --model "${MODEL}" --examples 4 \
  --json "results_llm/${TAG}/mem0_raw_report.json" | tee "results_llm/${TAG}/mem0_raw_report.txt" || fail=1
echo "end $(date -u +%FT%TZ)"
exit "${fail}"
