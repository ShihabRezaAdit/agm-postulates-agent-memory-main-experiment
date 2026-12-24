#!/bin/bash
# Diagnosis of malformed KernelWrite (model decides the writes) decisions (PM decision, 23 December 2026, after the
# Phi-4-mini smoke job 4332872: KernelWrite malformed 289/381 = 75.9%, limit 5%). KernelWrite only, debugging seed
# 2002 (not used by any trial, smoke or test run), the first 2 cases (classes direct and indirect), every call's
# prompt, raw output and parse result saved to results_llm/<TAG>/raw/ (never into result rows). Current prompt and
# parser as in the code (since 24 December 2026: KernelWrite v2, pre-fill {"memory": [, 512 tokens, fallback after the
# parser fails). Then llm/analyze_kernel_raw.py classifies the malformed replies (truncation at the 256-token
# limit, empty, no JSON object, wrong keys, more than one JSON object, invalid JSON; flags for code fences and prose
# before or after) with examples, and reports what one candidate uniform parser fix would recover and change.
# MODEL (default phi4-mini) at submission; the same job with MODEL=qwen3-8b or MODEL=llama3.1-8b gives the
# comparison on the current prompt (no KernelWrite raw outputs of either exist on the current prompt).
# Two processes on one H200, one case each. Time limit: the smoke job's 594.9 s per case covered all five systems;
# KernelWrite alone makes about 190 decisions per case at up to 256 tokens: at most about 10 min per case; model load
# 2 min; x 1.5 + 0.5 h -> 1 h.
# KernelWrite v2 validation (PM decision, 24 December 2026): one job per model (qwen3-8b, llama3.1-8b, phi4-mini,
# mistral-7b); gate: at most 5% malformed per model (the job fails otherwise, so arrays can wait on it with afterok).
# Time (v2, up to 512 tokens): about 190 decisions per case, at most about 20 s each with two processes on one GPU:
# about 1.1 h; x 1.5 + 0.5 h -> 2 h.
# Output tag: TAG (default diag_kernelv2_<model>_seed2002); a rerun needs a new tag. Refuses to start without GIT_COMMIT.
# Submit from the repository on the login node (diagnosis, --nice=100):
#   sbatch --nice=100 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/diag_kernel_raw.slurm
#SBATCH --job-name=agm-diag-kernel-raw
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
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
MODEL="${MODEL:-phi4-mini}"
TAG="${TAG:-diag_kernelv2_${MODEL}_seed2002}"
source slurm/common_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "== analysis tests (synthetic replies) and KernelWrite v2 tests (mock)"
python llm/test_analyze_kernel_raw.py
python llm/test_kernel_v2.py
echo "== two debug cases, KernelWrite only, raw outputs saved"
mkdir -p "logs/${SLURM_JOB_ID}-diag"
for k in 0 1; do
  OMP_NUM_THREADS=2 python llm/run_llm.py --mode debug --model "${MODEL}" --embedder minilm \
    --systems "KernelWrite (model decides the writes)" --seed-start 2002 --seeds 1 --per-class 1 --max-cases 2 \
    --shard "${k}/2" --save-raw --tag "${TAG}" > "logs/${SLURM_JOB_ID}-diag/shard${k}of2.log" 2>&1 &
  pids[$k]=$!
  sleep 20
done
fail=0
for k in 0 1; do wait "${pids[$k]}" || { echo "shard ${k} failed; see logs/${SLURM_JOB_ID}-diag/shard${k}of2.log"; fail=1; }; done
tail -n 2 logs/"${SLURM_JOB_ID}"-diag/shard*of2.log
echo "== classification of the KernelWrite decisions"
set -o pipefail
python llm/analyze_kernel_raw.py --raw "results_llm/${TAG}" --model "${MODEL}" --examples 4 --gate 5 \
  --json "results_llm/${TAG}/kernel_raw_report.json" | tee "results_llm/${TAG}/kernel_raw_report.txt" || fail=1
echo "end $(date -u +%FT%TZ)"
exit "${fail}"
