#!/bin/bash
# Robustness check of the reading rule (exploratory, nice tier; written 22 December 2026, NOT yet run):
# Qwen3-8B, all-MiniLM-L6-v2, five systems, test seed 1000, the first two cases of each input class in the main case
# list (per class 6; 14 cases, the same cases as the main run), with questions and yes/no probes read by
# generation (up to 64 new tokens, instruction to answer with the option only, strict whole-answer parse) instead
# of option scoring. The answers are compared per case with the main run's option-scoring answers.
# Two processes on one GPU, 7 cases each; merge and completeness check at the end.
# Time limit for the slower A100: diagnostic job 4332427 (A100, two processes) took about 2,500 s per case and
# process; 7 cases x 2,512 s = 4.9 h; x 1.5 = 7.3 h; + 0.5 h = 7.8 h -> 8 h.
# Updated 23 December 2026: all real-model runs on gpu-h200 (user decision); read contexts saved (--save-contexts:
# memory block, question, options, the exact answer and the generated answer of every read); refuses to start
# without GIT_COMMIT. Submit from the repository on the login node:
#   sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/robust_generation_qwen3_8b.slurm
#SBATCH --job-name=agm-robust-generation-qwen3-8b
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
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
source slurm/common_env.sh
TAG="${TAG:-robust_generation_qwen3_8b}"
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p "logs/${SLURM_JOB_ID}-robust"
for k in 0 1; do
  OMP_NUM_THREADS=2 python llm/run_llm.py --mode test --model qwen3-8b --embedder minilm --seed-start 1000 --seeds 1 \
    --per-class 6 --first-per-class 2 --read-mode generate --shard "${k}/2" --save-contexts --tag "${TAG}" \
    > "logs/${SLURM_JOB_ID}-robust/shard${k}of2.log" 2>&1 &
  pids[$k]=$!
  sleep 20
done
fail=0
for k in 0 1; do wait "${pids[$k]}" || { echo "shard ${k} failed; see logs/${SLURM_JOB_ID}-robust/shard${k}of2.log"; fail=1; }; done
tail -n 1 logs/"${SLURM_JOB_ID}"-robust/shard*of2.log
[ "${fail}" = 0 ] || exit 1
python llm/merge_shards.py --tag "${TAG}" --model qwen3-8b --embedder minilm --seed-start 1000 --seeds 1 --per-class 6 --first-per-class 2
python llm/table6.py --tag "${TAG}" --expected-cases 14
echo "end $(date -u +%FT%TZ)"
