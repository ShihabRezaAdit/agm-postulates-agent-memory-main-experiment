#!/bin/bash
# A-Mem package check on the test subset (nice tier; PM specification of 23 December 2026): Qwen3-8B, test seed 1000,
# the first 20 cases of the case list (the same subset as the mem0ai check), the released A-Mem package at commit
# ceffb860f0712bbae97b184d440df62bc910ca8d against the A-Mem-style store, same model and encoder. Job array: 4 tasks x
# 5 cases (task t runs cases t, t+4, ...), one GPU each; a resubmitted task skips cases already complete.
# Gated by the debugging job: submit with --dependency=afterok:<debug job>.
# Summary after all tasks (login node, CPU):
#   python llm/package_check_amem_summary.py --tag pkgcheck_amem_test_qwen3_8b --expected-cases 20
# Time limit per task (to be revised from the debugging run): 5 cases x 567 calls x 8.2 s = 6.5 h; x 1.5 = 9.7 h;
# + 0.5 h = 10.2 h; + 1 h for the unmeasured package replies -> 12 h.
# Environment: venv169amem (VENV overrides); offline; refuses to start without GIT_COMMIT.
# Submit from the repository on the login node (nice tier), after the debugging job:
#   sbatch --nice=100 --dependency=afterok:<debug job id> --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/pkgcheck_amem_test_qwen3_8b.slurm
#SBATCH --job-name=agm-pkgcheck-amem-test
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
echo "commit ${GIT_COMMIT} (changed or untracked files at submission: ${GIT_DIRTY:-unknown})"
export VENV="${VENV:-/N/lustre/project/proj-606/rezamb/venv169amem}"
source slurm/common_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/package_check_amem.py --model qwen3-8b --mode test --seed-start 1000 --cases 20 --shard "${SLURM_ARRAY_TASK_ID}/4" --tag "${TAG:-pkgcheck_amem_test_qwen3_8b}"
echo "end $(date -u +%FT%TZ)"
