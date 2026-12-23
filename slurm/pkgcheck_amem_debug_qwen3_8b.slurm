#!/bin/bash
# A-Mem package check, debugging run (nice tier; specification approved by the PM on 23 December 2026): Qwen3-8B,
# debugging seed 2003, the first 2 cases, the released A-Mem package (agiresearch/A-mem at commit
# ceffb860f0712bbae97b184d440df62bc910ca8d, MIT licence) against the A-Mem-style store, same model (in-process
# endpoint on 127.0.0.1, reached by the package through OPENAI_BASE_URL) and encoder (all-MiniLM-L6-v2 behind the
# package's Chroma embedding function). Purpose: timing of the package's calls and a first look at agreement.
# Naming rule: the real name needs >= 90% agreement on content events AND >= 90% on link decisions; neighbour
# tag/context rewrites and retrieval overlap are reported separately; the released neighbour-selection quirk is kept.
# Time limit (to be revised from this run): about 3 model calls per message as in the mem0ai check (one evolution call
# of the package when neighbours exist, one of the A-Mem-style side), 567 per case; at 8.2 s per call (slowest measured
# mean, Mem0-style decisions on an A100) 2 cases take 2.6 h; x 1.5 = 3.9 h; + 0.5 h = 4.4 h; + 1 h for the package's
# replies (up to 1,000 tokens, not measured yet) -> 6 h.
# Environment: its own venv (requirements-amem.txt; chromadb conflicts with mem0ai 1.0.0 in venv169), default
# /N/lustre/project/proj-606/rezamb/venv169amem, override with VENV at submission. Offline: telemetry off, Hugging Face
# offline, network guard (llm/package_check_amem.py). Refuses to start without GIT_COMMIT.
# First step: llm/test_package_check_amem.py (mock endpoint, installed package at the pinned commit, offline) must pass.
# Submit from the repository on the login node (A-Mem: --nice=100, PM decision):
#   sbatch --nice=100 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/pkgcheck_amem_debug_qwen3_8b.slurm
#SBATCH --job-name=agm-pkgcheck-amem-debug
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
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
export VENV="${VENV:-/N/lustre/project/proj-606/rezamb/venv169amem}"
source slurm/common_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "== A-Mem package-check tests (mock endpoint, installed package at the pinned commit, offline)"
python llm/test_package_check_amem.py
python llm/package_check_amem.py --model qwen3-8b --mode debug --seed-start 2003 --cases 2 --tag "${TAG:-pkgcheck_amem_debug_qwen3_8b}"
python llm/package_check_amem_summary.py --tag "${TAG:-pkgcheck_amem_debug_qwen3_8b}" --expected-cases 2
echo "end $(date -u +%FT%TZ)"
