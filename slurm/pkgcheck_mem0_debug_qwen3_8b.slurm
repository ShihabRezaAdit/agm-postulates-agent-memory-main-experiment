#!/bin/bash
# Package check, debugging run: Qwen3-8B, debugging seed 2003, the first 2 cases (about 189 messages each), the
# released mem0ai 1.0.0 against the Mem0-style store, same model (in-process endpoint on 127.0.0.1) and encoder
# (all-MiniLM-L6-v2). Purpose: timing of the package's calls and a first look at agreement and disagreements.
# Time limit: about 3 model calls per message (package fact extraction and update, one Mem0-style decision), 567 per
# case; at 8.2 s per call (slowest measured mean: Mem0-style decisions, diagnostic job 4332427 on an A100 with two
# processes) 2 cases take 2.6 h; x 1.5 = 3.9 h; + 0.5 h = 4.4 h; + 1 h because the package's replies (released limit
# 2,000 tokens, every retrieved memory listed) are not measured yet -> 6 h.
#   sbatch slurm/pkgcheck_mem0_debug_qwen3_8b.slurm            (gpu-h200)
#   sbatch --partition=gpu-a100 slurm/pkgcheck_mem0_debug_qwen3_8b.slurm
# Offline: telemetry off, Hugging Face offline, network guard (llm/package_check_mem0.py); needs mem0ai 1.0.0 in the
# venv (requirements-package-check.txt) and the model and encoder in the Hugging Face cache.
#SBATCH --job-name=agm-pkgcheck-mem0-debug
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
source slurm/common_env.sh
python -c "import importlib.metadata as m; v = m.version('mem0ai'); assert v == '1.0.0', 'mem0ai ' + v + ' installed, the plan fixes 1.0.0'; print('mem0ai', v)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python llm/package_check_mem0.py --model qwen3-8b --mode debug --seed-start 2003 --cases 2 --tag "${TAG:-pkgcheck_mem0_debug_qwen3_8b}"
python llm/package_check_summary.py --tag "${TAG:-pkgcheck_mem0_debug_qwen3_8b}" --expected-cases 2
echo "end $(date -u +%FT%TZ)"
