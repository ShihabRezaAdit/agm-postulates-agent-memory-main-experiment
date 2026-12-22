#!/bin/bash
# Timed trial run on ARCC2: Qwen3-8B (thinking off), all-MiniLM-L6-v2, all five systems,
# debugging seed 2000, one case per input class (7 cases). Purpose: seconds per call, parse rates,
# calls per case and GPU memory. Never touches the test seeds 1000-1004.
#SBATCH --job-name=agm-trial-qwen3-8b
#SBATCH --account=proj-606
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${HF_TOKEN:?Set HF_TOKEN in your shell (export HF_TOKEN=...) before sbatch; it is passed to the job as an environment variable}"
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-/N/lustre/project/proj-606/rezamb/hf_cache}"
export PYTHONHASHSEED=0
# The system python3 on ARCC2 is 3.6.8; the venv was built with this module, which must be loaded first.
module load python/3.11.11
source "${VENV:-/N/lustre/project/proj-606/rezamb/venv169}/bin/activate"

echo "job ${SLURM_JOB_ID} on $(hostname) start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers, sentence_transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'sentence-transformers', sentence_transformers.__version__)"

python llm/run_llm.py --mode debug --model qwen3-8b --embedder minilm --seed-start 2000 --seeds 1 --per-class 1 --tag trial

python llm/table6.py --tag trial --expected-cases 7
python - <<'PY'
import csv, glob, statistics as st
for p in sorted(glob.glob("results_llm/trial/calls_*.csv")):
    rows = list(csv.DictReader(open(p)))
    for kind in ("decision", "question", "probe"):
        s = [float(r["seconds"]) for r in rows if r["kind"] == kind]
        if s:
            print(f"{p.split('/')[-1]} {kind}: calls {len(s)}, mean s/call {st.mean(s):.3f}, median {st.median(s):.3f}, max {max(s):.3f}")
PY
nvidia-smi --query-gpu=memory.used --format=csv
echo "end $(date -u +%FT%TZ)"
