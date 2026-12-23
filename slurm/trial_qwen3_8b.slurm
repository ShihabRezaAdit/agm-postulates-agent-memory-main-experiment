#!/bin/bash
# Timed trial run on ARCC2: Qwen3-8B (thinking off), all-MiniLM-L6-v2, all five systems,
# debugging seed 2000, one case per input class (7 cases). Purpose: seconds per call, parse rates,
# calls per case and GPU memory. Never touches the test seeds 1000-1004.
# Output tag: TAG (default trial). A rerun needs a new tag, because finished rows are never rerun:
#   sbatch --export=ALL,TAG=trial_after_fix slurm/trial_qwen3_8b.slurm
# One system only: SYSTEMS (comma-separated names, default all), e.g.
#   sbatch --export=ALL,TAG=trial_mem0_released,SYSTEMS=Mem0-style slurm/trial_qwen3_8b.slurm
# Partition: gpu-h200 by default; on an A100: sbatch --partition=gpu-a100 --export=ALL,TAG=... slurm/trial_qwen3_8b.slurm
# Time limit set for the slower A100: diagnostic job 4332427 (A100, two processes on one GPU) took about 2,500 s per
# case and process; 7 cases x 2,512 s = 4.9 h; x 1.5 = 7.3 h; + 0.5 h for loading = 7.8 h -> 8 h.
# Answers are read by option scoring (default --read-mode score). The job ends with a pass/fail line: every system
# must have at most 5% unparsed answers and at most 5% malformed write decisions.
#SBATCH --job-name=agm-trial-qwen3-8b
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --export=ALL

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/common_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers, sentence_transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'sentence-transformers', sentence_transformers.__version__)"

python llm/run_llm.py --mode debug --model qwen3-8b --embedder minilm --seed-start 2000 --seeds 1 --per-class 1 --tag "${TAG:-trial}" --systems "${SYSTEMS:-all}"

python llm/table6.py --tag "${TAG:-trial}" --expected-cases 7
python - <<'PY'
import csv, glob, os, statistics as st
for p in sorted(glob.glob("results_llm/" + os.environ.get("TAG", "trial") + "/calls_*.csv")):
    rows = list(csv.DictReader(open(p)))
    for kind in ("decision", "question", "probe"):
        s = [float(r["seconds"]) for r in rows if r["kind"] == kind]
        if s:
            print(f"{p.split('/')[-1]} {kind}: calls {len(s)}, mean s/call {st.mean(s):.3f}, median {st.median(s):.3f}, max {max(s):.3f}")
PY
nvidia-smi --query-gpu=memory.used --format=csv
python - <<'PY'
import csv, os
p = os.path.join("results_llm", os.environ.get("TAG", "trial"), "table6.csv")
rows = list(csv.DictReader(open(p)))
bad = []
for r in rows:
    for k in ("unparsed_pct", "malformed_decision_pct"):
        v = r.get(k, "")
        if v not in ("", "None") and float(v) > 5.0:
            bad.append(f"{r['system']} ({r['encoder']}): {k} = {float(v):.1f}%")
print("TRIAL PASSES: every system at most 5% unparsed answers and 5% malformed decisions" if not bad else "TRIAL FAILS: " + "; ".join(bad))
PY
echo "end $(date -u +%FT%TZ)"
