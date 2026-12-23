#!/bin/bash
# Benchmark transfer to MEME, smoke job (nice tier; PM decision, 23 December 2026): the first 2 episodes of the frozen
# question set, all four systems (full-context agent, Append-only RAG, Mem0-style, KernelWrite with the model deciding
# the writes), contexts saved, then a reread of those contexts with every reader variant (checks that each variant
# runs on the MEME prompt with the real tokenizer) and the per-episode model seconds (input of the array's time limit).
# Smoke output is never part of the results: the array reruns all 100 episodes under its own tag.
# MODEL (default qwen3-8b; llama3.1-8b if time allows) and EMBEDDER (default minilm) at submission.
# Needs: the frozen question set meme_frozen/meme_questions_v1.json with its .sha256 (committed), and MEME's
# meme_nofiller.json at revision 7d02962893e7274cd76405b537516ecb824dfc9f in MEME_DATA (default below; download
# command in llm/meme_build_questions.py). Refuses to start without GIT_COMMIT.
# Time limit: 2 episodes x about 26 messages = 52 Mem0-style decisions x 8.2 s = 7 min, 52 KernelWrite decisions
# x 4 s = 3.5 min, 32 reads inline and 12 rereads of 32 (at most 4 calls each) under 0.2 s per call = 5 min; model load
# 5 min; total about 0.4 h; x 1.5 + 0.5 h = 1.1 h -> 2 h.
# Submit from the repository on the login node (nice tier):
#   sbatch --nice=200 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/meme_smoke.slurm
#   (Llama: add MODEL=llama3.1-8b to --export)
#SBATCH --job-name=agm-meme-smoke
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
MODEL="${MODEL:-qwen3-8b}"
EMBEDDER="${EMBEDDER:-minilm}"
MEME_DATA="${MEME_DATA:-/N/lustre/project/proj-606/rezamb/meme/meme_nofiller.json}"
TAG="${TAG:-meme_smoke_${MODEL}}"
source slurm/common_env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "== MEME transfer tests (synthetic data, mock model)"
python llm/test_meme_transfer.py
python llm/meme_transfer.py run --model "${MODEL}" --embedder "${EMBEDDER}" --data "${MEME_DATA}" --tag "${TAG}" --max-episodes 2
for V in $(python -c "import sys; sys.path.insert(0, 'llm'); import llm_backend as L; print(' '.join(L.REREAD_VARIANTS))"); do
  python llm/meme_transfer.py reread --contexts "results_llm/${TAG}" --model "${MODEL}" --variant "${V}" --out "results_llm/${TAG}/reread"
done
python - "${TAG}" "${MODEL}" <<'PY'
import csv, glob, sys
rows = []
for p in glob.glob(f"results_llm/{sys.argv[1]}/meme_episodes_{sys.argv[2]}_*.csv"):
    rows += list(csv.DictReader(open(p)))
tot = {}
for r in rows:
    t = tot.setdefault(r["system"], [0, 0.0, 0, 0])
    t[0] += 1; t[1] += float(r["llm_seconds"]); t[2] += int(r["decisions"]); t[3] += int(r["bad_json"])
for s, (n, sec, d, b) in sorted(tot.items()):
    print(f"{s}: episodes {n}, model seconds per episode {sec / n:.1f}, decisions {d}, malformed {b}")
print(f"model seconds per episode, all systems: {sum(t[1] for t in tot.values()) / max(1, max(t[0] for t in tot.values())):.1f}")
PY
echo "end $(date -u +%FT%TZ)"
