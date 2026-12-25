#!/bin/bash
# Reread of the test-seed read contexts of one model with the FROZEN reader (run after the reader is frozen by the
# selection of 23 December 2026 and after this model's run is complete and merged). Array task = one test seed.
# Required at submission: MODEL (e.g. qwen3-8b) and VARIANT (the frozen reader's key in llm_backend.REREAD_VARIANTS).
# If the frozen reader is variant a (the current reader), no reread is needed: the inline rows are its rows.
# Reads every contexts file of MODEL in results_llm/${TAG}/shards (all encoder labels: minilm, none, bge-small).
# Expected time per seed task (42 cases x up to 150 reads = 6,300 reads): summed variants about 1 hour, order-averaged
# lettered variants about 3.5 hours (four passes per read), at about 0.5 s per pass on an H200 (A100 diagnosis: 0.74 s);
# limit 6 hours. Seeds: 1000-1004 (Qwen3-14B: --array=0-1, seeds 1000-1001).
#   sbatch --export=ALL,MODEL=qwen3-8b,VARIANT=<key>,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/reread_main.slurm
# After all tasks, on the login node (CPU, minutes):
#   python llm/reread.py rows --reread results_llm/main/reread_<VARIANT> --variant <VARIANT> \
#       --out results_llm/main/rows_reread_<VARIANT> --inline-rows results_llm/main
#   python llm/table6.py --tag main/rows_reread_<VARIANT>
# KernelWrite v2 (24 December 2026): the KernelWrite (model decides the writes) rows of the main run are superseded
# by the rerun under TAG main_kwv2. Reread the main contexts without that system, and the rerun's contexts with it
# only (SYSTEMS at submission), then build the rows from both (llm/reread.py rows refuses a system read from both):
#   sbatch --export=ALL,MODEL=<m>,VARIANT=<v>,PART=without_kernelwrite,GIT_COMMIT=...,GIT_DIRTY=... slurm/reread_main.slurm
#   sbatch --export=ALL,MODEL=<m>,VARIANT=<v>,TAG=main_kwv2,PART=kernelwrite_only,GIT_COMMIT=...,GIT_DIRTY=... slurm/reread_main.slurm
#   python llm/reread.py rows --model <m> --expect-cases 210 --reread results_llm/main/reread_<v> results_llm/main_kwv2/reread_<v> \
#       --variant <v> --out results_llm/final_<v>_<m> --inline-rows results_llm/main results_llm/main_kwv2
#   python llm/table6.py --tag final_<v>_<m>
# bge-small block (encoder-dependent systems only), after the bge-small run is complete and merged:
#   sbatch --export=ALL,MODEL=<m>,VARIANT=<v>,PART=without_kernelwrite,EMBEDDER=bge-small,GIT_COMMIT=...,GIT_DIRTY=... slurm/reread_main.slurm
#   python llm/reread.py rows --model <m> --embedder bge-small --no-shared --expect-cases 210 --expect-systems "AppendRAG,Mem0-style" \
#       --reread results_llm/main/reread_<v>_bge-small --variant <v> --out results_llm/final_<v>_<m> --inline-rows results_llm/main
#SBATCH --job-name=agm-reread-main
#SBATCH --account=proj-606
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -z "${GIT_COMMIT:-}" ]; then
  echo "GIT_COMMIT is not set: submit with --export=ALL,MODEL=...,VARIANT=...,GIT_COMMIT=\$(git rev-parse HEAD),GIT_DIRTY=\$(git status --porcelain | wc -l)" >&2
  exit 2
fi
: "${MODEL:?set MODEL at submission}" "${VARIANT:?set VARIANT (the frozen reader) at submission}"
source slurm/common_env.sh
TAG="${TAG:-main}"
SEED=$((1000 + ${SLURM_ARRAY_TASK_ID:-0}))
echo "model ${MODEL}, frozen reader ${VARIANT}, seed ${SEED}; commit ${GIT_COMMIT} (changed files at submission: ${GIT_DIRTY:-unknown})"
nvidia-smi --query-gpu=name,memory.total --format=csv
# PART (no commas, so it passes through sbatch --export): without_kernelwrite = the four systems other than
# KernelWrite (model decides the writes); kernelwrite_only = that system alone. SYSTEMS (comma list) also works when
# exported in the shell before sbatch.
case "${PART:-}" in
  without_kernelwrite) SYSTEMS="FullContext,AppendRAG,Mem0-style,KernelWrite with exact writes (upper bound)";;
  kernelwrite_only) SYSTEMS="KernelWrite (model decides the writes)";;
  "") ;;
  *) echo "PART must be without_kernelwrite or kernelwrite_only" >&2; exit 2;;
esac
SYS=(); [ -n "${SYSTEMS:-}" ] && SYS=(--systems "${SYSTEMS}")
# EMBEDDER (25 December 2026): results_llm/main also holds the bge-small runs. EMBEDDER=minilm keeps the minilm cases
# and the encoder-free systems; EMBEDDER=bge-small keeps only the bge-small cases (--no-shared) and writes to
# reread_<VARIANT>_bge-small, so the two blocks never share a reread folder.
OUTDIR="results_llm/${TAG}/reread_${VARIANT}"
if [ -n "${EMBEDDER:-}" ]; then
  SYS+=(--embedder "${EMBEDDER}")
  [ "${EMBEDDER}" = minilm ] || { SYS+=(--no-shared); OUTDIR="${OUTDIR}_${EMBEDDER}"; }
fi
echo "encoder block: ${EMBEDDER:-all labels}; output ${OUTDIR}"
echo "systems: ${SYSTEMS:-all}"
python llm/reread.py read --contexts "results_llm/${TAG}/shards" --model "${MODEL}" --variants "${VARIANT}" --seeds "${SEED}" \
  --test-seeds-ok --label "seed${SEED}" --out "${OUTDIR}" ${SYS[@]+"${SYS[@]}"}
echo "end $(date -u +%FT%TZ)"
