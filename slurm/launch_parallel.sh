#!/bin/bash
# Runs one model and one encoder over disjoint case shards, one shard per process, P processes per GPU.
# Two uses:
#  - one job with G GPUs (TASKS=1): G x P shards, then the merge (llm/merge_shards.py);
#  - one task of a Slurm job array (slurm/array_*.slurm): TASKS array tasks share N = TASKS x G x P shards; task t
#    runs the shards k with k mod TASKS = t on its own GPU(s) and does not merge (MERGE=0); the merge runs once,
#    after every task has finished.
# Also runs on a laptop with the mock model (no GPU needed).
#
# Required: MODEL EMBEDDER MODE SEED_START SEEDS TAG
# Optional: PER_CLASS (6), P (1), G (number of visible GPUs), TASKS (1), TASK_INDEX (SLURM_ARRAY_TASK_ID or 0),
#           MERGE (1 if TASKS=1, else 0), SYSTEMS (all), STAGGER (seconds between process starts, 0),
#           THREADS (OpenMP threads per process; default SLURM_CPUS_PER_TASK / processes, at least 1),
#           SAVE_CONTEXTS (1: run_llm.py --save-contexts, every read context saved for rereading; default 0),
#           ENC_LABELS (encoder labels this run writes, for the timing record; default "<EMBEDDER>,none"; set it to
#           "<EMBEDDER>" when SYSTEMS lists only encoder-dependent systems, as the bge-small arrays do)
# Every process logs to logs/<job>-<model>-<encoder>/; finished rows are kept and never rerun on resubmission.
# After the shards finish, llm/task_timing.py records the measured seconds per call of this task's calls.
set -euo pipefail
: "${MODEL:?}" "${EMBEDDER:?}" "${MODE:?}" "${SEED_START:?}" "${SEEDS:?}" "${TAG:?}"
PER_CLASS="${PER_CLASS:-6}"; P="${P:-1}"; SYSTEMS="${SYSTEMS:-all}"; STAGGER="${STAGGER:-0}"
EXTRA=(); [ "${SAVE_CONTEXTS:-0}" = 1 ] && EXTRA+=(--save-contexts)
ENC_LABELS="${ENC_LABELS:-${EMBEDDER},none}"
TASKS="${TASKS:-1}"; TASK_INDEX="${TASK_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
if [ "${TASKS}" = 1 ]; then MERGE="${MERGE:-1}"; else MERGE="${MERGE:-0}"; fi
if [ "${TASK_INDEX}" -lt 0 ] || [ "${TASK_INDEX}" -ge "${TASKS}" ]; then
  echo "task index ${TASK_INDEX} outside 0..$((TASKS - 1)) (TASKS=${TASKS})" >&2; exit 1
fi
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPUS=(); for ((g = 0; g < ${G:-1}; g++)); do GPUS+=("$g"); done
fi
G="${G:-${#GPUS[@]}}"
if [ "${G}" -lt 1 ] || [ "${G}" -gt "${#GPUS[@]}" ]; then
  echo "G=${G} but ${#GPUS[@]} GPU(s) visible (${CUDA_VISIBLE_DEVICES:-none})" >&2; exit 1
fi
N=$((TASKS * G * P))
MINE=(); for ((k = TASK_INDEX; k < N; k += TASKS)); do MINE+=("$k"); done      # this task's shards
NP=${#MINE[@]}
THREADS="${THREADS:-$(( ${SLURM_CPUS_PER_TASK:-$NP} / NP ))}"; [ "${THREADS}" -ge 1 ] || THREADS=1
JOBNAME="${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}"; JOBNAME="${JOBNAME:-${SLURM_JOB_ID:-local}}"
LOGDIR="logs/${JOBNAME}-${MODEL}-${EMBEDDER}"
mkdir -p "${LOGDIR}"
SHARDLIST="$(IFS=,; echo "${MINE[*]}")"
echo "launch: model ${MODEL}, encoder ${EMBEDDER}, mode ${MODE}, seeds ${SEED_START}+${SEEDS}, per class ${PER_CLASS};" \
     "task ${TASK_INDEX} of ${TASKS}, G ${G} (GPUs ${GPUS[*]:0:${G}}), P ${P}: shards ${SHARDLIST} of ${N}, ${THREADS} thread(s) each, logs ${LOGDIR}"
SNAP="${LOGDIR}/timing_snapshot.json"
python llm/task_timing.py snapshot --tag "${TAG}" --model "${MODEL}" --shards "${SHARDLIST}" --of "${N}" --file "${SNAP}" --encoders "${ENC_LABELS}"
T0=$(date +%s)
pids=()
for ((i = 0; i < NP; i++)); do
  k="${MINE[$i]}"; gpu="${GPUS[$((i % G))]}"
  CUDA_VISIBLE_DEVICES="${gpu}" OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}" \
    python llm/run_llm.py --mode "${MODE}" --model "${MODEL}" --embedder "${EMBEDDER}" --systems "${SYSTEMS}" \
      --seed-start "${SEED_START}" --seeds "${SEEDS}" --per-class "${PER_CLASS}" --tag "${TAG}" --shard "${k}/${N}" ${EXTRA[@]+"${EXTRA[@]}"} \
      > "${LOGDIR}/shard${k}of${N}.log" 2>&1 &
  pids+=("$!")
  echo "shard ${k}/${N} on GPU ${gpu}: pid $!"
  [ "${STAGGER}" = 0 ] || sleep "${STAGGER}"
done
fail=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "shard ${MINE[$i]}/${N} FAILED; see ${LOGDIR}/shard${MINE[$i]}of${N}.log" >&2; fail=1
  fi
done
T1=$(date +%s)
for k in "${MINE[@]}"; do tail -n 1 "${LOGDIR}/shard${k}of${N}.log"; done
python llm/task_timing.py report --tag "${TAG}" --model "${MODEL}" --shards "${SHARDLIST}" --of "${N}" --file "${SNAP}" \
  --processes "$((NP / G))" --start "${T0}" --end "${T1}" --encoders "${ENC_LABELS}"
if [ "${fail}" != 0 ]; then
  echo "at least one shard failed; resubmit to resume (finished rows are kept)" >&2; exit 1
fi
if [ "${MERGE}" = 1 ]; then
  python llm/merge_shards.py --tag "${TAG}" --model "${MODEL}" --embedder "${EMBEDDER}" --systems "${SYSTEMS}" \
    --seed-start "${SEED_START}" --seeds "${SEEDS}" --per-class "${PER_CLASS}"
else
  echo "no merge in this task; after all tasks finish run llm/merge_shards.py (see README)"
fi
echo "end $(date -u +%FT%TZ)"
