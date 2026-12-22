# Sourced by every job script after `cd "${SLURM_SUBMIT_DIR}"`. Sets up the environment of a real-model job.
# HF_TOKEN: taken from the environment (passed by --export=ALL); if it is unset, read from ~/.hf_token with all
# whitespace removed. The token is never printed.
if [ -z "${HF_TOKEN:-}" ]; then
  if [ -r "${HOME}/.hf_token" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "${HOME}/.hf_token")"
    export HF_TOKEN
  fi
fi
if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN is not set and ~/.hf_token is missing or empty; gated models (Llama-3.1-8B-Instruct) cannot load" >&2
  exit 1
fi
export HF_HOME="${HF_HOME:-/N/lustre/project/proj-606/rezamb/hf_cache}"
export PYTHONHASHSEED=0
# keeps the numeric behaviour of Triton kernels fixed across Triton versions
export TRITON_DEFAULT_FP_FUSION=1
# The system python3 on ARCC2 is 3.6.8; the venv was built with this module, which must be loaded first.
module load python/3.11.11
source "${VENV:-/N/lustre/project/proj-606/rezamb/venv169}/bin/activate"
echo "job ${SLURM_JOB_ID:-none} on $(hostname) start $(date -u +%FT%TZ)"
