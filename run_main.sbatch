#!/usr/bin/env bash
#SBATCH --job-name=unlearn-main
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/courses/CY4100.202710/students/fu.lin/helpful_unlearning/logs/main_%j.log

# Main experiment: data -> train (all methods) -> compare -> score on validation.
# Submit from the directory containing run_explorer.py:  sbatch run_main.sbatch
# Safe to resubmit if it times out: training resumes from the last saved
# checkpoint (every 50 updates) and generation resumes row by row.
# Test-set evaluation is deliberately NOT run here; run it once, at the end.
set -euo pipefail

UNLEARN_ROOT="${UNLEARN_ROOT:-/courses/CY4100.202710/students/fu.lin/helpful_unlearning}"
PY="$UNLEARN_ROOT/venv_explorer_v2/bin/python"
METHODS="${METHODS:-ga mismatch safe template safe_only}"

export PYTHONNOUSERSITE=1 USE_FLAX=0 USE_TF=0 USE_TORCH=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$UNLEARN_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$UNLEARN_ROOT/cache/pip"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f run_explorer.py ]] || { echo "run_explorer.py not found in $PWD"; exit 1; }

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run() {
    echo; echo "=== $* ($(date +%H:%M:%S))"
    "$PY" -u run_explorer.py --base "$UNLEARN_ROOT" --profile main "$@"
}

run --stage data
# One method per call so each finished method is visible in the log.
for m in $METHODS; do
    run --stage train --methods "$m"
done
# shellcheck disable=SC2086
run --stage compare --methods $METHODS
run --stage score

echo; echo "DONE at $(date)"
