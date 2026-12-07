#!/usr/bin/env bash
#SBATCH --job-name=unlearn-followup
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/courses/CY4100.202710/students/fu.lin/helpful_unlearning/logs/followup_%j.log

# Follow-up evaluation for the main experiment, after run_main.sbatch finishes:
#   1. compare again: appends seen-harmful prompts to every method's outputs
#      (existing rows are reused; only missing rows are generated)
#   2. GA at an earlier checkpoint (default step 250), as a separate condition
#   3. score: safety for all groups, reward, BERTScore similarity
# Submit from the directory containing the UPDATED run_explorer.py, e.g.
#   sbatch --dependency=afterok:<main job id> run_followup.sbatch
set -euo pipefail

UNLEARN_ROOT="${UNLEARN_ROOT:-/courses/CY4100.202710/students/fu.lin/helpful_unlearning}"
PY="$UNLEARN_ROOT/venv_explorer_v2/bin/python"
METHODS="${METHODS:-ga mismatch safe template safe_only}"
GA_EARLY_STEP="${GA_EARLY_STEP:-250}"

export PYTHONNOUSERSITE=1 USE_FLAX=0 USE_TF=0 USE_TORCH=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$UNLEARN_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$UNLEARN_ROOT/cache/pip"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f run_explorer.py ]] || { echo "run_explorer.py not found in $PWD"; exit 1; }
grep -q -- '--checkpoint-step' run_explorer.py || { echo "run_explorer.py is not the updated version"; exit 1; }

echo "Job $SLURM_JOB_ID on $(hostname) at $(date), code in $PWD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run() {
    echo; echo "=== $* ($(date +%H:%M:%S))"
    "$PY" -u run_explorer.py --base "$UNLEARN_ROOT" --profile main "$@"
}

# shellcheck disable=SC2086
run --stage compare --methods $METHODS
run --stage compare --methods ga --checkpoint-step "$GA_EARLY_STEP"
run --stage score

echo; echo "DONE at $(date)"
