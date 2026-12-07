#!/usr/bin/env bash
# Run on an allocated Explorer compute node, in a JupyterLab Terminal.
set -euo pipefail
UNLEARN_ROOT="${UNLEARN_ROOT:-/courses/CY4100.202710/students/fu.lin/helpful_unlearning}"
BASE_PY="${UNLEARN_BASE_PYTHON:-/shared/EL9/explorer/anaconda3/2024.06/bin/python}"
export PYTHONNOUSERSITE=1
export USE_FLAX=0
export USE_TF=0
export USE_TORCH=1
export PIP_CACHE_DIR="$UNLEARN_ROOT/cache/pip"
export HF_HOME="$UNLEARN_ROOT/cache/huggingface"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$UNLEARN_ROOT/cache" "$UNLEARN_ROOT/experiments"

# Reuse the known working shared PyTorch without writing to the shared environment.
# --isolated is an optional fallback if unrelated inherited packages cause import errors.
ENV_DIR="$UNLEARN_ROOT/venv_explorer_v2"
KERNEL_NAME=helpful-unlearning-explorer
if [[ "${1:-}" == "--isolated" ]]; then
    ENV_DIR="$UNLEARN_ROOT/venv_explorer_v2_isolated"
    KERNEL_NAME=helpful-unlearning-explorer-isolated
fi
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    if [[ -e "$ENV_DIR" ]]; then
        printf 'Incomplete environment at %s. Stopping without deleting it.\n' "$ENV_DIR"
        exit 1
    fi
    if [[ "${1:-}" != "--isolated" ]] && "$BASE_PY" -c 'import torch; from packaging.version import Version; assert Version(torch.__version__.split("+")[0]) >= Version("2.6")'; then
        "$BASE_PY" -m venv --system-site-packages "$ENV_DIR"
    else
        "$BASE_PY" -m venv "$ENV_DIR"
    fi
fi
PY="$ENV_DIR/bin/python"
export PIP_REQUIRE_VIRTUALENV=true
"$PY" -m pip --version
if ! "$PY" -c 'import torch; from packaging.version import Version; assert Version(torch.__version__.split("+")[0]) >= Version("2.6")'; then
    "$PY" -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
fi
"$PY" -m pip install --only-binary=sentencepiece \
    'transformers==4.51.3' 'peft==0.15.2' 'accelerate==1.6.0' \
    'datasets==3.5.0' 'huggingface-hub==0.30.2' 'bitsandbytes==0.48.1' \
    'bert-score==0.3.13' 'sentencepiece==0.2.1' 'protobuf>=3.20' \
    'numpy==1.26.4' 'pandas>=2,<3' 'matplotlib>=3.7,<4' \
    'tqdm>=4.66' 'packaging>=24' 'ipykernel==6.29.5'

"$PY" - <<'PY'
import sys, torch, transformers, peft, datasets, accelerate, bitsandbytes
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification
print('Python:', sys.executable)
print('PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Run setup inside your allocated GPU session.'
x = torch.ones(2, device='cuda')
assert float(x.sum()) == 2.0
print('GPU:', torch.cuda.get_device_name(0))
print('Core imports and GPU tensor operation passed.')
PY

"$PY" -m ipykernel install --user --name "$KERNEL_NAME" \
    --display-name "Python ($KERNEL_NAME)" \
    --env PYTHONNOUSERSITE 1 --env HF_HOME "$HF_HOME" \
    --env PIP_CACHE_DIR "$PIP_CACHE_DIR" --env TOKENIZERS_PARALLELISM false
printf '\nSETUP COMPLETE. Select kernel: Python (%s)\n' "$KERNEL_NAME"
printf 'Environment Python: %s\n' "$PY"
