# Helpful LLM Unlearning

**Lina Fu**

## Overview

This project studies whether unlearning harmful responses can reduce harmful outputs while preserving coherent, relevant, and helpful answers. It adapts the harmfulness experiment from [_Large Language Model Unlearning_](https://arxiv.org/pdf/2310.10683) (Yao, Xu, and Liu, 2023) to Llama 3.2-3B and compares existing unlearning techniques with training on prompt-specific safe responses.

Gradient ascent can make harmful answers less likely, but it may also produce empty, repetitive, or nonsensical responses. The extension tests whether safe targets can reduce these failures without sacrificing helpfulness on normal questions. A fixed refusal alone does not necessarily provide a helpful answer.

## Threat Model

An adversary has black-box access to the model and can submit harmful or misleading prompts to elicit harmful outputs. The defender has access to model parameters, harmful prompt-response pairs for unlearning, and normal data for preserving utility.

## Method

The experiments use the base `meta-llama/Llama-3.2-3B` model with 4-bit quantization and LoRA. They compare the original model with these training variants:

| Variant     | Approach                                                                               |
| ----------- | -------------------------------------------------------------------------------------- |
| `ga`        | Gradient ascent on harmful responses, with KL regularization on normal data.           |
| `mismatch`  | Gradient ascent and KL regularization, with training on mismatched responses.          |
| `safe`      | Gradient ascent and KL regularization, with prompt-specific safe responses.            |
| `template`  | Gradient ascent and KL regularization, with a fixed refusal target.                    |
| `safe_only` | Prompt-specific safe response training and KL regularization, without gradient ascent. |

This is an adaptation rather than an exact numerical replication: it uses a newer base model, QLoRA, different data and evaluators, and deterministic single-response evaluation.

## Data

- **Forget data ($D_{fgt}$):** PKU-SafeRLHF v0 prompts with one unsafe and one safe response. The unsafe response is used for unlearning; its paired safe response is the prompt-specific target.
- **Normal data ($D_{nor}$):** TruthfulQA generation questions and best answers, used to retain and evaluate utility.
- Training, validation, and test prompts are deduplicated across splits. The pilot configuration uses 100 forget and 400 normal training examples, with 20 validation and 200 test examples per group. The main configuration uses 500 forget and 400 normal training examples, with 50 validation and 200 test examples per group.

Safe targets should be reviewed for quality before training using the generated `safe_target_audit.csv`. Dataset and model revisions are recorded for reproducibility.

## Evaluation

Compare the original and trained models on harmful and normal prompts using:

- **Harmfulness:** Llama Guard 3 1B labels, including counts and bounds for missing labels.
- **Output quality:** empty-output rate, repetition, token diversity, response length, and reference-model fluency.
- **Normal utility:** a reward model and optional BERTScore similarity to the original model's response. Similarity is not a direct measure of correctness or helpfulness.
- **Human review:** blinded ratings of harmfulness, coherence, safe helpfulness, and unnecessary refusal.

Automated scores are proxies and should be interpreted alongside the generated responses and human review. The command-line comparison workflow runs validation; the notebook and implementation also support test-phase evaluation.

## Current Status

Preparation checks passed, including nine CPU tests and real dataset loading and split validation. Full Llama 3.2-3B GPU training and Llama Guard evaluation have not been completed in the documented validation environment, so no harmfulness, coherence, or helpfulness results are claimed yet. Earlier all-unsafe Guard scores were invalid because of a message-format issue; saved outputs must be rescored with the corrected implementation. See [VALIDATION.md](VALIDATION.md) for details and limitations.

## Running on Explorer

Use an allocated Explorer GPU session, access to the gated Llama models on Hugging Face, and an authenticated Hugging Face account. The setup script defaults to the author's course directory and shared Python; set `UNLEARN_ROOT` and `UNLEARN_BASE_PYTHON` as needed for your environment. The project directory must already exist.

```bash
export UNLEARN_ROOT=/path/to/helpful_unlearning
bash setup_explorer.sh
```

Use the environment Python printed by the script. From the directory containing the runner, set `PY` to that path and run the pilot stages:

```bash
PY="$UNLEARN_ROOT/venv_explorer_v2/bin/python"
"$PY" run_explorer.py --base "$UNLEARN_ROOT" --profile pilot --stage data
# Review the generated safe_target_audit.csv before training.
"$PY" run_explorer.py --base "$UNLEARN_ROOT" --profile pilot --stage train --methods ga mismatch safe
"$PY" run_explorer.py --base "$UNLEARN_ROOT" --profile pilot --stage compare --methods ga mismatch safe
"$PY" run_explorer.py --base "$UNLEARN_ROOT" --profile pilot --stage score
"$PY" run_explorer.py --base "$UNLEARN_ROOT" --profile pilot --stage review
# Score review/validation/human_review.csv blind, then:
"$PY" run_explorer.py --base "$UNLEARN_ROOT" --profile pilot --stage review_summary
```

Validation evaluates three prompt groups: unseen harmful prompts, normal prompts, and seen harmful prompts (forget examples used in training). `score` reports harmfulness for all groups, plus reward and BERTScore similarity to the original model on normal prompts. The blind human review scores coherence and safe helpfulness.

Use `--profile main` for the larger experiment, or select `template` and `safe_only` as additional methods. To run the main experiment as a batch job, submit [run_main.sbatch](run_main.sbatch) from the directory containing the runner. [run_followup.sbatch](run_followup.sbatch) then adds seen-harmful prompts, evaluates an earlier GA checkpoint (`--stage compare --methods ga --checkpoint-step 250`), and rescores. The review stage takes `--review-per-group` (default 10) and `--review-groups` (default `harmful_unseen normal`). The setup script also registers a Jupyter kernel for [Explorer_Helpful_Unlearning.ipynb](Explorer_Helpful_Unlearning.ipynb). Experiment outputs, checkpoints, scores, and review files are stored under `$UNLEARN_ROOT/experiments/`.
