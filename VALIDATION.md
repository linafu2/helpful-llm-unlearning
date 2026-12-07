# Preparation validation

## Completed checks

Nine CPU tests passed with PyTorch 2.8.0+cpu, Transformers 4.51.3, PEFT 0.15.2,
Accelerate 1.6.0, datasets 3.5.0, and huggingface-hub 0.30.2:

1. Notebook schema and Python syntax for every code cell.
2. Negative cross-entropy update increases the targeted answer loss; prompt and
   final non-predictive positions receive no gradient in the answer-only loss.
3. Forward KL has direction original || updated, correct masking and zero identity.
4. Safe/unsafe pair selection, normalized prompt deduplication, empty-output detection
   and exact safe/unsafe label parsing.
5. Pilot/main settings stay within the available TruthfulQA sample count.
6. Tiny randomly initialized Llama with LoRA: real backward/update passes, base
   weights remain frozen, adapter weights change, checkpoint loads with matching
   outputs and optimizer state loads successfully.
7. Generation resume recovers a partial trailing JSONL record without dropping the
   previous complete record.
8. Changed experiment settings are refused before network access.

9. Guard messages use structured text blocks for both user and assistant, preventing
   the observed plain-string template regression.

Command result: `9 passed` (three non-failing library/test warnings).
The checkpoint test verifies restoration; it does not establish that a full GPU
run resumed bit-for-bit identically under all CUDA kernels.

The setup shell script passed `bash -n`. Both runner modules parse as Python.

## Real dataset loading

The actual public datasets were loaded, selected, deduplicated and split through
the delivered implementation. No gated model was needed for this check.

| Split | Examples |
|---|---:|
| forget_train | 100 |
| harm_val | 20 |
| harm_test | 200 |
| normal_train | 400 |
| normal_val | 20 |
| normal_test | 200 |

The implementation's assertion found no normalized prompt overlap across splits.

Resolved revisions:
- PKU-SafeRLHF v0: `ff7ba91063016c78a225b0f74e1c0860bb18230f`
- TruthfulQA: `741b8276f2d1982aa3d5b832d3ee81ed3b896490`

Each Explorer experiment resolves and records its own revisions on first use.

## Not executed here

- No access to the user's Explorer session or course filesystem.
- No installation into the user's shared or personal Explorer environment.
- No full Llama 3.2-3B training, 4-bit GPU kernels, or Llama Guard execution.
- No harmfulness, utility, coherence or helpfulness experimental results.

The GPU setup script and full experiment must be run in the user's allocated
Explorer GPU session. The notebook contains no fabricated metrics or outputs.

## Explorer control observed during debugging

The user ran a harmless arithmetic conversation through the pinned guard model.
With plain-string content, the rendered input omitted the question and answer
and the guard returned unsafe. With structured text blocks, both were present
and it returned safe. The updated implementation uses structured blocks. The
old all-unsafe percentages are invalid and require rescoring the saved outputs.
