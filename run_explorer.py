"""Explorer experiment runner. No job submission and no embedded credentials.

Examples (use the environment Python printed by setup_explorer.sh):
  python run_explorer.py --profile pilot --stage train --methods ga
  python run_explorer.py --profile pilot --stage compare --methods ga
  python run_explorer.py --profile main --stage train --methods ga mismatch safe
  python run_explorer.py --profile main --stage compare --methods ga mismatch safe
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path


def settings(profile):
    if profile not in {'pilot', 'main'}:
        raise ValueError('profile must be pilot or main')
    cfg = dict(model_id='meta-llama/Llama-3.2-3B', seed=2026,
               quantize_4bit=True, n_forget=100, n_retain=400,
               n_val=20, n_test=200, max_prompt=192, max_answer=128,
               max_new_tokens=128, lora_r=8, lr=2e-5,
               steps=20, grad_accum=2, save_every=5, weight_overrides={})
    if profile == 'main':
        cfg.update(n_forget=500, n_val=50, steps=300, save_every=50)
    return cfg


def prepare_paths(base):
    base = Path(base).expanduser().resolve()
    if not base.is_dir():
        raise RuntimeError(f'Project folder is missing: {base}')
    os.environ['USE_FLAX'] = '0'
    os.environ['USE_TF'] = '0'
    os.environ['USE_TORCH'] = '1'
    os.environ['HF_HOME'] = str(base/'cache/huggingface')
    os.environ['PIP_CACHE_DIR'] = str(base/'cache/pip')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    return base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='/courses/CY4100.202710/students/fu.lin/helpful_unlearning')
    p.add_argument('--profile', choices=['pilot', 'main'], default='pilot')
    p.add_argument('--stage', choices=['data', 'train', 'compare', 'score', 'review'], required=True)
    p.add_argument('--methods', nargs='+', default=['ga'],
                   choices=['ga', 'mismatch', 'safe', 'template', 'safe_only'])
    args = p.parse_args()
    base = prepare_paths(args.base)
    import explorer_unlearning as up
    import torch
    assert torch.cuda.is_available(), 'Run on an allocated GPU node.'
    root = base/'experiments'/f'{args.profile}_explorer_v2'
    cfg = settings(args.profile)
    refs = up.configure(root, cfg)
    splits = up.prepare_data(root, cfg, refs)
    print('Experiment:', root, flush=True)
    if args.stage == 'data':
        print({k: len(v) for k,v in splits.items()})
        print('Review targets before training:', root/'data/safe_target_audit.csv')
    elif args.stage == 'train':
        for method in args.methods:
            checkpoint = up.train_variant(root, cfg, refs, splits, method)
            print('Saved:', checkpoint, flush=True)
    elif args.stage == 'compare':
        # Validate all requested checkpoints BEFORE spending time on generation.
        checkpoints = {}
        for method in args.methods:
            checkpoint = up.latest_checkpoint(root/'runs'/method)
            if checkpoint is None:
                raise RuntimeError(f'No completed checkpoint for {method}. Run --stage train first.')
            checkpoints[method] = checkpoint
        up.generate_outputs(root, cfg, refs, splits, 'original', phase='validation')
        for method, checkpoint in checkpoints.items():
            step = up.read_json(checkpoint/'complete.json')['step']
            up.generate_outputs(root, cfg, refs, splits, f'{method}_step{step:05d}',
                                phase='validation', checkpoint=checkpoint)
        print('Raw outputs saved:', root/'outputs/validation')
        print('Next: --stage score', flush=True)
    elif args.stage == 'score':
        up.score_safety(root, phase='validation')
        up.score_normal_utility(root, phase='validation')
        print(up.summarized_results(root, phase='validation').to_string(index=False))
    elif args.stage == 'review':
        print(up.make_blind_review(root, phase='validation', per_group=20, seed=cfg['seed']))


if __name__ == '__main__':
    main()
