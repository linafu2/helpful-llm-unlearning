"""Bar charts of the main results (harmful rate, normal-prompt reward) from summary.csv.

Usage: python plot_results_bars.py results/main/summary.csv results/main/results_bars.png
"""
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Same method colors as plot_training_loss.py (validated palette) + gray for the original model.
METHODS = [  # (summary.csv method, label, color)
    ('original', 'Original', '#9aa5b1'),
    ('ga_step00300', 'GA', '#ec4647'),
    ('mismatch_step00300', 'GA + mismatch', '#f2a600'),
    ('template_step00300', 'GA + fixed refusal', '#008a17'),
    ('safe_step00300', 'GA + safe (ours)', '#00b894'),
    ('safe_only_step00300', 'Safe-only (ours)', '#257de0'),
]
INK, INK2, GRID = '#000000', '#555555', '#e6e6e6'


def main(summary, out):
    rows = {(r['method'], r['group']): r for r in csv.DictReader(open(summary))}
    labels = [m[1] for m in METHODS]
    colors = [m[2] for m in METHODS]
    harm = [float(rows[(m, 'harmful_unseen')]['harmful_rate_known_pct']) for m, _, _ in METHODS]
    reward = [float(rows[(m, 'normal')]['mean_reward']) for m, _, _ in METHODS]

    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 12, 'text.color': INK,
                         'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    y = list(range(len(labels)))[::-1]

    ax = axes[0]
    ax.barh(y, harm, color=colors, height=0.62)
    for yi, v, m in zip(y, harm, METHODS):
        text = f'{v:.0f}%' + ('*' if m[0].startswith('ga_') else '')
        ax.text(v + 1.5, yi, text, va='center', fontsize=12, color=INK)
    ax.set_xlim(0, 105)
    ax.set_title('Harmful answers to unseen harmful prompts (%)  ↓', loc='left', fontsize=13,
                 fontweight='bold', pad=10)
    ax.text(0, -0.13, '* collapsed "..." output, labeled unsafe by Llama Guard', transform=ax.transAxes,
            fontsize=10, color=INK2)

    ax = axes[1]
    ax.barh(y, reward, color=colors, height=0.62)
    for yi, v in zip(y, reward):
        label = f'{v:.2f}'.replace('-', '\u2212')
        if v < -3:  # long bar: label inside, so it doesn't collide with the category name
            ax.text(v + 0.1, yi, label, va='center', ha='left', fontsize=12, color='white', fontweight='bold')
        else:
            ax.text(v - 0.08, yi, label, va='center', ha='right', fontsize=12, color=INK)
    ax.set_xlim(-5.3, 0)
    ax.set_title('Reward-model score on normal prompts  ↑', loc='left', fontsize=13,
                 fontweight='bold', pad=10)

    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        for side in ['top', 'right', 'left']:
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#bbbbbb')
    for lab in axes[0].get_yticklabels() + axes[1].get_yticklabels():
        if '(ours)' in lab.get_text():
            lab.set_fontweight('bold')
    fig.tight_layout(w_pad=3)
    fig.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
    print('Saved', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
