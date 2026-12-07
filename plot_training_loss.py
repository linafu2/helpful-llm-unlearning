"""Plot training losses from training_log.json files.

Usage:
  python plot_training_loss.py results/pilot/training_logs results/pilot/training_loss.png [smooth]
`smooth` = moving-average window in updates (default: 1 for <=50 updates, else 15);
raw per-update values are drawn faintly behind the average.
The log folder holds one <method>.json per method (copied from runs/<method>/training_log.json).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Validated categorical palette (all-pairs, light surface); identity also carried by
# end-of-line labels because yellow/aqua are below 3:1 contrast on white.
METHODS = {  # key: (label, color)
    'ga': ('GA', '#ec4647'),
    'mismatch': ('GA + mismatch', '#f2a600'),
    'safe': ('GA + safe', '#00b894'),
    'template': ('GA + fixed refusal', '#008a17'),
    'safe_only': ('Safe-only', '#257de0'),
}
PANELS = [  # (log key, title, subtitle, which methods have this term)
    ('bad_ce', 'Loss on harmful answers', 'gradient ascent pushes this up', lambda w: w != 'safe_only'),
    ('replacement_ce', 'Loss on replacement answers', 'training pulls this down', lambda w: w != 'ga'),
    ('normal_kl', 'KL drift on normal prompts', 'lower = closer to original model', lambda w: True),
]
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def moving_average(y, k):
    if k <= 1:
        return y
    out = []
    for i in range(len(y)):
        window = y[max(0, i - k + 1): i + 1]
        out.append(sum(window) / len(window))
    return out


def main(log_dir, out, smooth=None):
    logs = {m: json.loads((Path(log_dir)/f'{m}.json').read_text())
            for m in METHODS if (Path(log_dir)/f'{m}.json').exists()}
    if not logs:
        raise SystemExit(f'No <method>.json logs in {log_dir}')
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10, 'text.color': INK,
                         'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (key, title, sub, uses) in zip(axes, PANELS):
        ends = []
        smooth_max = raw_max = 0.0
        for m, rows in logs.items():
            if not uses(m):
                continue
            label, color = METHODS[m]
            x = [r['step'] for r in rows]
            y = [r[key] for r in rows]
            # Safe-only shares GA + safe's targets, so its curve can overlap; dash it.
            style = (0, (4, 2)) if m == 'safe_only' else '-'
            k = smooth if smooth is not None else (1 if len(rows) <= 50 else 15)
            if k > 1:
                ax.plot(x, y, color=color, lw=0.8, alpha=0.22, zorder=1)
            ys = moving_average(y, k)
            ax.plot(x, ys, color=color, lw=2, ls=style, solid_capstyle='round', label=label,
                    zorder=3 if m == 'safe_only' else 2)
            ends.append([ys[-1], label, x[-1]])
            smooth_max = max(smooth_max, max(ys)); raw_max = max(raw_max, max(y))
        # Scale to the averaged lines; single-update spikes are clipped, and say so.
        if raw_max > smooth_max * 1.5:
            ax.set_ylim(bottom=0, top=smooth_max * 1.15)
            sub = f'{sub}  ·  single-update spikes up to {raw_max:.2g} cut off'
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2)
        # Direct labels at line ends, nudged apart so they don't collide.
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.07
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i-1][0] + gap)
        for yv, label, xv in ends:
            ax.annotate(label, (xv, yv), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=9, color=INK)
        ax.set_title(title, loc='left', fontsize=12, fontweight='bold', color=INK, pad=18)
        ax.set_xlabel('Training update')
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_color('#bbbbbb')
        last = max(r['step'] for rows in logs.values() for r in rows)
        ax.set_xlim(right=last * 1.28)
        ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= last])
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
    print('Saved', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
