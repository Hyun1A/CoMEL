"""Figure 5: instance accuracy on each organ as later organs are learned."""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from aggregate import load  # noqa: E402

ORGAN_NAME = {'mixed': 'SLN', 'HCC': 'Liver', 'prostate': 'Prostate',
              'HBP': 'Pancreas', 'colon': 'Colon'}
SERIES = [
    ('finetune', 'FT', 'tab:gray', 'o'),
    ('er30', 'ER', 'tab:orange', 's'),
    ('conslide30', 'ConSlide', 'tab:green', '^'),
    ('comel', 'CoMEL (Ours)', 'tab:red', '*'),
]


def curves(payloads, organ_idx, metric='acc_inst'):
    """Mean/std over folds of R[n][organ_idx] for n >= organ_idx."""
    per_fold = []
    for p in payloads:
        row = [p['R'][metric][n][organ_idx] for n in range(len(p['organs']))]
        per_fold.append(row)
    arr = np.array([[np.nan if v is None else v for v in r] for r in per_fold], dtype=float)
    with np.errstate(all='ignore'):
        return np.nanmean(arr, axis=0) * 100, np.nanstd(arr, axis=0) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output_dir', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'output'))
    ap.add_argument('--out', default='fig5_acc_inst.png')
    ap.add_argument('--metric', default='acc_inst', choices=['acc_inst', 'iou', 'dice'])
    args = ap.parse_args()
    ylabel = {'acc_inst': r'ACC$_{inst}$ (%)', 'iou': 'IoU (%)', 'dice': 'Dice (%)'}[args.metric]

    runs = load(args.output_dir)
    organs = None
    for name, _, _, _ in SERIES:
        if name in runs:
            organs = runs[name][0]['organs']
            break
    if organs is None:
        raise SystemExit('no runs found in ' + args.output_dir)

    fig, axes = plt.subplots(1, len(organs), figsize=(3.1 * len(organs), 3.0), sharey=True)
    for oi, organ in enumerate(organs):
        ax = axes[oi]
        for name, label, color, marker in SERIES:
            if name not in runs:
                continue
            mean, std = curves(runs[name], oi, args.metric)
            xs = np.arange(1, len(organs) + 1)
            ok = ~np.isnan(mean)
            ax.plot(xs[ok], mean[ok], marker=marker, color=color, label=label, lw=1.8, ms=6)
            ax.fill_between(xs[ok], (mean - std)[ok], (mean + std)[ok], color=color, alpha=.15)
        ax.set_title(f'{ORGAN_NAME.get(organ, organ)} (Task {oi+1})', fontsize=11)
        ax.set_xlabel('Task Index')
        ax.set_xticks(np.arange(1, len(organs) + 1))
        ax.grid(alpha=.3)
        if oi == 0:
            ax.set_ylabel(ylabel)
    axes[-1].legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
