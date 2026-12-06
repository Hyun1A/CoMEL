"""Table 1: mean +/- std over folds of every `<method>_f<fold>.json` in an output directory.

ACC_bag  : argmax over all task heads (class-incremental, 10 classes)
M.ACC_bag: argmax within the evaluated task's two classes (task id given)
"""
import argparse
import glob
import json
import os
import re

import numpy as np

ORDER = ['joint_full', 'joint_weak', 'finetune', 'er30', 'er100', 'conslide30',
         'comel_lora', 'comel_noproj', 'comel_nointra', 'comel']
NAME = {'joint_full': 'Joint (Full label)', 'joint_weak': 'Joint (Weak label)', 'finetune': 'Finetune',
        'er30': 'ER/30', 'er100': 'ER/100', 'conslide30': 'ConSlide/30', 'comel_lora': 'LoRA',
        'comel_noproj': 'CoMEL w/o inter-orthogonality', 'comel_nointra': 'CoMEL w/o intra-orthogonality',
        'comel': 'CoMEL'}
KEYS = ['acc_inst', 'forget_inst', 'iou', 'dice', 'acc_bag', 'acc_bag_masked']
HEAD = ['ACC_inst', 'Forget_inst', 'IoU', 'Dice', 'ACC_bag', 'M.ACC_bag']


def load(output_dir):
    runs = {}
    for p in sorted(glob.glob(os.path.join(output_dir, '*.json'))):
        m = re.match(r'^(.+?)_f(\d+)\.json$', os.path.basename(p))
        if not m:
            continue
        js = json.load(open(p))
        if js.get('organs') and js.get('summary', {}).get('n_tasks_done') == len(js['organs']):
            runs.setdefault(m.group(1), []).append(js)
    return runs


def cell(vals, skip=False):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], float) * 100
    if skip or v.size == 0:
        return '-'
    return f'{v.mean():.2f}' if v.size == 1 else f'{v.mean():.2f} ± {v.std():.2f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output_dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output'))
    args = ap.parse_args()
    runs = load(args.output_dir)
    print('| Method | folds | ' + ' | '.join(HEAD) + ' |')
    print('|---' * (len(HEAD) + 2) + '|')
    for m in [x for x in ORDER if x in runs] + sorted(set(runs) - set(ORDER)):
        s = [p['summary'] for p in runs[m]]
        cells = [cell([r.get(k) for r in s], skip=(k == 'forget_inst' and m.startswith('joint'))) for k in KEYS]
        print(f'| {NAME.get(m, m)} | {len(s)} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
