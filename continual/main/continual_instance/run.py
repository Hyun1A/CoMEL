import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from configs import get_config  # noqa: E402
from dataloader import get_kflod, get_patient_label  # noqa: E402
from utils import seed_torch  # noqa: E402

from main.continual_instance.cdatmil_ppl_ft_trainer import CDATMIL_PPL_FT_Trainer  # noqa: E402
from main.continual_instance.cdatmil_ppl_er_trainer import CDATMIL_PPL_ER_Trainer  # noqa: E402
from main.continual_instance.cdatmil_ppl_owlora_trainer import CDATMIL_PPL_OWLoRA_Trainer  # noqa: E402
from main.continual_instance.conslide_trainer import ConSlide_Trainer  # noqa: E402
from main.joint_instance.joint_trainer import JointTrainer  # noqa: E402

TRAINERS = {
    'ft': CDATMIL_PPL_FT_Trainer,
    'er': CDATMIL_PPL_ER_Trainer,
    'owlora': CDATMIL_PPL_OWLoRA_Trainer,
    'conslide': ConSlide_Trainer,
    'joint': JointTrainer,
}


def build_tasks(args, fold):
    """Stratified 3-fold split per organ; labels are offset by 2*task downstream."""
    tasks = []
    for organ in args.organ.split(','):
        root = os.path.join(args.dataset_root, organ)
        p, l = get_patient_label(os.path.join(root, 'label.csv'))
        idx = np.arange(len(p))
        random.shuffle(idx)
        p, l = p[idx], l[idx]
        tr_p, tr_l, te_p, te_l, va_p, va_l = get_kflod(args.cv_fold, p, l, args.val_ratio)
        trp, trl = tr_p[fold], tr_l[fold]
        tep, tel = te_p[fold], te_l[fold]
        if args.limit_train:
            trp, trl = trp[:args.limit_train], trl[:args.limit_train]
        if args.limit_test:
            tep, tel = tep[:args.limit_test], tel[:args.limit_test]
        tasks.append({
            'organ': organ, 'root': root,
            'train_p': trp, 'train_l': trl,
            'test_p': tep, 'test_l': tel,
        })
        print(f'[{organ}] slides {len(p)} (pos {int((l==1).sum())}) '
              f'-> train {len(trp)} / test {len(tep)}', flush=True)
    return tasks[:args.n_tasks]


def main():
    args = get_config()
    os.makedirs(args.output_path, exist_ok=True)
    print(args, flush=True)

    seed_torch(args.seed)
    tasks = build_tasks(args, args.fold)

    trainer = TRAINERS[args.cl_method](args, args.fold, tasks)
    t0 = time.time()
    trainer.cl_train()
    print(f'[fold {args.fold}] finished in {(time.time()-t0)/3600:.2f} h', flush=True)
    print('SUMMARY', trainer.summary(), flush=True)


if __name__ == '__main__':
    main()
