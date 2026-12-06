"""Tiny GPU job queue: runs the experiment grid with N concurrent jobs per GPU."""
import argparse
import itertools
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
RUN = os.path.join(ROOT, 'continual', 'main', 'continual_instance', 'run.py')
PY = os.environ.get('COMEL_PYTHON', sys.executable)

# name -> extra flags
METHODS = {
    'comel':      ['--cl_method', 'owlora'],
    'finetune':   ['--cl_method', 'ft'],
    'er30':       ['--cl_method', 'er', '--buffer_size', '30'],
    'er100':      ['--cl_method', 'er', '--buffer_size', '100'],
    'conslide30': ['--cl_method', 'conslide', '--buffer_size', '30'],
    'joint_weak': ['--cl_method', 'joint', '--joint_supervision', 'weak'],
    'joint_full': ['--cl_method', 'joint', '--joint_supervision', 'full'],
    # OWLoRA ablations (orthogonality / SVD form)
    'comel_noproj': ['--cl_method', 'owlora', '--no_grad_proj'],
    'comel_nointra': ['--cl_method', 'owlora', '--lambda3', '0'],
    'comel_lora': ['--cl_method', 'owlora', '--lora_form', 'ba', '--lambda3', '0', '--no_grad_proj'],
}


def build_jobs(methods, folds, common):
    jobs = []
    for fold in folds:                      # fold-major: fold 0 of everything first
        for name in methods:
            jobs.append((f'{name}_f{fold}', METHODS[name] + ['--fold', str(fold)] + common))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', default='comel,finetune,er30,conslide30,er100,joint_weak,joint_full')
    ap.add_argument('--folds', default='0,1,2')
    ap.add_argument('--gpus', default='0,1,2,3')
    ap.add_argument('--per_gpu', type=int, default=2)
    ap.add_argument('--num_epoch', type=int, default=100)
    ap.add_argument('--num_workers', type=int, default=3)
    ap.add_argument('--output_path', default=os.path.join(ROOT, 'output'))
    ap.add_argument('--log_dir', default=os.path.join(ROOT, 'logs'))
    ap.add_argument('--precision', default='bf16')
    ap.add_argument('--dataset_root', default='')
    ap.add_argument('--skip', default='', help='comma-separated <method>_f<fold> to omit')
    ap.add_argument('--extra', default='')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.output_path, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    common = ['--num_epoch', str(args.num_epoch), '--precision', args.precision,
              '--num_workers', str(args.num_workers),
              '--output_path', args.output_path, '--log_iter', '200']
    if args.dataset_root:
        common += ['--dataset_root', args.dataset_root]
    if args.extra:
        common += args.extra.split()

    methods = args.methods.split(',')
    folds = [int(f) for f in args.folds.split(',')]
    jobs = build_jobs(methods, folds, common)

    skip = set(s for s in args.skip.split(',') if s)
    jobs = [j for j in jobs if j[0] not in skip]

    # one entry per concurrent slot; repeat a GPU id to put several jobs on it
    slots = list(itertools.chain.from_iterable(
        [[g] * args.per_gpu for g in args.gpus.split(',')]))
    print(f'{len(jobs)} jobs over {len(slots)} slots (skipping {sorted(skip)})', flush=True)

    free_slots = list(slots)
    running = []            # (proc, name, gpu, t0)
    queue = list(jobs)
    t_start = time.time()
    while queue or running:
        while queue and free_slots:
            gpu = free_slots.pop(0)
            name, flags = queue.pop(0)
            log = os.path.join(args.log_dir, f'{name}.log')
            cmd = [PY, RUN, '--title', name] + flags
            print(f'[launch] {name} -> gpu {gpu} ({log})', flush=True)
            if args.dry_run:
                print('          ' + ' '.join(cmd), flush=True)
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            with open(log, 'w') as f:
                p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            running.append((p, name, gpu, time.time()))
        if args.dry_run:
            break

        time.sleep(20)
        still = []
        for p, name, gpu, t0 in running:
            if p.poll() is None:
                still.append((p, name, gpu, t0))
            else:
                print(f'[done] {name} rc={p.returncode} after {(time.time()-t0)/3600:.2f} h '
                      f'({len(queue)} queued)', flush=True)
                free_slots.append(gpu)
        running = still

    print(f'[all done] {(time.time()-t_start)/3600:.2f} h', flush=True)


if __name__ == '__main__':
    sys.exit(main())
