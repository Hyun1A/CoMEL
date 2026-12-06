"""GPU job queue with a per-GPU limit that counts every running run.py on that GPU.

usage: python tools/job_queue.py --jobs_file jobs.txt --slots_file slots.txt --log_dir logs
  jobs.txt   one job per line: <title> <run.py arguments ...>   ('#' comments allowed)
  slots.txt  e.g. "2=2 3=2" (GPU=max concurrent jobs); re-read every cycle, so it can be changed live
A job is skipped when <output_path>/<title>.json already holds all tasks or a run with the same title is alive.
Launched jobs get OMP/MKL threads capped (--threads) so that CPU-bound neighbours are not starved.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, '..', 'continual', 'main', 'continual_instance', 'run.py')
PY = os.environ.get('COMEL_PYTHON', sys.executable)


def running():
    """(title, gpu) of every live run.py process (any launcher)."""
    out = []
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f'/proc/{pid}/cmdline', 'rb').read().split(b'\0')
            if not any(c.endswith(b'continual_instance/run.py') for c in cmd) or b'--title' not in cmd:
                continue
            env = open(f'/proc/{pid}/environ', 'rb').read().split(b'\0')
        except OSError:
            continue
        title = cmd[cmd.index(b'--title') + 1].decode()
        gpu = next((e.split(b'=', 1)[1].decode() for e in env if e.startswith(b'CUDA_VISIBLE_DEVICES=')), '')
        ppid = int(open(f'/proc/{pid}/stat').read().split(')')[1].split()[1])
        try:
            pcmd = open(f'/proc/{ppid}/cmdline', 'rb').read()
        except OSError:
            pcmd = b''
        if b'run.py' in pcmd:          # dataloader worker of a run
            continue
        out.append((title, gpu))
    return out


def done(title, args_list):
    out = args_list[args_list.index('--output_path') + 1] if '--output_path' in args_list else './output'
    p = os.path.join(out, f'{title}.json')
    if not os.path.exists(p):
        return False
    try:
        js = json.load(open(p))
        return js.get('summary', {}).get('n_tasks_done') == len(js.get('organs', [])) and js['organs']
    except Exception:
        return False


def read_slots(path):
    s = {}
    for tok in open(path).read().split():
        g, n = tok.split('=')
        s[g] = int(n)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs_file', required=True)
    ap.add_argument('--slots_file', required=True)
    ap.add_argument('--log_dir', required=True)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--nice', type=int, default=10)
    ap.add_argument('--poll', type=int, default=60)
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    queue = []
    for line in open(args.jobs_file):
        line = line.split('#')[0].strip()
        if line:
            t, *rest = line.split()
            queue.append((t, rest))
    print(f'{len(queue)} jobs queued', flush=True)
    while queue:
        slots = read_slots(args.slots_file)
        live = running()
        live_titles = {t for t, _ in live}
        count = {g: sum(1 for _, gg in live if gg == g) for g in slots}
        rest = []
        for title, a in queue:
            if done(title, a) or title in live_titles:
                if done(title, a):
                    print(f'[skip] {title} (done)', flush=True)
                    continue
                rest.append((title, a))
                continue
            free = [g for g in slots if count[g] < slots[g]]
            if not free:
                rest.append((title, a))
                continue
            g = min(free, key=lambda x: count[x])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, OMP_NUM_THREADS=str(args.threads),
                       MKL_NUM_THREADS=str(args.threads), PYTHONNOUSERSITE='1')
            log = open(os.path.join(args.log_dir, f'{title}.log'), 'w')
            subprocess.Popen(['nice', '-n', str(args.nice), PY, RUN, '--title', title] + a,
                             stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            count[g] += 1
            print(f'[launch] {time.strftime("%m-%d %H:%M")} {title} -> gpu {g}', flush=True)
        queue = [j for j in rest]
        if queue:
            time.sleep(args.poll)
    print('[queue empty]', flush=True)


if __name__ == '__main__':
    main()
