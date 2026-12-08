"""Run independent (seed x held-out user) jobs in parallel, one process per GPU.

ProsGaitNet is small (34.5 k parameters); each fit uses a single GPU. Multi-GPU speed-up therefore comes
from running the 9 seed x fold fits concurrently, not from data-parallel training of one fit (which would
also change the published optimization). Each job is the same `scripts/train.py` call with one seed and
one held-out user, pinned to a GPU through CUDA_VISIBLE_DEVICES.

python scripts/launch_grid.py --gpus 0 1 2 --config configs/prosgaitnet.yaml --seeds 42 52 100 --held-out all
python scripts/launch_grid.py --gpus 0 1 --script evaluate.py --config configs/prosgaitnet.yaml --protocol common
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpus', nargs='+', required=True, help='GPU indices, e.g. 0 1 2 3')
    ap.add_argument('--script', default='train.py', choices=['train.py', 'evaluate.py'])
    ap.add_argument('--seeds', nargs='+', default=['42', '52', '100'])
    ap.add_argument('--held-out', nargs='+', default=['all'])
    ap.add_argument('--log-dir', default='logs')
    args, passthrough = ap.parse_known_args()

    users = ['T01', 'T02', 'T03'] if args.held_out == ['all'] else args.held_out
    jobs = list(itertools.product(args.seeds, users))
    log_dir = Path(args.log_dir)
    log_dir.mkdir(exist_ok=True)
    running, queue, free = [], list(jobs), list(args.gpus)
    while queue or running:
        while queue and free:
            seed, user = queue.pop(0)
            gpu = free.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            cmd = [sys.executable, str(HERE / args.script), *passthrough, '--seeds', seed, '--held-out', user,
                   '--device', 'cuda']
            log = open(log_dir / f'{args.script[:-3]}_seed{seed}_{user}.log', 'w')
            print(f'[GPU {gpu}] {" ".join(cmd[1:])}', flush=True)
            running.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), gpu, log, seed, user))
        time.sleep(5)
        for item in list(running):
            process, gpu, log, seed, user = item
            if process.poll() is not None:
                log.close()
                running.remove(item)
                free.append(gpu)
                print(f'[GPU {gpu}] seed {seed} {user} finished with exit code {process.returncode}', flush=True)


if __name__ == '__main__':
    main()
