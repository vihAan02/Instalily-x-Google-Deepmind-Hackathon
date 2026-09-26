"""Tiny local job queue: keeps up to N single-threaded jobs running, with simple dependencies.

Jobs file (default experiments/jobs.txt), one job per line:   name | dep1,dep2 | shell command
Lines starting with # are ignored. A job starts when all its deps are done-OK. Status is kept in
logs/queue/<name>.status (ok / fail / running) and output in logs/queue/<name>.log, so the queue can be
restarted and new lines appended at any time (it re-reads the file every poll).

  python experiments/jobq.py [--jobs experiments/jobs.txt] [--n 8]
  python experiments/jobq.py --show
"""
import argparse, os, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / 'logs' / 'queue'
ENV = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
       'VECLIB_MAXIMUM_THREADS': '1'}


def parse(path):
    jobs = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        name, deps, cmd = (x.strip() for x in line.split('|', 2))
        jobs.append((name, [d for d in deps.split(',') if d.strip()], cmd))
    return jobs


def status(name):
    f = QDIR / f'{name}.status'
    return f.read_text().strip() if f.exists() else None


def show(path):
    for name, deps, _ in parse(path):
        print(f'{status(name) or "pending":8s} {name}')


def main(path, n):
    QDIR.mkdir(parents=True, exist_ok=True)
    running = {}
    while True:
        for name, proc in list(running.items()):
            if proc.poll() is not None:
                (QDIR / f'{name}.status').write_text('ok' if proc.returncode == 0 else 'fail')
                print(time.strftime('%H:%M:%S'), name, 'ok' if proc.returncode == 0 else f'FAIL ({proc.returncode})',
                      flush=True)
                del running[name]
        jobs = parse(path)
        pending = [(nm, d, c) for nm, d, c in jobs if status(nm) is None and nm not in running]
        for name, deps, cmd in pending:
            if len(running) >= n:
                break
            if any(status(d) == 'fail' for d in deps):
                (QDIR / f'{name}.status').write_text('fail')
                print(time.strftime('%H:%M:%S'), name, 'skipped (dependency failed)', flush=True)
                continue
            if all(status(d) == 'ok' for d in deps):
                (QDIR / f'{name}.status').write_text('running')
                log = open(QDIR / f'{name}.log', 'w')
                running[name] = subprocess.Popen(cmd, shell=True, cwd=ROOT, env=ENV, stdout=log,
                                                 stderr=subprocess.STDOUT)
                print(time.strftime('%H:%M:%S'), 'start', name, flush=True)
        if not running and not any(status(nm) is None for nm, _, _ in parse(path)):
            print('queue empty', flush=True)
            return
        time.sleep(10)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', default=str(ROOT / 'experiments' / 'jobs.txt')); p.add_argument('--n', type=int, default=8)
    p.add_argument('--show', action='store_true')
    a = p.parse_args()
    show(a.jobs) if a.show else main(a.jobs, a.n)
