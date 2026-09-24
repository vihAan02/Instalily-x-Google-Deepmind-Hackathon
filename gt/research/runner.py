"""Budget-guarded experiment runner. Logs every step; never overwrites earlier research.

  python research/runner.py <system> <design> '<json params>' --name probe [--reserve 300] [--dry]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'tools'))
from client import Client  # noqa: E402
from designs import build, total  # noqa: E402


def _atomic_write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj) + '\n')
    tmp.replace(path)


def next_path(system, name):
    runs = ROOT / 'data' / system / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    idx = 1 + max([int(p.name.split('_')[0]) for p in runs.glob('*.json')] or [0])
    return runs / f'{idx:03d}_{name}.json'


def run(sim, system, segments, name, params=None, notes='', reserve=300):
    need = total(segments)
    remaining = int(sim.budget(system)['simulator_steps_remaining'])
    if need > remaining - reserve:
        raise SystemExit(f'{system}: design needs {need} steps; {remaining} remain; reserve {reserve} -> refused')
    path = next_path(system, name)
    reset = sim.reset(system)
    rec = {'system': system, 'name': name, 'params': params or {}, 'notes': notes,
           'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'run_id': reset['run_id'],
           'initial': reset['observation'], 'labels': [], 'actions': [], 'observations': [],
           'extras': [], 'segments': [[l, a, n] for l, a, n in segments], 'complete': False}
    _atomic_write(path, rec)
    for label, action, n in segments:
        for _ in range(n):
            resp = sim.step(reset['run_id'], action)
            rec['labels'].append(label)
            rec['actions'].append(dict(action))
            rec['observations'].append(resp['observation'])
            extra = {k: v for k, v in resp.items() if k != 'observation'}
            rec['extras'].append(extra)
            _atomic_write(path, rec)
    rec['complete'] = True
    rec['budget_after'] = int(sim.budget(system)['simulator_steps_remaining'])
    _atomic_write(path, rec)
    ledger = ROOT / 'data' / system / 'ledger.json'
    rows = json.loads(ledger.read_text()) if ledger.exists() else []
    rows.append({'time': rec['created'], 'file': path.name, 'steps': need, 'remaining': rec['budget_after']})
    ledger.write_text(json.dumps(rows, indent=1) + '\n')
    return path, rec


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('system'); p.add_argument('design')
    p.add_argument('params', nargs='?', default='{}')
    p.add_argument('--name'); p.add_argument('--notes', default='')
    p.add_argument('--reserve', type=int, default=300)
    p.add_argument('--dry', action='store_true')
    a = p.parse_args()
    params = json.loads(a.params)
    segs = build(a.system, a.design, **params)
    print(f'{a.system}: {a.design} {params} -> {total(segs)} steps')
    if a.dry:
        sys.exit(0)
    with Client(os.environ['GROUNDTRUTH_GATEWAY_URL'], os.environ['GROUNDTRUTH_KEY']) as sim:
        path, rec = run(sim, a.system, segs, a.name or a.design, params, a.notes, a.reserve)
    print(f'saved {path.relative_to(ROOT)}; remaining {rec["budget_after"]}')
