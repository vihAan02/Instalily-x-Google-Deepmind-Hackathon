"""Continue an existing simulator run (same run_id, no reset) beyond its recorded length.

The continuation is stored under data/<system>/holdout/ (NOT data/<system>/runs/), so training code never sees it:
it is our private long-horizon test set. Appends to the same holdout file on repeated calls.

  python research/extend.py <system> <base run file> '<segments json: [[label, {action}, n], ...]>' [--name ext]
"""
import argparse, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research')); sys.path.insert(0, str(ROOT / 'tools'))
from client import Client  # noqa
from specs import load_specs  # noqa
from designs import custom  # noqa
from runner import _atomic_write  # noqa


def extend(sim, system, base_file, segments, name='ext'):
    base = json.loads((ROOT / 'data' / system / 'runs' / base_file).read_text())
    out_dir = ROOT / 'data' / system / 'holdout'; out_dir.mkdir(exist_ok=True)
    path = out_dir / f'{base_file[:-5]}_{name}.json'
    rec = json.loads(path.read_text()) if path.exists() else {
        'system': system, 'base_file': base_file, 'run_id': base['run_id'], 'start_t': len(base['actions']),
        'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'labels': [], 'actions': [], 'observations': [], 'extras': []}
    need = sum(n for _, _, n in segments)
    remaining = int(sim.budget(system)['simulator_steps_remaining'])
    if need > remaining:
        raise SystemExit(f'{system}: need {need}, {remaining} remain')
    for label, action, n in segments:
        for _ in range(n):
            resp = sim.step(base['run_id'], action)
            rec['labels'].append(label); rec['actions'].append(dict(action))
            rec['observations'].append(resp['observation'])
            rec['extras'].append({k: v for k, v in resp.items() if k != 'observation'})
            _atomic_write(path, rec)
    rec['budget_after'] = int(sim.budget(system)['simulator_steps_remaining'])
    _atomic_write(path, rec)
    ledger = ROOT / 'data' / system / 'ledger.json'
    rows = json.loads(ledger.read_text()) if ledger.exists() else []
    rows.append({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'file': f'holdout/{path.name}', 'steps': need,
                 'remaining': rec['budget_after']})
    ledger.write_text(json.dumps(rows, indent=1) + '\n')
    return path, rec


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('system'); p.add_argument('base'); p.add_argument('segments'); p.add_argument('--name', default='ext')
    a = p.parse_args()
    spec = load_specs()[a.system]
    segs = custom(spec, json.loads(a.segments))
    with Client(os.environ['GROUNDTRUTH_GATEWAY_URL'], os.environ['GROUNDTRUTH_KEY']) as sim:
        path, rec = extend(sim, a.system, a.base, segs, a.name)
    print(f'saved {path.relative_to(ROOT)}: {len(rec["actions"])} continuation steps; remaining {rec["budget_after"]}')
    print('last response:', {k: v for k, v in rec['extras'][-1].items()}, rec['observations'][-1])
