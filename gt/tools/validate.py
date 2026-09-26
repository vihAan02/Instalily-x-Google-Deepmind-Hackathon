"""Validate submission/<system>/predict.py the way the hidden runner will call it.

Runs each system in a fresh subprocess: imports predict.py by path, calls it on
N episodes x T steps of in-bounds piecewise-constant schedules, and checks
count, keys, finiteness, determinism (fresh state per call) and timing.

  python tools/validate.py                 # all systems present in submission/
  python tools/validate.py power_grid -n 40 -t 4000
"""
import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / 'submission'   # overridden by --root
sys.path.insert(0, str(ROOT / 'tools'))
from specs import SYSTEMS, load_specs, make_context  # noqa: E402

ALLOWED_TOP = {'numpy', 'scipy', 'sklearn', 'joblib'}
STDLIB = set(sys.stdlib_module_names)
TIME_LIMIT = 1200.0
TIME_TARGET = 300.0

CHILD = r'''
import importlib.util, json, math, sys, time, random
import numpy as np
folder, n, t, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
payload = json.loads(sys.stdin.read())
context, initials = payload['context'], payload['initials']
bounds = context['intervention_bounds']
observables = context['observables']
rng = random.Random(seed)

def schedule(kind):
    out, action = [], None
    while len(out) < t:
        if kind == 0:
            hold = rng.randint(200, 1000)
        else:
            hold = int(math.exp(rng.uniform(math.log(1), math.log(300))))
        if kind == 3 and action is not None and rng.random() < 0.5:
            name = rng.choice(list(bounds))
            action = dict(action); action[name] = rng.uniform(*bounds[name])
        else:
            action = {k: rng.uniform(lo, hi) for k, (lo, hi) in bounds.items()}
        if rng.random() < 0.1:
            action = {k: (lo if rng.random() < 0.5 else hi) for k, (lo, hi) in bounds.items()}
        out.extend(dict(action) for _ in range(hold))
    return out[:t]

t0 = time.time()
spec = importlib.util.spec_from_file_location('predict', folder + '/predict.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
load_time = time.time() - t0
errors = []
first = None
episodes = []
for i in range(n):
    initial = initials[i % len(initials)]
    sched = schedule(i % 4)
    episodes.append((initial, sched))
    res = mod.predict(dict(initial), [dict(a) for a in sched], json.loads(json.dumps(context)))
    if not isinstance(res, list) or len(res) != t:
        errors.append(f'episode {i}: expected list of {t}, got {type(res).__name__} len={len(res) if hasattr(res, "__len__") else "?"}')
        continue
    for j, row in enumerate(res):
        if not isinstance(row, dict) or set(row) != set(observables):
            errors.append(f'episode {i} step {j}: keys {sorted(row) if isinstance(row, dict) else type(row)} != {sorted(observables)}'); break
        bad = [k for k, v in row.items() if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v))]
        if bad:
            errors.append(f'episode {i} step {j}: non-finite/non-numeric {bad}'); break
    if i == 0:
        first = res
total = time.time() - t0
# fresh-state check: re-run episode 0 and compare
initial, sched = episodes[0]
again = mod.predict(dict(initial), [dict(a) for a in sched], json.loads(json.dumps(context)))
if first is not None and again != first:
    diff = max(abs(float(a[k]) - float(b[k])) for a, b in zip(first, again) for k in observables)
    if diff > 1e-9:
        errors.append(f'fresh-state: repeated call differs (max abs diff {diff:.3g})')
summary = {}
if first is not None:
    arr = np.array([[r[k] for k in observables] for r in first], dtype=float)
    summary = {k: [float(arr[:, c].min()), float(arr[:, c].mean()), float(arr[:, c].max())] for c, k in enumerate(observables)}
print(json.dumps({'load_time': load_time, 'total_time': total, 'errors': errors[:20], 'summary_ep0': summary}))
'''


def check_imports(folder):
    problems = []
    local = {p.stem for p in folder.glob('*.py')}
    for py in folder.rglob('*.py'):
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                top = name.split('.')[0]
                if top not in ALLOWED_TOP and top not in STDLIB and top not in local:
                    problems.append(f'{py.name}: import {name} not available at scoring')
    return problems


def default_initials(system, spec):
    resets = ROOT / 'data' / system / 'resets.json'
    if resets.exists():
        rows = json.loads(resets.read_text())
        obs = [r['observation'] if 'observation' in r else r for r in rows]
        if obs:
            return obs
    return [{k: 1.0 for k in spec['observables']}]


def validate(system, n, t, seed, python):
    folder = SUB / system
    spec = load_specs()[system]
    report = {'system': system, 'ok': False}
    if not (folder / 'predict.py').exists():
        report['errors'] = ['missing predict.py']
        return report
    problems = check_imports(folder)
    size = sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
    payload = json.dumps({'context': make_context(spec), 'initials': default_initials(system, spec)})
    proc = subprocess.run([python, '-I', '-c', CHILD, str(folder), str(n), str(t), str(seed)],
                          input=payload, capture_output=True, text=True, cwd='/',
                          timeout=TIME_LIMIT * 1.5)
    if proc.returncode != 0:
        report['errors'] = problems + ['crash:\n' + proc.stderr[-3000:]]
        return report
    child = json.loads(proc.stdout.strip().splitlines()[-1])
    report.update(child)
    report['bytes'] = size
    projected = child['load_time'] + (child['total_time'] - child['load_time']) * (40 / n) * (4000 / t)
    report['projected_full_time'] = projected
    errs = problems + child['errors']
    if projected > TIME_LIMIT:
        errs.append(f'projected runtime {projected:.0f}s exceeds {TIME_LIMIT:.0f}s')
    elif projected > TIME_TARGET:
        report['warning'] = f'projected runtime {projected:.0f}s above {TIME_TARGET:.0f}s target'
    report['errors'] = errs
    report['ok'] = not errs
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('systems', nargs='*')
    parser.add_argument('-n', type=int, default=40)
    parser.add_argument('-t', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--python', default=str(ROOT / '.venv' / 'bin' / 'python'))
    parser.add_argument('--root', default=None, help='folder holding <system>/ subfolders (default submission/)')
    args = parser.parse_args()
    if args.root:
        SUB = Path(args.root).resolve()
    systems = args.systems or [s for s in SYSTEMS if (SUB / s).is_dir()]
    all_ok = True
    for system in systems:
        r = validate(system, args.n, args.t, args.seed, args.python)
        all_ok &= r['ok']
        status = 'OK  ' if r['ok'] else 'FAIL'
        timing = f"load {r.get('load_time', 0):.2f}s run {r.get('total_time', 0):.1f}s proj {r.get('projected_full_time', 0):.0f}s" if 'total_time' in r else ''
        print(f'{status} {system:17s} {timing} {r.get("warning", "")}')
        for e in r.get('errors', []):
            print('     -', e)
    sys.exit(0 if all_ok else 1)
