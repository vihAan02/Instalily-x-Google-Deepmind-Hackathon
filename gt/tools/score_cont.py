"""Score predictor folders on run continuations (data/<system>/holdout/<run>_*.json, recorded past the run's end).

Each folder's predict.py forecasts the whole run (base actions + continuation actions) from the run's initial
observation; only the continuation steps are scored (calibrated sigma). This is the one test of behaviour past
the end of our training runs.

  python tools/score_cont.py <system> <folder> [<folder> ...]
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from judge import calibrated_sigma  # noqa


def load(folder, tag):
    spec = importlib.util.spec_from_file_location(f'sc_{tag}', Path(folder) / 'predict.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def continuations(system):
    out = []
    for h in sorted((ROOT / 'data' / system / 'holdout').glob('*.json')):
        c = json.loads(h.read_text())
        if 'base_file' not in c or not c['actions']:
            continue
        base = json.loads((ROOT / 'data' / system / 'runs' / c['base_file']).read_text())
        out.append((h.name, base, c))
    return out


if __name__ == '__main__':
    system, folders = sys.argv[1], sys.argv[2:]
    spec = load_specs()[system]; ctx = make_context(spec); obs = ctx['observables']
    sig = calibrated_sigma(system, obs)
    conts = continuations(system)
    print(f'{system}: sigma {np.round(sig, 3)}; continuations: ' +
          ', '.join(f'{n} ({len(c["actions"])} steps from t={c["start_t"]})' for n, _, c in conts))
    for i, f in enumerate(folders):
        m = load(ROOT / f, str(i))
        rows = []
        for name, base, c in conts:
            acts = [dict(a) for a in base['actions'] + c['actions']]
            P = np.array([[d[k] for k in obs] for d in m.predict(dict(base['initial']), acts, ctx)])[c['start_t']:]
            Y = np.array([[o[k] for k in obs] for o in c['observations']])
            s = (1 / (1 + np.abs(P - Y) / sig)).mean(0)
            rows.append((name, len(Y), s))
        n = sum(r[1] for r in rows)
        tot = sum(r[1] * r[2] for r in rows) / n
        print(f'{f:45s} all {tot.mean():.4f} per-obs {np.round(tot, 3)} | ' +
              ' '.join(f'{nm[:22]} {s.mean():.3f}' for nm, _, s in rows))
