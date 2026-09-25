"""How well does our training data cover what the scorer tests?

Per system:
  - eval-likeness of every training step: each control either at the recovery action or 65-105% of the
    way to the reference pulse (the briefs say recovery scenarios use 70-100%, independently per control)
  - time coverage: training runs are <=800 steps from reset, eval episodes are 4,000
  - initial-observation coverage: our run starts vs the free reset samples
  - measurement noise vs the calibrated sigma (how noisy our local judge is)

  python tools/data_audit.py [systems...]
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import SYSTEMS, load_specs  # noqa
from score import load_runs, proxy_sigma  # noqa


def step_class(spec, action):
    """'eval' if every control is at recovery or in the pulse band, else 'off'."""
    for k, (lo, hi) in spec['bounds'].items():
        rec, pul = spec['recovery'][k], spec['pulse'][k]
        if abs(pul - rec) < 1e-12:
            continue
        f = (action[k] - rec) / (pul - rec)
        if not (abs(f) < 0.05 or 0.65 <= f <= 1.05):
            return 'off'
    return 'eval'


def noise_std(Y):
    """White measurement noise estimate from second differences (robust MAD)."""
    d = Y[1:-1] - 0.5 * (Y[:-2] + Y[2:])
    return 1.4826 * np.median(np.abs(d - np.median(d, 0)), 0) / np.sqrt(1.5)


def audit(system):
    spec = load_specs()[system]; runs = load_runs(system); obs = list(spec['observables'])
    k = json.loads((ROOT / 'modeling' / 'sigma_scale.json').read_text()).get(system, 1.0)
    sig = np.array([proxy_sigma(system, obs)[o] for o in obs]) * k
    out = {'runs': {}}
    tot = ev = 0
    for r in runs:
        cls = [step_class(spec, a) for a in r['actions']]
        n_ev = sum(c == 'eval' for c in cls)
        out['runs'][r['file'][:-5]] = {'steps': len(cls), 'eval_like': round(n_ev / len(cls), 2)}
        tot += len(cls); ev += n_ev
    out['eval_like_total'] = round(ev / tot, 2)
    out['steps'] = tot
    out['max_t'] = max(len(r['actions']) for r in runs)
    # initial observations: where do our run starts sit in the reset distribution?
    resets = json.loads((ROOT / 'data' / system / 'resets.json').read_text())
    R = np.array([[x['observation'][o] for o in obs] for x in resets])
    starts = np.array([[r['initial'][o] for o in obs] for r in runs])
    z = (starts - R.mean(0)) / np.maximum(R.std(0), 1e-12)
    out['y0_train_z_range'] = [round(float(z.min()), 2), round(float(z.max()), 2)]
    out['y0_resets_z_range'] = [round(float(((R - R.mean(0)) / np.maximum(R.std(0), 1e-12)).min()), 2),
                                round(float(((R - R.mean(0)) / np.maximum(R.std(0), 1e-12)).max()), 2)]
    # measurement noise relative to the calibrated sigma
    Y = np.vstack([np.array([[o[k2] for k2 in obs] for o in r['observations']]) for r in runs])
    nz = noise_std(Y)
    out['noise_over_sigma'] = {o: round(float(n / s), 2) for o, n, s in zip(obs, nz, sig)}
    return out


if __name__ == '__main__':
    res = {}
    for s in sys.argv[1:] or SYSTEMS:
        a = audit(s); res[s] = a
        runs = '  '.join(f"{k.split('_')[0]}:{v['eval_like']:.2f}" for k, v in a['runs'].items())
        print(f"{s:17s} eval-like {a['eval_like_total']:.2f} [{runs}]  max_t {a['max_t']}  "
              f"y0 z {a['y0_train_z_range']} of {a['y0_resets_z_range']}  noise/sigma {a['noise_over_sigma']}")
    (ROOT / 'experiments').mkdir(exist_ok=True)
    (ROOT / 'experiments' / 'data_audit.json').write_text(json.dumps(res, indent=1))
