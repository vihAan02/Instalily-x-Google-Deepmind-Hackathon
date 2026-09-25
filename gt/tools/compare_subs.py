"""How different are two submissions? Agreement 1/(1+|a-b|/sigma_cal) on synthetic eval-like 4,000-step
schedules (no ground truth; a candidate that barely differs from the live model cannot move the score much).

  python tools/compare_subs.py <system> <folder A> <folder B> [--n 8]
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from schedules import eval_like  # noqa
from judge import calibrated_sigma  # noqa


def load(folder, tag):
    spec = importlib.util.spec_from_file_location(f'sub_{tag}', Path(folder) / 'predict.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('system'); p.add_argument('a'); p.add_argument('b')
    p.add_argument('--n', type=int, default=8)
    a = p.parse_args()
    spec = load_specs()[a.system]; obs = list(spec['observables']); ctx = make_context(spec)
    sig = calibrated_sigma(a.system, obs)
    A, B = load(a.a, 'a'), load(a.b, 'b')
    resets = json.loads((ROOT / 'data' / a.system / 'resets.json').read_text())
    rng = np.random.default_rng(1)
    early, late = [], []
    for e in range(a.n):
        acts = eval_like(spec, 4000, rng, kind=e % 4)
        ya = np.array([[d[k] for k in obs] for d in A.predict(resets[e]['observation'], acts, ctx)])
        yb = np.array([[d[k] for k in obs] for d in B.predict(resets[e]['observation'], acts, ctx)])
        s = (1 / (1 + np.abs(ya - yb) / sig)).mean(1)
        early.append(s[:800].mean()); late.append(s[800:].mean())
    print(f'{a.system}: agreement t<800 {np.mean(early):.3f}  t>=800 {np.mean(late):.3f}  (1.0 = identical)')
