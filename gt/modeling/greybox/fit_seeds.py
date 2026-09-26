"""Fit a grey-box several times with different random starts (seed ensemble), calibrated sigma, all runs.

  python modeling/greybox/fit_seeds.py <system> --seed 1 [--core market_core] [--runs 12345] [--weighting eq]
     -> modeling/greybox/ens/<core>_<runs>-<weighting>_s<seed>.json
"""
import argparse, importlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
from fitnp import cal_sigma  # noqa
from branches import gb_fit, step_weights  # noqa

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('system'); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--core', default=None); p.add_argument('--runs', default='12345')
    p.add_argument('--weighting', default='eq'); p.add_argument('--starts', type=int, default=6)
    p.add_argument('--max_nfev', type=int, default=300)
    p.add_argument('--proxy', action='store_true', help='proxy sigma instead of calibrated (like fitnp build default)')
    a = p.parse_args()
    core_name = a.core or f'{a.system}_core'
    spec = load_specs()[a.system]
    runs = [r for r in load_runs(a.system) if r['file'][2] in a.runs]
    t0 = time.time()
    P = gb_fit(importlib.import_module(core_name), spec, runs, [step_weights(spec, r, a.weighting) for r in runs],
               cal_sigma(a.system, list(spec['observables']), not a.proxy), starts=a.starts, max_nfev=a.max_nfev,
               seed=a.seed)
    out = ROOT / 'modeling' / 'greybox' / 'ens' / f'{core_name}_{a.runs}-{a.weighting}_s{a.seed}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(P, indent=1) + '\n')
    print(f'wrote {out.name} ({time.time() - t0:.0f}s) runs={[r["file"][:3] for r in runs]}')
