"""Refit a grey-box on all runs with a data-weighting recipe from the branch tests (eq / late / evalw).

  python modeling/greybox/build_gb_weighted.py <system> late [--starts 6] [--runs 1234]
"""
import argparse, importlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma  # noqa
from branches import gb_fit, step_weights  # noqa

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('system'); p.add_argument('weighting')
    p.add_argument('--starts', type=int, default=6); p.add_argument('--runs', default='12345')
    a = p.parse_args()
    spec = load_specs()[a.system]
    runs = [r for r in load_runs(a.system) if r['file'][2] in a.runs]
    core = importlib.import_module(f'{a.system}_core')
    P = gb_fit(core, spec, runs, [step_weights(spec, r, a.weighting) for r in runs],
               proxy_sigma(a.system, list(spec['observables'])), starts=a.starts)
    out = ROOT / 'modeling' / 'greybox' / f'{a.system}_params_{a.runs}-{a.weighting}.json'
    out.write_text(json.dumps(P, indent=1) + '\n')
    print('wrote', out, [r['file'] for r in runs])
