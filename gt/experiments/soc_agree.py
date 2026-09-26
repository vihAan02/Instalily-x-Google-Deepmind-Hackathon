"""Agreement of 4,000-step eval-like forecasts between saved social_contagion parameter sets (identifiability).

  python experiments/soc_agree.py core_module label=params.json label2=params2.json ...
  (a label may be core:module:params.json to compare different cores)
"""
import importlib, itertools, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import soc_gb_eval as E  # noqa
from fitnp import simulate  # noqa

default = sys.argv[1]
sets = {}
for a in sys.argv[2:]:
    lab, rest = a.split('=')
    core_name, pfile = rest.split(':') if ':' in rest else (default, rest)
    sets[lab] = (importlib.import_module(core_name), json.loads(Path(pfile).read_text()))
sch = E.eval_schedules()
F = {k: [simulate(c, P, y0, u) for y0, u in sch] for k, (c, P) in sets.items()}
print('pairwise agreement (mean 1/(1+|d|/sigma) over 8 eval-like 4,000-step schedules; per obs a, b):')
for a, b in itertools.combinations(F, 2):
    s = np.array([E.sc(x, y).mean(0) for x, y in zip(F[a], F[b])]).mean(0)
    print(f'  {a:>10s} vs {b:<10s} {s.mean():.3f} {np.round(s, 3)}')
for k in F:
    print(f'  {k:>10s} mean level t>=1000 {np.round(np.mean([f[1000:].mean(0) for f in F[k]], 0), 1)}')
