"""Edge-case tests for a reservoir candidate folder: extreme / toggling / tiny schedules, int inputs, odd initials.
  python experiments/res_edge.py <folder> [<folder> ...]"""
import importlib.util, sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import load_specs, make_context  # noqa
np.seterr(all='raise')
warnings.simplefilter('error')
spec = load_specs()['reservoir']; ctx = make_context(spec); obs = ctx['observables']; B = spec['bounds']
lo = {k: v[0] for k, v in B.items()}; hi = {k: v[1] for k, v in B.items()}; mid = {k: (v[0] + v[1]) / 2 for k, v in B.items()}
inits = [{'level': 400.0, 'inflow': 8.0, 'outflow': 4.0, 'quality': 0.78}, {'level': 600.0, 'inflow': 12.0, 'outflow': 8.0, 'quality': 0.94},
         {'level': 500, 'inflow': 10, 'outflow': 6, 'quality': 1}, {'level': 0.0, 'inflow': 0.0, 'outflow': 0.0, 'quality': 0.0},
         {'level': 2000.0, 'inflow': 30.0, 'outflow': 30.0, 'quality': 1.0}]
scheds = {'all-min': [lo] * 4000, 'all-max': [hi] * 4000, 'mid': [mid] * 4000,
          'toggle': [lo if i % 2 else hi for i in range(4000)], 'one': [hi], 'ten': [lo] * 10,
          'int': [{k: int(round(v)) for k, v in hi.items()}] * 500, 'pulse': [dict(spec['pulse'])] * 4000,
          'recovery': [dict(spec['recovery'])] * 4000}
for folder in sys.argv[1:]:
    s = importlib.util.spec_from_file_location('edge', Path(folder) / 'predict.py'); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    bad = []
    for name, sch in scheds.items():
        for init in inits:
            out = m.predict(dict(init), [dict(a) for a in sch], ctx)
            Y = np.array([[d[k] for k in obs] for d in out], float)
            if len(out) != len(sch) or not np.isfinite(Y).all():
                bad.append((name, init['level']))
        Y = np.array([[d[k] for k in obs] for d in m.predict(dict(inits[1]), [dict(a) for a in sch], ctx)])
        print(f'{Path(folder).parent.name:22s} {name:9s} level {Y[:,0].min():6.0f}..{Y[:,0].max():4.0f} (end {Y[-1,0]:4.0f}) '
              f'inflow {Y[:,1].min():5.2f}..{Y[:,1].max():5.2f} outflow {Y[:,2].min():5.2f}..{Y[:,2].max():5.2f} '
              f'quality {Y[:,3].min():.3f}..{Y[:,3].max():.3f}')
    print('FAILURES:', bad if bad else 'none')
