"""Edge tests + reproduction check for an ad_auction candidate folder (the Sunday robustness sweep, ad only).
  python experiments/ad_edge.py candidates/v23a_ad_seg3/ad_auction [--lab core:params.json]"""
import sys, json, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'experiments'), str(ROOT / 'tools')]
import ad_long as AL, ad_lab as L  # noqa
warnings.simplefilter('error')        # numeric warnings count as errors
np.seterr(all='raise')
folder = sys.argv[1]
f = AL.make_predictor(folder)
b = AL.SPEC['bounds']; mn = {k: v[0] for k, v in b.items()}; mx = {k: v[1] for k, v in b.items()}
mid = {k: (v[0] + v[1]) / 2 for k, v in b.items()}
ints = {'bid': 2, 'budget_cap': 50, 'targeting_breadth': 1}
cases = {'all-min': [mn] * 4000, 'all-max': [mx] * 4000, 'mid': [mid] * 4000,
         'toggle': [mn if t % 2 else mx for t in range(4000)], 'int-typed': [ints] * 4000,
         'bid0-budget5': [{'bid': 0.0, 'budget_cap': 5.0, 'targeting_breadth': 0.5}] * 4000,
         '1-step': [mid], '10-step': [mx] * 10}
inits = {'min': {'win_rate': 0.25, 'spend': 10.0, 'conversions': 0.4}, 'max': {'win_rate': 0.5, 'spend': 30.0, 'conversions': 1.5},
         'int': {'win_rate': 0, 'spend': 20, 'conversions': 1}}
bad = 0
for cn, acts in cases.items():
    for iname, ini in inits.items():
        try:
            Y = f(ini, [dict(a) for a in acts])
            ok = Y.shape == (len(acts), 3) and np.all(np.isfinite(Y))
        except Exception as e:  # noqa
            ok, Y = False, None; print('ERROR', cn, iname, repr(e)[:200])
        bad += not ok
    print(f'{cn:13s} ok={ok} last={np.round(Y[-1], 3).tolist() if Y is not None else None}')
print('edge failures:', bad)
if len(sys.argv) > 3:
    core_name, pp = sys.argv[3].split(':', 1)
    core = L.load_core(core_name); P = json.loads(Path(pp).read_text())
    for r in L.runs_all():
        A = f(r['initial'], r['actions']); B = np.clip(L.forecast(core, P, r), AL.LO, AL.HI)
        print(r['file'], 'max |predict - lab| =', float(np.abs(A - B).max()))
