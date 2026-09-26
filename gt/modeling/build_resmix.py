"""Build <root>/reservoir/ = hybrid (from submission/reservoir) blended per observable with the GRU ensemble.
  python modeling/build_resmix.py '{"quality": 0.5}' --root candidates/v8"""
import argparse, json, shutil, sys
from pathlib import Path
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import load_specs  # noqa
from score import load_runs  # noqa

p = argparse.ArgumentParser(); p.add_argument('weights'); p.add_argument('--root', required=True)
p.add_argument('--hybrid', default=str(ROOT / 'submission' / 'reservoir'))
a = p.parse_args()
spec = load_specs()['reservoir']; obs, controls = list(spec['observables']), list(spec['bounds'])
g = joblib.load(ROOT / 'modeling' / 'gru_models' / 'reservoir.joblib')
runs = load_runs('reservoir')
assert g['trained_on'] == [r['file'] for r in runs]
allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
lo, hi = allv.min(0), allv.max(0); pad = 0.1 * (hi - lo)
lo = np.where(lo >= 0, np.maximum(lo - pad, 0.0), lo - pad); hi = hi + pad
w = json.loads(a.weights)
out = Path(a.root).resolve() / 'reservoir'; out.mkdir(parents=True, exist_ok=True)
for f in out.glob('*'):
    if f.is_file():
        f.unlink()
for f in Path(a.hybrid).glob('*'):
    if f.is_file():
        shutil.copy(f, out / ('hybrid.py' if f.name == 'predict.py' else f.name))
shutil.copy(ROOT / 'modeling' / 'grucore.py', out / 'grucore.py')
shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_resmix.py', out / 'predict.py')
joblib.dump({'sds': g['sds'], 'center': g['center'], 'scale': g['scale'], 'observables': obs, 'controls': controls,
             'bounds': spec['bounds'], 'w_gru': [float(w.get(o, 0.0)) for o in obs], 'lo': lo.tolist(),
             'hi': hi.tolist()}, out / 'gru.joblib', compress=3)
print('built', out, 'GRU weights', w)
