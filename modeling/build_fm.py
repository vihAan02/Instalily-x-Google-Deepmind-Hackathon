"""Fit M1 on all runs and write submission/<system>/ (predict.py, fmcore.py, model.joblib).

  python modeling/build_fm.py [systems...]
"""
import shutil
import sys
import warnings
from pathlib import Path
import joblib
import numpy as np

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'modeling'))
from specs import SYSTEMS, load_specs  # noqa: E402
from score import load_runs  # noqa: E402
import fmcore  # noqa: E402
from fm import fit  # noqa: E402

# chosen from leave-one-run-out CV (2026-09-23, 3 runs/system)
KINDS = {'epidemic': ['hgb', 'et'], 'market': ['et'], 'traffic': ['et'], 'power_grid': ['ridge', 'hgb'],
         'supply_chain': ['hgb'], 'wildlife': ['ridge', 'hgb', 'et'], 'reservoir': ['hgb'],
         'ad_auction': ['ridge', 'hgb', 'et'], 'social_contagion': ['ridge', 'hgb'], 'hospital_queue': ['hgb']}


def build(system):
    spec = load_specs()[system]
    obs, controls = list(spec['observables']), list(spec['bounds'])
    runs = load_runs(system)
    allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
    center, scale = allv.mean(axis=0), np.maximum(allv.std(axis=0), 1e-9)
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    pad = 0.05 * (hi - lo)
    lo = np.where(lo >= 0, np.maximum(lo - pad, 0.0), lo - pad)
    hi = hi + pad
    models = {}
    for kind in KINDS[system]:
        ms = fit(spec, runs, kind, center, scale)
        for m in ms:
            if hasattr(m, 'n_jobs'):
                m.set_params(n_jobs=1)
        models[kind] = ms
    payload = {'family': system, 'observables': obs, 'controls': controls, 'bounds': spec['bounds'],
               'u_ref': fmcore.normalize_actions([spec['recovery']], controls, spec['bounds'])[0].tolist(),
               'center': center.tolist(), 'scale': scale.tolist(), 'lo': lo.tolist(), 'hi': hi.tolist(),
               'kinds': KINDS[system], 'models': models, 'trained_on': [r['file'] for r in runs]}
    out = ROOT / 'submission' / system
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, out / 'model.joblib', compress=3)
    shutil.copy(ROOT / 'modeling' / 'fmcore.py', out / 'fmcore.py')
    shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_fm.py', out / 'predict.py')
    print(f'{system}: {KINDS[system]} trained on {len(runs)} runs, {(out / "model.joblib").stat().st_size/1024:.0f} KiB')


if __name__ == '__main__':
    for s in sys.argv[1:] or SYSTEMS:
        build(s)
