"""Build an M1 + GRU ensemble submission: python modeling/build_ens.py <system> [--w_fm 0.5]"""
import argparse, shutil, sys, warnings
from pathlib import Path
import joblib
import numpy as np
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'modeling'))
from specs import load_specs  # noqa
from score import load_runs  # noqa
import fmcore  # noqa
from fm import fit  # noqa
from build_fm import KINDS  # noqa


def build(system, w_fm=0.5, use_fm=True):
    spec = load_specs()[system]; obs, controls = list(spec['observables']), list(spec['bounds'])
    runs = load_runs(system)
    g = joblib.load(ROOT / 'modeling' / 'gru_models' / f'{system}.joblib')
    center, scale = np.asarray(g['center']), np.asarray(g['scale'])
    allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
    lo, hi = allv.min(0), allv.max(0); pad = 0.05 * (hi - lo)
    lo = np.where(lo >= 0, np.maximum(lo - pad, 0.0), lo - pad); hi = hi + pad
    fm_models = {}
    if use_fm:
        for kind in KINDS[system]:
            ms = fit(spec, runs, kind, center, scale)
            for m in ms:
                if hasattr(m, 'n_jobs'):
                    m.set_params(n_jobs=1)
            fm_models[kind] = ms
    payload = {'family': system, 'observables': obs, 'controls': controls, 'bounds': spec['bounds'],
               'u_ref': fmcore.normalize_actions([spec['recovery']], controls, spec['bounds'])[0].tolist(),
               'center': center.tolist(), 'scale': scale.tolist(), 'lo': lo.tolist(), 'hi': hi.tolist(),
               'fm_kinds': KINDS[system] if use_fm else [], 'fm_models': fm_models, 'w_fm': w_fm,
               'gru_sds': g['sds'], 'w_gru': 1.0 - w_fm if use_fm else 1.0,
               'trained_on': [r['file'] for r in runs]}
    out = ROOT / 'submission' / system
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*'):
        if f.is_file():
            f.unlink()
    joblib.dump(payload, out / 'model.joblib', compress=3)
    shutil.copy(ROOT / 'modeling' / 'fmcore.py', out / 'fmcore.py')
    shutil.copy(ROOT / 'modeling' / 'grucore.py', out / 'grucore.py')
    shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_ens.py', out / 'predict.py')
    print(f'built {system}: fm={payload["fm_kinds"]} w_fm={w_fm} gru seeds={len(g["sds"])} '
          f'{(out / "model.joblib").stat().st_size/1024:.0f} KiB')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('systems', nargs='+')
    p.add_argument('--w_fm', type=float, default=0.5); p.add_argument('--gru_only', action='store_true')
    a = p.parse_args()
    for s in a.systems:
        build(s, a.w_fm, not a.gru_only)
