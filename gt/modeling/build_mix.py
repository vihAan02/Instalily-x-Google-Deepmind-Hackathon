"""Build submission/<system>/ as a weighted mixture. Weights: JSON like '{"gb":0.75,"fm_et":0.25}'.
  python modeling/build_mix.py <system> '<weights json>' [grey-box params json, default <system>_params.json]"""
import json, shutil, sys, warnings
from pathlib import Path
import joblib
import numpy as np
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
import fmcore  # noqa
from fm import fit  # noqa


def build(system, weights, gb_params=None):
    spec = load_specs()[system]; obs, controls = list(spec['observables']), list(spec['bounds'])
    runs = load_runs(system)
    allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
    center, scale = allv.mean(0), np.maximum(allv.std(0), 1e-9)
    grus = {}
    for name, fname in (('gru', system), ('gru_teach', f'{system}_teach')):
        if weights.get(name, 0) > 0:
            g = joblib.load(ROOT / 'modeling' / 'gru_models' / f'{fname}.joblib')
            assert g['trained_on'] == [r['file'] for r in runs], ('GRU not trained on current runs', g['trained_on'])
            if grus:   # every GRU member must share the payload normalization
                assert np.allclose(g['center'], center) and np.allclose(g['scale'], scale), name
            center, scale = np.asarray(g['center']), np.asarray(g['scale'])   # GRU trained in this normalization
            grus[name] = g
    lo, hi = allv.min(0), allv.max(0); pad = 0.1 * (hi - lo)
    lo = np.where(lo >= 0, np.maximum(lo - pad, 0.0), lo - pad); hi = hi + pad
    members = []
    for name, w in weights.items():
        if w <= 0:
            continue
        if name.startswith('fm_'):
            ms = fit(spec, runs, name[3:], center, scale)
            for mm in ms:
                if hasattr(mm, 'n_jobs'):
                    mm.set_params(n_jobs=1)
            members.append({'type': 'fm', 'kind': name[3:], 'weight': w, 'models': ms})
        elif name in ('gru', 'gru_teach'):
            members.append({'type': 'gru', 'weight': w, 'sds': grus[name]['sds']})
        elif name == 'gb':
            P = json.loads(Path(gb_params or ROOT / 'modeling' / 'greybox' / f'{system}_params.json').read_text())
            members.append({'type': 'gb', 'weight': w, 'params': P})
    payload = {'family': system, 'observables': obs, 'controls': controls, 'bounds': spec['bounds'],
               'u_ref': fmcore.normalize_actions([spec['recovery']], controls, spec['bounds'])[0].tolist(),
               'center': center.tolist(), 'scale': scale.tolist(), 'lo': lo.tolist(), 'hi': hi.tolist(),
               'members': members, 'gb_core': f'{system}_core', 'weights': weights,
               'trained_on': [r['file'] for r in runs]}
    out = ROOT / 'submission' / system
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*'):
        if f.is_file():
            f.unlink()
    joblib.dump(payload, out / 'model.joblib', compress=3)
    shutil.copy(ROOT / 'modeling' / 'fmcore.py', out / 'fmcore.py')
    if grus:
        shutil.copy(ROOT / 'modeling' / 'grucore.py', out / 'grucore.py')
    if weights.get('gb', 0) > 0:
        shutil.copy(ROOT / 'modeling' / 'greybox' / 'xp.py', out / 'xp.py')
        shutil.copy(ROOT / 'modeling' / 'greybox' / f'{system}_core.py', out / f'{system}_core.py')
    shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_mix.py', out / 'predict.py')
    print(f'built {system}: {weights}  {(out / "model.joblib").stat().st_size / 1024:.0f} KiB')


if __name__ == '__main__':
    build(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
