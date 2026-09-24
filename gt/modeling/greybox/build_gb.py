"""Write submission/<system>/ for a grey-box core using modeling/greybox/<system>_params.json."""
import json, shutil, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import load_specs  # noqa
from score import load_runs  # noqa


def build(system):
    spec = load_specs()[system]; runs = load_runs(system); obs = list(spec['observables'])
    allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
    lo, hi = allv.min(0), allv.max(0); pad = 0.25 * (hi - lo)
    lo = np.where(lo >= 0, np.maximum(lo - pad, 0.0), lo - pad); hi = hi + pad
    cfg = {'family': system, 'core': f'{system}_core', 'observables': obs, 'controls': list(spec['bounds']),
           'params': json.loads((ROOT / 'modeling' / 'greybox' / f'{system}_params.json').read_text()),
           'lo': lo.tolist(), 'hi': hi.tolist(), 'center': allv.mean(0).tolist(),
           'trained_on': [r['file'] for r in runs]}
    out = ROOT / 'submission' / system
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*'):
        if f.is_file():
            f.unlink()
    (out / 'greybox.json').write_text(json.dumps(cfg, indent=1) + '\n')
    shutil.copy(ROOT / 'modeling' / 'greybox' / 'xp.py', out / 'xp.py')
    shutil.copy(ROOT / 'modeling' / 'greybox' / f'{system}_core.py', out / f'{system}_core.py')
    shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_greybox.py', out / 'predict.py')
    print('built', out)


if __name__ == '__main__':
    for s in sys.argv[1:]:
        build(s)
