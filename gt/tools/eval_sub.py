"""Score the current submission/<system>/predict.py on specific run files (proxy sigma).
  python tools/eval_sub.py <system> [run files...]   (default: latest run)"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import load_specs, make_context  # noqa
from score import proxy_sigma, score  # noqa


def eval_sub(system, files, folder=None):
    folder = folder or ROOT / 'submission' / system
    spec = importlib.util.spec_from_file_location(f'sub_{system}', folder / 'predict.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    ctx = make_context(load_specs()[system]); obs = ctx['observables']
    sig = proxy_sigma(system, obs)
    out = {}
    for f in files:
        r = json.loads(Path(f).read_text())
        P = m.predict(dict(r['initial']), [dict(a) for a in r['actions']], ctx)
        out[Path(f).name] = score(P, r['observations'], sig)
    return out


if __name__ == '__main__':
    system = sys.argv[1]
    files = sys.argv[2:] or [sorted((ROOT / 'data' / system / 'runs').glob('*.json'))[-1]]
    for f, (s, per) in eval_sub(system, files).items():
        print(f'{system:17s} {f}: {s:.3f}  ' + ' '.join(f'{k}={v:.2f}' for k, v in per.items()))
