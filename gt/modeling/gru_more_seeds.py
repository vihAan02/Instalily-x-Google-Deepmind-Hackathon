"""Extra GRU seeds with the exact recipe of a live bundle's GRU member (original trainer modeling/gru.py, same runs,
same center/scale), saved one file per seed: modeling/gru_models/extra/<system>_<tag>_s<seed>.joblib.

  python modeling/gru_more_seeds.py market --runs 1234 --seed 5 --tag v4 [--epochs 1000 --lr 0.005 --hidden 32]
  python modeling/gru_more_seeds.py market --merge --tag v4      # -> list of state dicts in <system>_<tag>_extra.joblib
"""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
import torch  # noqa
torch.set_num_threads(1)
from gru import train, export  # noqa

OUT = ROOT / 'modeling' / 'gru_models' / 'extra'

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('system'); p.add_argument('--runs', default='1234'); p.add_argument('--seed', type=int, default=5)
    p.add_argument('--tag', default='v4'); p.add_argument('--merge', action='store_true')
    p.add_argument('--hidden', type=int, default=32); p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--lr', type=float, default=0.005); p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--bundle', default=None, help='live bundle whose center/scale to reuse (default submission/<system>)')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.merge:
        files = sorted(OUT.glob(f'{a.system}_{a.tag}_s*.joblib'), key=lambda f: int(f.stem.rsplit('_s', 1)[1]))
        sds = [joblib.load(f)['sd'] for f in files]
        joblib.dump({'sds': sds, 'seeds': [f.stem for f in files]}, OUT / f'{a.system}_{a.tag}_extra.joblib')
        print(f'merged {len(sds)} seeds -> {OUT / f"{a.system}_{a.tag}_extra.joblib"}')
        raise SystemExit(0)
    spec = load_specs()[a.system]
    runs = [r for r in load_runs(a.system, extend=False) if r['file'][2] in a.runs]
    m = joblib.load(Path(a.bundle or ROOT / 'submission' / a.system) / 'model.joblib')
    center, scale = np.asarray(m['center']), np.asarray(m['scale'])
    net = train(spec, runs, center, scale, hidden=a.hidden, epochs=a.epochs, lr=a.lr, wd=a.wd, seed=a.seed)
    joblib.dump({'sd': export(net), 'runs': [r['file'] for r in runs], 'seed': a.seed,
                 'kw': dict(hidden=a.hidden, epochs=a.epochs, lr=a.lr, wd=a.wd)},
                OUT / f'{a.system}_{a.tag}_s{a.seed}.joblib')
    print(f'{a.system} {a.tag} seed {a.seed} done on {[r["file"] for r in runs]}', flush=True)
