"""Reservoir GRU seeds per leave-one-run-out fold, same recipe as the live GRU5 (modeling/gru.py trainer, hidden 32,
1000 epochs, lr 0.005, wd 1e-4, live center/scale). Saves the state dict and forecasts for every run.

  python experiments/res_gru_loro.py --fold 3 --seed 0          # train on runs != 003, tag 'loro'
  python experiments/res_gru_loro.py --fold 0 --seed 7          # fold 0 = all 4 runs (production seed)
Output: experiments/preds/res/<tag>/f<fold>_s<seed>.joblib  {'sd', 'preds': {stem: T x 4}, 'train': [...]}
"""
import argparse, os, sys, time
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
from gru import train, export, forecast  # noqa

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fold', type=int, required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--tag', default='loro'); p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--lr', type=float, default=0.005); p.add_argument('--hidden', type=int, default=32)
    a = p.parse_args()
    spec = load_specs()['reservoir']
    runs = load_runs('reservoir', extend=False)
    g = joblib.load(ROOT / 'modeling' / 'gru_models' / 'reservoir.joblib')
    center, scale = np.asarray(g['center']), np.asarray(g['scale'])
    train_runs = [r for r in runs if int(r['file'][:3]) != a.fold]
    t0 = time.time()
    net = train(spec, train_runs, center, scale, hidden=a.hidden, epochs=a.epochs, lr=a.lr, wd=1e-4, seed=a.seed)
    preds = {r['file'][:-5]: forecast(net, spec, r, center, scale) for r in runs}
    out = ROOT / 'experiments' / 'preds' / 'res' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({'sd': export(net), 'preds': preds, 'train': [r['file'] for r in train_runs], 'seed': a.seed,
                 'center': center, 'scale': scale}, out / f'f{a.fold}_s{a.seed}.joblib', compress=3)
    print(f'fold {a.fold} seed {a.seed} done in {time.time() - t0:.0f}s', flush=True)
