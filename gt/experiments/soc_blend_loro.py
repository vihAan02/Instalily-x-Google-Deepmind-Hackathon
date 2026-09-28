"""LORO score of forecast blends from saved leave-one-run-out predictions (no refitting).
  python experiments/soc_blend_loro.py dirA dirB [dirC ...] [--w 0.5,0.5]
Each dir holds loro__<run>.npy files (experiments/preds/soc4/<tag> or experiments/preds/soc_gb/<tag>)."""
import sys, itertools
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
OBS = ['adopters_a', 'adopters_b']; SIG = calibrated_sigma('social_contagion', OBS)
args = [a for a in sys.argv[1:] if not a.startswith('--w')]
w = None
for a in sys.argv[1:]:
    if a.startswith('--w'):
        w = [float(x) for x in a.split('=')[1].split(',')]
dirs = [ROOT / d for d in args]
runs = load_runs('social_contagion')
def score(ws):
    out = []
    for r in runs:
        Y = np.array([[o[k] for k in OBS] for o in r['observations']])
        F = sum(wi * np.load(d / f'loro__{r["file"][:-5]}.npy') for wi, d in zip(ws, dirs)) / sum(ws)
        out.append((1 / (1 + np.abs(F - Y) / SIG)).mean())
    return np.array(out)
for i, d in enumerate(dirs):
    s = score([1.0 if j == i else 0.0 for j in range(len(dirs))])
    print(f'{d.name:28s} LORO {s.mean():.3f}  {np.round(s, 3)}')
grid = [w] if w else [c for c in itertools.product(*[np.arange(0, 1.01, 0.25)] * len(dirs)) if abs(sum(c) - 1) < 1e-9 and max(c) < 1]
best = sorted(((score(list(c)).mean(), c) for c in grid), reverse=True)[:5]
for m, c in best:
    print(f'blend {np.round(c, 2)} LORO {m:.3f}  {np.round(score(list(c)), 3)}')
