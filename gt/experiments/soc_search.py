"""Exhaustive small-subset blend / per-observable-splice search over saved LORO forecasts.

  python experiments/soc_search.py dirA dirB ... [--max 3] [--step 0.25] [--top 8]

Prints the best joint blends and, separately per observable, the best weightings - the per-observable optimum
is what the public score rewards (it is the plain mean over observables), so a splice of two different
weightings is a valid model (modeling/templates/predict_blend.py builds it).
"""
import argparse, itertools, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa

OBS = ['adopters_a', 'adopters_b']
SIG = calibrated_sigma('social_contagion', OBS)
ap = argparse.ArgumentParser()
ap.add_argument('dirs', nargs='+'); ap.add_argument('--max', type=int, default=3)
ap.add_argument('--step', type=float, default=0.25); ap.add_argument('--top', type=int, default=8)
a = ap.parse_args()
runs = load_runs('social_contagion')
Y = [np.array([[o[k] for k in OBS] for o in r['observations']]) for r in runs]
names, F = [], []
for d in a.dirs:
    p = ROOT / d
    names.append(p.name); F.append([np.load(p / f'loro__{r["file"][:-5]}.npy') for r in runs])
n = len(names)


def simplex(k, step):
    m = int(round(1 / step))
    for c in itertools.product(range(m + 1), repeat=k):
        if sum(c) == m and all(c):
            yield [x / m for x in c]


def sc(idx, w, obs):
    out = []
    for i in range(len(runs)):
        M = sum(wi * F[j][i] for wi, j in zip(w, idx))
        s = 1 / (1 + np.abs(M - Y[i]) / SIG)
        out.append(s[:, obs].mean(0) if obs is None else s[:, obs].mean())
    return float(np.mean(out)), np.array([np.mean(x) for x in out])


res = {None: [], 0: [], 1: []}
for k in range(1, a.max + 1):
    for idx in itertools.combinations(range(n), k):
        for w in ([[1.0]] if k == 1 else simplex(k, a.step)):
            for obs in (None, 0, 1):
                s, folds = sc(idx, w, obs)
                res[obs].append((s, idx, tuple(np.round(w, 2)), folds))
for obs, lab in ((None, 'joint'), (0, 'adopters_a'), (1, 'adopters_b')):
    print(f'--- best {lab} ---')
    for s, idx, w, folds in sorted(res[obs], key=lambda x: -x[0])[:a.top]:
        print(f'  {s:.4f}  ' + ' + '.join(f'{wi:.2f}*{names[j]}' for wi, j in zip(w, idx))
              + '   folds ' + ' '.join(f'{x:.3f}' for x in folds))
ba = max(res[0])[0]; bb = max(res[1])[0]
print(f'--- best per-observable splice: {(ba + bb) / 2:.4f}  (a {ba:.4f} + b {bb:.4f}) ---')
