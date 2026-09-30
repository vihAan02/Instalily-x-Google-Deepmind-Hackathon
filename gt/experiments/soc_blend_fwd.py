"""Greedy forward blend selection over saved LORO forecasts (integer weights, per observable and joint).

  python experiments/soc_blend_fwd.py dirA dirB ... [--rounds 6] [--per_obs]

Greedy with replacement keeps the search small (one model added per round, weights = counts), which is far less
prone to selection bias than optimising free weights over many candidates. Prints the path so the gain per round
is visible and a stopping point can be chosen by eye.
"""
import argparse, sys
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
ap.add_argument('dirs', nargs='+'); ap.add_argument('--rounds', type=int, default=6)
ap.add_argument('--per_obs', action='store_true')
a = ap.parse_args()
runs = load_runs('social_contagion')
Y = [np.array([[o[k] for k in OBS] for o in r['observations']]) for r in runs]
F = {}
for d in a.dirs:
    p = ROOT / d
    F[p.name] = [np.load(p / f'loro__{r["file"][:-5]}.npy') for r in runs]
names = list(F)


def score(counts, obs=None):
    tot = sum(counts.values())
    out = []
    for i in range(len(runs)):
        M = sum(c * F[n][i] for n, c in counts.items() if c) / tot
        s = 1 / (1 + np.abs(M - Y[i]) / SIG)
        out.append(s.mean() if obs is None else s[:, obs].mean())
    return float(np.mean(out)), np.array([np.mean(x) for x in [
        (1 / (1 + np.abs(sum(c * F[n][i] for n, c in counts.items() if c) / tot - Y[i]) / SIG))
        [:, slice(None) if obs is None else obs] for i in range(len(runs))]])


def greedy(obs, label):
    counts, best = {}, -1
    for rnd in range(a.rounds):
        cand = sorted(((score({**counts, n: counts.get(n, 0) + 1}, obs)[0], n) for n in names), reverse=True)
        s, n = cand[0]
        if s <= best + 1e-5:
            break
        counts[n] = counts.get(n, 0) + 1
        best = s
        _, folds = score(counts, obs)
        print(f'  {label} round {rnd + 1}: +{n:28s} -> {s:.4f}  folds ' + ' '.join(f'{x:.3f}' for x in folds))
    return counts, best


print('singles:')
for n in names:
    s, folds = score({n: 1})
    sa = score({n: 1}, 0)[0]; sb = score({n: 1}, 1)[0]
    print(f'  {n:30s} {s:.4f}  (a {sa:.3f} b {sb:.3f})  folds ' + ' '.join(f'{x:.3f}' for x in folds))
print('joint greedy:')
cj, bj = greedy(None, 'joint')
print(f'  -> {cj}  LORO {bj:.4f}')
if a.per_obs:
    print('per-observable greedy:')
    ca, ba = greedy(0, 'a   ')
    cb, bb = greedy(1, 'b   ')
    print(f'  a -> {ca}  ({ba:.4f})')
    print(f'  b -> {cb}  ({bb:.4f})')
    print(f'  SPLICE LORO {(ba + bb) / 2:.4f}')
