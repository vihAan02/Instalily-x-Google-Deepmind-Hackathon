"""Greedy per-observable blend search scored by IW-LORO (the judge that matched the public delta to 0.005 on
v29/v30). Integer weights, one model added per round; prints the path so a stable stopping point is visible.

  python experiments/soc_iwblend.py dirA dirB ... [--rounds 5]
"""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
import soc_gb_eval as E  # noqa
import soc4  # noqa

OBS = ['adopters_a', 'adopters_b']
SIG = calibrated_sigma('social_contagion', OBS)
ap = argparse.ArgumentParser()
ap.add_argument('dirs', nargs='+'); ap.add_argument('--rounds', type=int, default=5)
a = ap.parse_args()
runs = load_runs('social_contagion')
Y = [np.array([[o[k] for k in OBS] for o in r['observations']]) for r in runs]
W = soc4.iw_weights(runs, E.SPEC['bounds'])
DEN = sum(w.sum() for w in W)
F = {}
for d in a.dirs:
    p = ROOT / d
    F[p.name] = [np.load(p / f'loro__{r["file"][:-5]}.npy') for r in runs]
names = list(F)


def iw(counts, obs):
    tot = sum(counts.values())
    s = np.zeros(2)
    for i in range(len(runs)):
        M = sum(c * F[n][i] for n, c in counts.items() if c) / tot
        s += ((1 / (1 + np.abs(M - Y[i]) / SIG)) * W[i][:, None]).sum(0)
    s /= DEN
    return s.mean() if obs is None else s[obs]


for obs, lab in ((None, 'joint'), (0, 'a    '), (1, 'b    ')):
    counts, best = {}, -1
    for rnd in range(a.rounds):
        s, n = max((iw({**counts, k: counts.get(k, 0) + 1}, obs), k) for k in names)
        if s <= best + 2e-4:
            break
        counts[n] = counts.get(n, 0) + 1; best = s
        print(f'  {lab} round {rnd + 1}: +{n:26s} -> IW-LORO {s:.4f}')
    print(f'  {lab} -> {counts}  {best:.4f}')
