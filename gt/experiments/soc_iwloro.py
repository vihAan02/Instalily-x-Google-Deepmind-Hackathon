"""LORO scored the way the public metric averages: plain, and importance-weighted to the regime mixture of the
scored episodes (soc4.EVAL_MIX). Also reports the zero-control and pulse subsets separately.

  python experiments/soc_iwloro.py dirA dirB ...
"""
import sys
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
runs = load_runs('social_contagion')
W = soc4.iw_weights(runs, E.SPEC['bounds'])
REG = [soc4.regime(np.array([[a[c] for c in soc4.CTR] for a in r['actions']], float), E.SPEC['bounds'])
       for r in runs]
Y = [np.array([[o[k] for k in OBS] for o in r['observations']]) for r in runs]
print(f'{"model":32s} {"LORO":>6s} {"IW-LORO":>8s} {"IWa":>6s} {"IWb":>6s} {"zero":>6s} {"pulse":>6s}   folds (IW)')
for d in sys.argv[1:]:
    p = ROOT / d
    plain, iw, z, pu, folds = [], [], [], [], []
    iwo = []
    for i, r in enumerate(runs):
        F = np.load(p / f'loro__{r["file"][:-5]}.npy')
        so = 1 / (1 + np.abs(F - Y[i]) / SIG)
        s = so.mean(1)
        plain.append(s.mean())
        folds.append(np.average(s, weights=W[i]))
        iw.append((s * W[i]).sum())
        iwo.append((so * W[i][:, None]).sum(0))
        m0 = REG[i] == 0
        if m0.any():
            z.append(s[m0].mean())
        m7 = REG[i] == 7
        if m7.any():
            pu.append(s[m7].mean())
    n = [W[i].sum() for i in range(len(runs))]
    o = np.sum(iwo, 0) / sum(n)
    print(f'{p.name:32s} {np.mean(plain):6.4f} {sum(iw) / sum(n):8.4f} {o[0]:6.4f} {o[1]:6.4f} '
          f'{np.mean(z):6.3f} {np.mean(pu):6.3f}   ' + ' '.join(f'{x:.3f}' for x in folds))
