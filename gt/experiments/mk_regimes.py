"""Market: where do two forecasters differ on eval-like 4,000-step schedules, by control regime?

Regimes per step: zero (both ~0), rate-only, tax-only, both; and phase: in-pulse vs recovery after rate-only /
tax-only / both. Reports the metric agreement (calibrated sigma) and the mean price difference per regime, plus the
share of steps in each regime (with the synthetic eval-like generator).

  python experiments/mk_regimes.py
"""
import json, sys
from pathlib import Path
import numpy as np
import joblib
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments', 'modeling'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from schedules import eval_like  # noqa
from judge import calibrated_sigma  # noqa
import fmcore  # noqa
import grucore  # noqa
from mk_seeds import v4_seeds  # noqa

SYS = 'market'


def regimes(u):
    """u normalized to [0,1] per control. Label per step."""
    r, x = u[:, 0] > 0.05, u[:, 1] > 0.05
    lab = np.where(r & x, 'both', np.where(r, 'rate', np.where(x, 'tax', 'zero'))).astype(object)
    # recovery steps get the label of the last non-zero regime
    last = 'start'
    out = []
    for l in lab:
        if l != 'zero':
            last = l; out.append(l)
        else:
            out.append('zero<-' + last)
    return np.array(out)


def ens(sds, c, s, y0n, u, lo, hi):
    return np.clip(c + s * np.mean([grucore.run(sd, y0n, u) for sd in sds], 0), lo, hi)


if __name__ == '__main__':
    spec = load_specs()[SYS]; obs = list(spec['observables']); ctrls = list(spec['bounds'])
    sig = calibrated_sigma(SYS, obs)
    v4, sds = v4_seeds()
    c, s, lo, hi = (np.asarray(v4[k]) for k in ('center', 'scale', 'lo', 'hi'))
    A = [sds[i] for i in range(10)]
    B = joblib.load(ROOT / 'candidates' / 'v17_mk_gru10_r12346' / SYS / 'model.joblib')['members'][0]['sds']
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    rng = np.random.default_rng(1)
    rows = []
    for e in range(24):
        acts = eval_like(spec, 4000, rng, kind=e % 4)
        u = fmcore.normalize_actions(acts, ctrls, spec['bounds'])
        init = resets[e % len(resets)]['observation']
        y0n = (np.array([init[k] for k in obs]) - c) / s
        PA, PB = ens(A, c, s, y0n, u, lo, hi), ens(B, c, s, y0n, u, lo, hi)
        lab = regimes(u)
        ag = 1 / (1 + np.abs(PA - PB) / sig)
        for L in np.unique(lab):
            m = lab == L
            rows.append((e % 4, L, m.sum(), ag[m].mean(0), (PB - PA)[m].mean(0), PA[m, 0].mean(), PB[m, 0].mean()))
    print('GRU10 (runs 1-4) vs GRU10+006: by regime (all kinds)')
    labs = sorted(set(r[1] for r in rows))
    tot = sum(r[2] for r in rows)
    for L in labs:
        R = [r for r in rows if r[1] == L]; n = sum(r[2] for r in R)
        w = np.array([r[2] for r in R], float)
        agm = np.average([r[3] for r in R], axis=0, weights=w); dm = np.average([r[4] for r in R], axis=0, weights=w)
        pa = np.average([r[5] for r in R], weights=w); pb = np.average([r[6] for r in R], weights=w)
        print(f'  {L:12s} share {n / tot:5.1%}  agreement p/v/d {agm[0]:.2f}/{agm[1]:.2f}/{agm[2]:.2f}  '
              f'mean diff (B-A) p {dm[0]:+.1f} v {dm[1]:+.2f} d {dm[2]:+.1f}   price A {pa:.1f} B {pb:.1f}')
    for k in range(4):
        R = [r for r in rows if r[0] == k]; w = np.array([r[2] for r in R], float)
        agm = np.average([r[3] for r in R], axis=0, weights=w)
        print(f'  kind {k}: agreement p/v/d {agm[0]:.2f}/{agm[1]:.2f}/{agm[2]:.2f}')
