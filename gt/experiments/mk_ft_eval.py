"""Evaluate anchored fine-tunes (modeling/gru_ft.py) of the v4 market seeds against v4 itself.

For each tag: runs 001-006 scores of the 5-seed mean (calibrated sigma; holdout run marked *), and per-regime
agreement with v4 on eval-like 4,000-step schedules (should be ~1 outside rate-only regimes).

  python experiments/mk_ft_eval.py ft6 ft5 ft6n
"""
import json, sys
from pathlib import Path
import numpy as np
import joblib
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments', 'modeling'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
from schedules import eval_like  # noqa
from judge import calibrated_sigma  # noqa
import fmcore  # noqa
import grucore  # noqa
from mk_regimes import regimes  # noqa

SYS = 'market'
EX = ROOT / 'modeling' / 'gru_models' / 'extra'


def tag_sds(tag, seeds=range(5)):
    out = []
    for s in seeds:
        f = EX / f'{SYS}_{tag}_s{s}.joblib'
        if f.exists():
            g = joblib.load(f); out.append((s, g['sd'], g.get('runs')))
    return out


def main(tags):
    spec = load_specs()[SYS]; obs = list(spec['observables']); ctrls = list(spec['bounds'])
    sig = calibrated_sigma(SYS, obs)
    v4 = joblib.load(ROOT / 'submission' / SYS / 'model.joblib')
    c, s, lo, hi = (np.asarray(v4[k]) for k in ('center', 'scale', 'lo', 'hi'))
    base = v4['members'][0]['sds']
    runs = load_runs(SYS)
    E = lambda sds, y0n, u: np.clip(c + s * np.mean([grucore.run(sd, y0n, u) for sd in sds], 0), lo, hi)  # noqa
    sets = {'v4': (list(range(5)), base, None)}
    for t in tags:
        L = tag_sds(t)
        if L:
            sets[t] = ([x[0] for x in L], [x[1] for x in L], L[0][2])
    print('run scores (5-seed mean over the same seeds; * = not in that set\'s training runs):')
    for name, (ids, sds, tr) in sets.items():
        b = [base[i] for i in ids]
        row = []
        for r in runs:
            u = fmcore.normalize_actions(r['actions'], ctrls, spec['bounds'])
            y0n = (np.array([r['initial'][k] for k in obs]) - c) / s
            Y = np.array([[o[k] for k in obs] for o in r['observations']])
            a = (1 / (1 + np.abs(E(sds, y0n, u) - Y) / sig)).mean(0)
            star = '*' if tr is not None and r['file'] not in tr else ' '
            row.append(f'{r["file"][:3]}{star}{a.mean():.3f}({a[0]:.2f})')
        print(f'  {name:6s} seeds {ids}: ' + '  '.join(row))
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    for name, (ids, sds, _) in sets.items():
        if name == 'v4':
            continue
        b = [base[i] for i in ids]
        rng = np.random.default_rng(1)
        acc = {}
        for e in range(16):
            acts = eval_like(spec, 4000, rng, kind=e % 4)
            u = fmcore.normalize_actions(acts, ctrls, spec['bounds'])
            init = resets[e % len(resets)]['observation']
            y0n = (np.array([init[k] for k in obs]) - c) / s
            PA, PB = E(b, y0n, u), E(sds, y0n, u)
            lab = regimes(u)
            ag = 1 / (1 + np.abs(PA - PB) / sig)
            for L in np.unique(lab):
                m = lab == L
                acc.setdefault(L, []).append((m.sum(), ag[m].sum(0), (PB - PA)[m, 0].sum()))
        print(f'{name} vs v4 (same seeds) on eval-like schedules, per regime: agreement p/v/d, mean price diff')
        for L, v in sorted(acc.items()):
            n = sum(x[0] for x in v); ag = sum(x[1] for x in v) / n; dp = sum(x[2] for x in v) / n
            print(f'    {L:12s} {ag[0]:.2f}/{ag[1]:.2f}/{ag[2]:.2f}  dprice {dp:+.1f}')
        y0n = (np.array([100.0, 100.0, 100.0]) - c) / s
        for nm, act in [('rate', [1, 0]), ('pulse', [1, 1]), ('zero', [0, 0])]:
            u = np.tile(np.array(act, float), (4000, 1))
            PA, PB = E(b, y0n, u), E(sds, y0n, u)
            print(f'    const {nm:5s} price t100/400/4000: v4 {PA[99, 0]:.1f}/{PA[399, 0]:.1f}/{PA[-1, 0]:.1f}  '
                  f'{name} {PB[99, 0]:.1f}/{PB[399, 0]:.1f}/{PB[-1, 0]:.1f}')


if __name__ == '__main__':
    main(sys.argv[1:])
