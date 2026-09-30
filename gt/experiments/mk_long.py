"""Market: long-horizon behaviour of individual GRU seeds (no ground truth beyond t=800).

Rolls every seed of a set of GRU bundles over eval-like 4,000-step schedules (experiments/schedules.py) and reports
  - seed spread: mean metric agreement of each seed with the seed-mean, per time window
  - ensemble-vs-ensemble agreement (e.g. GRU5 vs GRU10, v4 vs +006)
  - long-run levels under constant zero controls / full pulse / rate alone / tax alone.

  python experiments/mk_long.py [--n 16]
"""
import argparse, json, sys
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

SYS = 'market'
EX = ROOT / 'modeling' / 'gru_models' / 'extra'
WIN = [(0, 200), (200, 800), (800, 2000), (2000, 4000)]


def seed_sets():
    v4 = joblib.load(ROOT / 'submission' / SYS / 'model.joblib')
    v4sds = v4['members'][0]['sds']
    ex = joblib.load(EX / f'{SYS}_v4_extra.joblib')['sds'] if (EX / f'{SYS}_v4_extra.joblib').exists() else \
        [joblib.load(EX / f'{SYS}_v4_s{s}.joblib')['sd'] for s in range(5, 10)]
    r6 = joblib.load(ROOT / 'candidates' / 'v17_mk_gru10_r12346' / SYS / 'model.joblib')['members'][0]['sds']
    return v4, {'v4_0-4': list(v4sds), 'v4_5-9': list(ex[-5:]), 'r12346_0-9': list(r6)}


def roll(sds, y0n, u):
    return np.stack([grucore.run(sd, y0n, u) for sd in sds])  # S x T x O (normalized)


def main(n):
    spec = load_specs()[SYS]; obs = list(spec['observables']); ctrls = list(spec['bounds'])
    sig = calibrated_sigma(SYS, obs)
    v4, sets = seed_sets()
    c, s = np.asarray(v4['center']), np.asarray(v4['scale'])
    lo, hi = np.asarray(v4['lo']), np.asarray(v4['hi'])
    print('calibrated sigma', dict(zip(obs, sig.round(3))), 'seeds', {k: len(v) for k, v in sets.items()})
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    rng = np.random.default_rng(0)
    spread = {k: [] for k in sets}; cross = {}
    for e in range(n):
        acts = eval_like(spec, 4000, rng, kind=e % 4)
        u = fmcore.normalize_actions(acts, ctrls, spec['bounds'])
        init = resets[e % len(resets)]['observation']
        y0n = (np.array([init[k] for k in obs]) - c) / s
        P = {k: np.clip(c + s * roll(v, y0n, u), lo, hi) for k, v in sets.items()}
        for k, A in P.items():
            m = A.mean(0)
            a = 1 / (1 + np.abs(A - m) / sig)  # S x T x O
            spread[k].append([[a[:, t0:t1, j].mean() for j in range(len(obs))] for t0, t1 in WIN])
        ens = {'GRU5(v4)': P['v4_0-4'].mean(0), 'GRU5b': P['v4_5-9'].mean(0),
               'GRU10': np.concatenate([P['v4_0-4'], P['v4_5-9']]).mean(0), 'GRU10+006': P['r12346_0-9'].mean(0)}
        for a_, b_ in [('GRU5(v4)', 'GRU5b'), ('GRU5(v4)', 'GRU10'), ('GRU10', 'GRU10+006'), ('GRU5(v4)', 'GRU10+006')]:
            ag = 1 / (1 + np.abs(ens[a_] - ens[b_]) / sig)
            cross.setdefault(f'{a_}~{b_}', []).append([[ag[t0:t1, j].mean() for j in range(len(obs))] for t0, t1 in WIN])
    print('\nseed-vs-own-set-mean agreement per window (price/volume/depth):')
    for k, v in spread.items():
        v = np.mean(v, 0)
        print(f'  {k:12s} ' + ' | '.join(f'{t0}-{t1}: ' + '/'.join(f'{x:.2f}' for x in row) for (t0, t1), row in zip(WIN, v)))
    print('\nensemble-vs-ensemble agreement:')
    for k, v in cross.items():
        v = np.mean(v, 0)
        print(f'  {k:22s} ' + ' | '.join(f'{t0}-{t1}: ' + '/'.join(f'{x:.2f}' for x in row) for (t0, t1), row in zip(WIN, v)))
    # constant-control long runs from a mid reset
    y0n = (np.array([100.0, 100.0, 100.0]) - c) / s
    print('\nconstant controls, 4,000 steps from (100,100,100): value at t=100/400/800/2000/4000 (price, volume, depth)')
    for name, a in [('zero', [0, 0]), ('pulse', [0.1, 0.05]), ('rate', [0.1, 0]), ('tax', [0, 0.05])]:
        u = np.tile(np.array(a, float) / np.array([0.1, 0.05]), (4000, 1))
        for k, v in sets.items():
            A = np.clip(c + s * roll(v, y0n, u), lo, hi)
            m = A.mean(0); sd = A.std(0)
            txt = '  '.join(f't{t}: ' + ','.join(f'{m[t-1, j]:.1f}' for j in range(3)) for t in (100, 400, 800, 2000, 4000))
            print(f'  {name:5s} {k:12s} {txt}   seed-sd@4000 ' + ','.join(f'{x:.1f}' for x in sd[-1]))
    # pulse then long recovery
    print('\npulse 100 then zero 3,900: price at t=100/200/400/800/2000/4000 per set (mean, seed sd)')
    for name, a in [('pulse', [1, 1]), ('rate', [1, 0]), ('tax', [0, 1])]:
        u = np.zeros((4000, 2)); u[:100] = a
        for k, v in sets.items():
            A = np.clip(c + s * roll(v, y0n, u), lo, hi)
            m = A.mean(0); sd = A.std(0)
            print(f'  {name:5s} {k:12s} ' + '  '.join(f't{t}: {m[t-1, 0]:.1f}±{sd[t-1, 0]:.1f}' for t in (100, 200, 400, 800, 2000, 4000))
                  + '   depth@4000 ' + f'{m[-1, 2]:.1f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=16)
    main(p.parse_args().n)
