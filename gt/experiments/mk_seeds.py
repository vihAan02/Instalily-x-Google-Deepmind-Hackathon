"""Market: v4-recipe GRU seeds (runs 001-004) scored on the unseen runs 005/006, alone and as ensembles
(mean vs per-step median, subsets). Calibrated sigma. Seeds 0-4 = the v4 bundle, 5.. = modeling/gru_models/extra.

  python experiments/mk_seeds.py
"""
import sys
from pathlib import Path
import numpy as np
import joblib
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments', 'modeling'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
import fmcore  # noqa
import grucore  # noqa

SYS = 'market'
EX = ROOT / 'modeling' / 'gru_models' / 'extra'


def v4_seeds():
    v4 = joblib.load(ROOT / 'submission' / SYS / 'model.joblib')
    sds = {i: sd for i, sd in enumerate(v4['members'][0]['sds'])}
    for f in EX.glob(f'{SYS}_v4_s*.joblib'):
        s = int(f.stem.rsplit('_s', 1)[1])
        if s >= 5:
            sds[s] = joblib.load(f)['sd']
    return v4, dict(sorted(sds.items()))


def seed_preds(v4, sds, runs, spec):
    obs, ctrls = list(spec['observables']), list(spec['bounds'])
    c, s = np.asarray(v4['center']), np.asarray(v4['scale'])
    out = {}
    for r in runs:
        u = fmcore.normalize_actions(r['actions'], ctrls, spec['bounds'])
        y0n = (np.array([r['initial'][k] for k in obs]) - c) / s
        out[r['file']] = {i: c + s * grucore.run(sd, y0n, u) for i, sd in sds.items()}
    return out


def sc(P, Y, sig, lo, hi):
    P = np.clip(P, lo, hi)
    a = 1 / (1 + np.abs(P - Y) / sig)
    return a.mean(), a.mean(0)


if __name__ == '__main__':
    spec = load_specs()[SYS]; obs = list(spec['observables'])
    sig = calibrated_sigma(SYS, obs)
    v4, sds = v4_seeds()
    lo, hi = np.asarray(v4['lo']), np.asarray(v4['hi'])
    runs = [r for r in load_runs(SYS) if r['file'][:3] in ('005', '006')]
    preds = seed_preds(v4, sds, runs, spec)
    Ys = {r['file']: np.array([[o[k] for k in obs] for o in r['observations']]) for r in runs}
    print('seeds:', list(sds))
    print('per-seed (005 | 006):')
    for i in sds:
        a = [sc(preds[f][i], Ys[f], sig, lo, hi) for f in Ys]
        print(f'  s{i:<3d} ' + ' | '.join(f'{m:.3f} ({"/".join(f"{x:.2f}" for x in po)})' for m, po in a))
    ids = list(sds)
    sets = {'GRU2 (v3)': [0, 1], 'GRU5 (v4)': [0, 1, 2, 3, 4], 'GRU5b 5-9': [i for i in ids if 5 <= i < 10],
            'GRU10': [i for i in ids if i < 10], f'GRU{len(ids)} all': ids}
    print('ensembles (005 | 006):')
    for name, S in sets.items():
        if not S:
            continue
        for agg in ('mean', 'median'):
            f_ = np.mean if agg == 'mean' else np.median
            a = [sc(f_([preds[f][i] for i in S], 0), Ys[f], sig, lo, hi) for f in Ys]
            print(f'  {name:12s} {agg:6s} ' + ' | '.join(f'{m:.3f} ({"/".join(f"{x:.2f}" for x in po)})' for m, po in a)
                  + f'   avg {np.mean([m for m, _ in a]):.3f}')
    # bootstrap: expected score of random k-seed subsets (mean aggregation)
    rng = np.random.default_rng(0)
    print('random k-seed subsets (mean agg), avg over 005/006: mean +- sd over 200 draws')
    for k in (1, 2, 5, 10, 15, 20, 30):
        if k > len(ids):
            break
        v = []
        for _ in range(200):
            S = rng.choice(ids, k, replace=False)
            v.append(np.mean([sc(np.mean([preds[f][i] for i in S], 0), Ys[f], sig, lo, hi)[0] for f in Ys]))
        print(f'  k={k:2d}: {np.mean(v):.3f} +- {np.std(v):.3f}')
