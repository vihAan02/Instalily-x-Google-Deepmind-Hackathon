"""Market: the bank of publicly scored uploads (market/ folders extracted from uploads/*.zip) rolled over the same
synthetic eval-like 4,000-step episodes; per-regime price/depth/volume differences vs v4, next to the public score.
Predictions are cached in experiments/preds/mk_bank/<version>.npy.

  python experiments/mk_bank.py --bank <dir with <version>/market/> [--n 24] [--extra name=path ...]
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments', 'modeling'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from schedules import eval_like  # noqa
from judge import calibrated_sigma  # noqa
import fmcore  # noqa
from mk_regimes import regimes  # noqa

SYS = 'market'
PUBLIC = {'v1': 0.5641, 'v2': 0.6144, 'v3': 0.6101, 'v4': 0.6457, 'v5': 0.6149, 'v9': 0.5987, 'v12': 0.6128,
          'v13b': 0.5982, 'v15': 0.6364, 'v18c': 0.6116}
CACHE = ROOT / 'experiments' / 'preds' / 'mk_bank'


def episodes(spec, n):
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    rng = np.random.default_rng(7)
    eps = []
    for e in range(n):
        acts = eval_like(spec, 4000, rng, kind=e % 4)
        init = dict(resets[e % len(resets)]['observation'])
        eps.append((init, acts))
    return eps


def load_predict(folder, tag):
    spec = importlib.util.spec_from_file_location(f'bank_{tag}', Path(folder) / 'predict.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def preds_for(name, folder, eps, spec, obs):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f'{name}_n{len(eps)}.npy'
    if f.exists():
        return np.load(f)
    mod = load_predict(folder, name); ctx = make_context(spec)
    t0 = time.time()
    P = np.array([[[d[k] for k in obs] for d in mod.predict(init, acts, ctx)] for init, acts in eps])
    np.save(f, P)
    print(f'  {name}: {time.time() - t0:.0f}s', flush=True)
    return P


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--bank', required=True); ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--extra', nargs='*', default=[])
    a = ap.parse_args()
    spec = load_specs()[SYS]; obs = list(spec['observables']); ctrls = list(spec['bounds'])
    sig = calibrated_sigma(SYS, obs)
    eps = episodes(spec, a.n)
    labs = [regimes(fmcore.normalize_actions(acts, ctrls, spec['bounds'])) for _, acts in eps]
    models = {v: Path(a.bank) / v / 'market' for v in PUBLIC}
    for x in a.extra:
        k, v = x.split('=', 1); models[k] = Path(v)
    P = {k: preds_for(k, f, eps, spec, obs) for k, f in models.items()}
    base = P['v4']
    L = np.concatenate(labs)
    R = sorted(set(L))
    kinds = np.concatenate([[e % 4] * 4000 for e in range(len(eps))])
    print(f'\nagreement with v4 (price) per regime; public score; share of steps: '
          + ' '.join(f'{r}={np.mean(L == r):.0%}' for r in R))
    print(f'  {"model":8s} {"public":>6s}  {"all p/v/d":>14s}  ' + '  '.join(f'{r[:11]:>11s}' for r in R))
    for k, X in P.items():
        ag = 1 / (1 + np.abs(X - base) / sig)
        agf = ag.reshape(-1, 3)
        dp = (X - base)[..., 0].reshape(-1)
        cells = '  '.join(f'{agf[L == r, 0].mean():.2f}{dp[L == r].mean():+5.1f}' for r in R)
        pub = PUBLIC.get(k)
        print(f'  {k:8s} {pub if pub else float("nan"):6.4f}  {agf[:, 0].mean():.2f}/{agf[:, 1].mean():.2f}/{agf[:, 2].mean():.2f}  {cells}')
    print('\nper-kind agreement with v4 (p/v/d):')
    for k, X in P.items():
        ag = (1 / (1 + np.abs(X - base) / sig)).reshape(-1, 3)
        print(f'  {k:8s} ' + '  '.join(f'k{q}: ' + '/'.join(f'{x:.2f}' for x in ag[kinds == q].mean(0)) for q in range(4)))
