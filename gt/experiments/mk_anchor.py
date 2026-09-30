"""Anchor data for market fits: v4's own forecasts on synthetic schedules, used as soft pseudo-observations so a
grey-box keeps v4's long-run levels (the only publicly validated information we have beyond t=800) while the real
runs pin the transient. Same idea as modeling/gru_ft.py's anchored fine-tune, applied to a grey-box core.

  python experiments/mk_anchor.py            # build/refresh the cache and print the anchor levels
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments', 'modeling'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from mk_episodes import episodes as disclosed_episodes  # noqa

SYS = 'market'
CACHE = ROOT / 'experiments' / 'preds' / 'mk_anchor'
T = 800


def schedules(spec, seed=11):
    """4 constant-control holds (zero / rate / tax / both) + 4 eval-like schedules, each T steps."""
    rec, pul = spec['recovery'], spec['pulse']
    hold = []
    for name, (fr, ft) in [('zero', (0.0, 0.0)), ('rate', (0.85, 0.0)), ('tax', (0.0, 0.85)), ('both', (0.85, 0.85))]:
        a = {k: rec[k] + f * (pul[k] - rec[k]) for k, f in zip(list(spec['bounds']), (fr, ft))}
        hold.append((name, [a] * T))
    # one episode of each disclosed scored category, truncated to T, with the disclosed reset box and noisy initial
    eps = disclosed_episodes(n_per_kind=1, T=T, seed=seed)
    ev = [(f'ev{k}', acts) for k, (_, acts) in enumerate(eps)]
    return hold + ev


def build(force=False):
    spec = load_specs()[SYS]; obs = list(spec['observables'])
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f'v4_T{T}.npz'
    scheds = schedules(spec)
    eps = disclosed_episodes(n_per_kind=1, T=T, seed=11)
    inits = [dict(eps[i % len(eps)][0]) for i in range(len(scheds))]
    if f.exists() and not force:
        d = np.load(f, allow_pickle=True)
        return list(d['names']), inits, [s for _, s in scheds], d['Y']
    s = importlib.util.spec_from_file_location('mk_v4', ROOT / 'submission' / SYS / 'predict.py')
    mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod)
    ctx = make_context(spec)
    Y = np.array([[[d[k] for k in obs] for d in mod.predict(init, acts, ctx)]
                  for init, (_, acts) in zip(inits, scheds)])
    np.savez(f, names=np.array([n for n, _ in scheds]), Y=Y)
    return [n for n, _ in scheds], inits, [a for _, a in scheds], Y


def pseudo_runs():
    """Anchor episodes in the same shape as a real run dict."""
    spec = load_specs()[SYS]; obs = list(spec['observables'])
    names, inits, scheds, Y = build()
    out = []
    for nm, init, acts, y in zip(names, inits, scheds, Y):
        out.append({'file': f'anc_{nm}.json', 'initial': init, 'actions': [dict(a) for a in acts],
                    'observations': [dict(zip(obs, row)) for row in y.tolist()]})
    return out


if __name__ == '__main__':
    names, inits, scheds, Y = build(force='--force' in sys.argv)
    print('anchor episodes (v4 forecasts):')
    for n, y in zip(names, Y):
        print(f'  {n:5s} t=100 {np.round(y[99],2)}  t=400 {np.round(y[399],2)}  t={T} {np.round(y[-1],2)}')
