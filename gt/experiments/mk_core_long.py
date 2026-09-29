"""market: long-horizon sanity of a grey-box core against v4 on the mk_bank eval-like episodes.

  python experiments/mk_core_long.py <core> <params.json> [--n 8]

Prints, per time window and per control regime, the mean price/depth/volume of the core and of v4, their
difference, and the metric agreement; plus any non-finite or out-of-range excursions.
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from judge import calibrated_sigma  # noqa
from mk_bank import episodes, preds_for  # noqa
from mk_regimes import regimes  # noqa
from xp import NP  # noqa
import fmcore  # noqa

SYS = 'market'
WIN = [(0, 200), (200, 800), (800, 2000), (2000, 4000)]


def roll(core, P, init, acts, obs, ctrl):
    y0 = np.array([float(init[k]) for k in obs])
    u = np.array([[float(a[c]) for c in ctrl] for a in acts])
    x = core.init_state(y0, P, NP)
    out = np.empty((len(u), len(obs)))
    for t in range(len(u)):
        x, y = core.step(x, u[t], P, NP)
        out[t] = [float(v) for v in y]
    return out


def main(core_name, params, n):
    spec = load_specs()[SYS]; obs = list(spec['observables']); ctrl = list(spec['bounds'])
    sig = calibrated_sigma(SYS, obs)
    core = importlib.import_module(core_name)
    P = json.loads(Path(params).read_text())
    eps = episodes(spec, n)
    V4 = preds_for('v4', ROOT / 'submission' / SYS, episodes(spec, 24), spec, obs)[:n]
    C = np.array([roll(core, P, init, acts, obs, ctrl) for init, acts in eps])
    labs = np.array([regimes(fmcore.normalize_actions(acts, ctrl, spec['bounds'])) for _, acts in eps])
    bad = (~np.isfinite(C)).sum()
    print(f'{core_name} [{Path(params).name}]  non-finite {bad}  price range {np.nanmin(C[:,:,0]):.1f}-{np.nanmax(C[:,:,0]):.1f}'
          f'  depth {np.nanmin(C[:,:,2]):.1f}-{np.nanmax(C[:,:,2]):.1f}  vol {np.nanmin(C[:,:,1]):.2f}-{np.nanmax(C[:,:,1]):.2f}')
    print('  time window: core price / v4 price / diff | agreement (price,vol,depth)')
    for a, b in WIN:
        ag = (1 / (1 + np.abs(C[:, a:b] - V4[:, a:b]) / sig)).mean(axis=(0, 1))
        print(f'   t {a:4d}-{b:4d}  {C[:,a:b,0].mean():6.1f} {V4[:,a:b,0].mean():6.1f} {C[:,a:b,0].mean()-V4[:,a:b,0].mean():+6.1f}'
              f' | {np.round(ag,3)}')
    print('  regime (share): core price / v4 price / diff | agreement mean')
    L = labs.reshape(-1); Cf = C.reshape(-1, len(obs)); Vf = V4.reshape(-1, len(obs))
    for reg in sorted(set(L)):
        m = L == reg
        if m.sum() < 50:
            continue
        ag = (1 / (1 + np.abs(Cf[m] - Vf[m]) / sig)).mean()
        print(f'   {reg:14s} {m.mean()*100:5.1f}%  {Cf[m,0].mean():6.1f} {Vf[m,0].mean():6.1f} '
              f'{Cf[m,0].mean()-Vf[m,0].mean():+6.1f} | {ag:.3f}')
    # constant-control long run
    print('  constant-control 4,000-step endpoints (price, volume, depth):')
    init = dict(eps[0][0])
    for name, a in [('zero', {'interest_rate': 0.0, 'transaction_tax': 0.0}),
                    ('pulse', {'interest_rate': 0.085, 'transaction_tax': 0.0425}),
                    ('rate', {'interest_rate': 0.085, 'transaction_tax': 0.0}),
                    ('tax', {'interest_rate': 0.0, 'transaction_tax': 0.0425})]:
        Z = roll(core, P, init, [a] * 4000, obs, ctrl)
        print(f'   {name:5s} t=800 {np.round(Z[799],2)}  t=4000 {np.round(Z[-1],2)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('core'); ap.add_argument('params'); ap.add_argument('--n', type=int, default=8)
    a = ap.parse_args()
    main(a.core, a.params, a.n)
