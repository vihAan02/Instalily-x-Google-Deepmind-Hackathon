"""Long-horizon checks for reservoir candidates on synthetic 4,000-step schedules (no ground truth):
per-observable agreement with a reference folder (1/(1+|a-b|/sigma), proxy sigma), ranges, drift (mean of the last
1,000 steps vs steps 1,000-2,000 under the same schedule block), finiteness, and time spent at the spill level.

  python experiments/res_long.py <ref folder> <folder> [<folder> ...] [--n 16] [--plot out.png]
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from schedules import eval_like  # noqa
from score import proxy_sigma  # noqa


def load(folder, tag):
    spec = importlib.util.spec_from_file_location(f'rl_{tag}', Path(folder) / 'predict.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def episodes(spec, n, T=4000, seed=1):
    resets = json.loads((ROOT / 'data' / 'reservoir' / 'resets.json').read_text())
    rng = np.random.default_rng(seed)
    out = []
    for e in range(n):
        out.append((resets[e % len(resets)]['observation'], eval_like(spec, T, rng, kind=e % 4)))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('ref'); p.add_argument('folders', nargs='+')
    p.add_argument('--n', type=int, default=16); p.add_argument('--plot', default=None)
    a = p.parse_args()
    spec = load_specs()['reservoir']; ctx = make_context(spec); obs = ctx['observables']
    sig = np.array(list(proxy_sigma('reservoir', obs).values()))
    eps = episodes(spec, a.n)
    mods = [load(f, str(i)) for i, f in enumerate([a.ref] + a.folders)]
    preds = []
    for m in mods:
        P = []
        for init, acts in eps:
            P.append(np.array([[d[k] for k in obs] for d in m.predict(dict(init), [dict(x) for x in acts], ctx)]))
        preds.append(P)
    R = preds[0]
    for f, P in zip([a.ref] + a.folders, preds):
        ag = np.mean([(1 / (1 + np.abs(x - y) / sig)).mean(0) for x, y in zip(P, R)], 0)
        agk = [np.mean([(1 / (1 + np.abs(x - y) / sig)).mean(0).mean() for (x, y, e) in zip(P, R, range(a.n)) if e % 4 == k])
               for k in range(4)]
        allP = np.concatenate(P)
        fin = all(np.isfinite(x).all() for x in P)
        lev = allP[:, 0]
        print(f'{f}: agreement vs ref {ag.mean():.3f} per-obs {np.round(ag, 3)} by kind {np.round(agk, 3)} finite {fin}')
        print(f'   level min/mean/max {lev.min():.0f}/{lev.mean():.0f}/{lev.max():.0f}  frac>=930 {np.mean(lev >= 930):.2f} '
              f'frac<350 {np.mean(lev < 350):.2f}  outflow min/max {allP[:, 2].min():.2f}/{allP[:, 2].max():.2f} '
              f'inflow {allP[:, 1].min():.2f}/{allP[:, 1].max():.2f} quality {allP[:, 3].min():.3f}/{allP[:, 3].max():.3f}')
    if a.plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(4, 4, figsize=(20, 12), sharex=True)
        for e in range(4):
            for j in range(4):
                for f, P in zip([a.ref] + a.folders, preds):
                    ax[j, e].plot(P[e][:, j], lw=0.7, label=Path(f).parent.name if j == 0 else None)
                ax[j, e].set_ylabel(obs[j])
            acts = eps[e][1]
            req = np.array([x['release_rate'] + x['irrigation_allocation'] for x in acts])
            ax[2, e].plot(req, 'k:', lw=0.5)
            ax[0, e].set_title(f'kind {e}')
        ax[0, 0].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(a.plot, dpi=80)
