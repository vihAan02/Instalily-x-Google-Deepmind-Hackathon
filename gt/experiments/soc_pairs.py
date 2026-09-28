"""Pairwise compatibility of the social runs under one core: fit every pair of runs jointly (least squares,
several starts) and print the joint in-sample score next to the per-run scores. A pair that fits much worse
jointly than each run alone points at a mechanism the core gets wrong in one of the two regimes.

  python experiments/soc_pairs.py --core social_contagion_core_v5 [--fix ...] [--starts 3]
"""
import argparse, importlib, itertools, sys, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
warnings.filterwarnings('ignore'); np.seterr(all='ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
import soc_gb_eval as E  # noqa
from score import load_runs  # noqa
from fitnp import z_init  # noqa


def job(a):
    core_name, fixed, subset, s, nfev = a
    core = E.fixed_core(importlib.import_module(core_name), fixed)
    runs = load_runs(E.SYS); tr = [r for r in runs if r['file'][:3] in subset]
    z0 = z_init(core)
    if s:
        z0 = np.clip(z0 + np.random.default_rng(s).normal(0, .25, len(z0)), 1e-3, 1 - 1e-3)
    P = E.fit(core, tr, starts=1, max_nfev=nfev, z0=z0)
    return subset, [float(E.sc(E.predict(core, P, r), E.arr(r)[2]).mean()) for r in runs]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--core', required=True); ap.add_argument('--fix', default='')
    ap.add_argument('--starts', type=int, default=3); ap.add_argument('--nfev', type=int, default=300)
    a = ap.parse_args()
    fixed = {k: float(v) for k, v in (x.split('=') for x in a.fix.split(',') if x)}
    names = [r['file'][:3] for r in load_runs(E.SYS)]
    subsets = [(n,) for n in names] + list(itertools.combinations(names, 2))
    jobs = [(a.core, fixed, sub, s, a.nfev) for sub in subsets for s in range(a.starts)]
    with Pool(11) as p:
        res = p.map(job, jobs, chunksize=1)
    best = {}
    for sub, sc in res:
        tr = np.mean([sc[names.index(n)] for n in sub])
        if sub not in best or tr > best[sub][0]:
            best[sub] = (tr, sc)
    single = {n: best[(n,)][0] for n in names}
    print('single-run fits: ' + '  '.join(f'{n} {v:.3f}' for n, v in single.items()))
    print('pair joint fit (per-run score in the pair; loss vs single fits):')
    M = np.full((6, 6), np.nan)
    for sub in subsets[6:]:
        i, j = names.index(sub[0]), names.index(sub[1])
        sc = best[sub][1]
        M[i, j] = sc[i] - single[sub[0]]; M[j, i] = sc[j] - single[sub[1]]
        print(f'  {sub[0]}+{sub[1]}: joint {best[sub][0]:.3f}  ({sub[0]} {sc[i]:.3f} [{sc[i]-single[sub[0]]:+.3f}], '
              f'{sub[1]} {sc[j]:.3f} [{sc[j]-single[sub[1]]:+.3f}])')
    print('loss matrix (row run scored, col partner):')
    print('      ' + '   '.join(names))
    for i, n in enumerate(names):
        print(n, '  '.join('  -   ' if np.isnan(v) else f'{v:+.3f}' for v in M[i]))
