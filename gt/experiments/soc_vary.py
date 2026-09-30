"""Which single parameter, if it were allowed to differ per run, would reconcile the runs?

Takes a joint fit, then for every parameter k re-optimises ONLY k on each run separately (all other
parameters frozen at the joint values) and reports the mean per-run score. The parameters that buy the
most are the ones whose true value is not constant - i.e. they stand for a mechanism the core is missing.

  python experiments/soc_vary.py --core social_contagion_core_v8 --params fit_params.json [--pairs k1,k2]
"""
import argparse, importlib, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
import soc_gb_eval as E  # noqa
from score import load_runs  # noqa

def job(a):
    k, fi, CORE, PJ = a
    core = importlib.import_module(CORE)
    runs = load_runs(E.SYS)
    lo, hi, _ = core.PARAMS[k]
    r = runs[fi]
    Y = E.arr(r)[2]
    best = (-1, PJ[k])
    grid = np.exp(np.linspace(np.log(max(lo, 1e-6)), np.log(hi), 25)) if lo >= 0 and hi / max(lo, 1e-6) > 50 \
        else np.linspace(lo, hi, 25)
    for v in grid:
        s = E.sc(E.predict(core, {**PJ, k: float(v)}, r), Y).mean()
        if s > best[0]:
            best = (s, float(v))
    # refine around the winner
    lo2, hi2 = best[1] * 0.6, best[1] * 1.6
    for v in np.linspace(max(lo, lo2), min(hi, hi2), 15):
        s = E.sc(E.predict(core, {**PJ, k: float(v)}, r), Y).mean()
        if s > best[0]:
            best = (s, float(v))
    return k, fi, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--core', required=True); ap.add_argument('--params', required=True)
    ap.add_argument('--jobs', type=int, default=11)
    a = ap.parse_args()
    CORE = a.core
    PJ = json.loads(Path(a.params).read_text())
    core = importlib.import_module(a.core)
    runs = load_runs(E.SYS)
    base = np.array([E.sc(E.predict(core, PJ, r), E.arr(r)[2]).mean() for r in runs])
    print(f'joint fit: mean {base.mean():.3f}  [' + ' '.join(f'{r["file"][:3]} {s:.3f}' for r, s in zip(runs, base)) + ']')
    keys = [k for k in core.PARAMS if k in PJ]
    with Pool(a.jobs) as pool:
        res = pool.map(job, [(k, i, CORE, PJ) for k in keys for i in range(len(runs))], chunksize=1)
    out = {}
    for k, fi, (s, v) in res:
        out.setdefault(k, {})[fi] = (s, v)
    rows = []
    for k, d in out.items():
        sc = np.array([d[i][0] for i in range(len(runs))])
        rows.append((sc.mean() - base.mean(), k, sc, [d[i][1] for i in range(len(runs))]))
    rows.sort(reverse=True)
    print(f'{"param":10s} {"gain":>6s} {"mean":>6s} | per-run best value')
    for g, k, sc, vs in rows[:20]:
        print(f'{k:10s} {g:+6.3f} {sc.mean():6.3f} | ' + ' '.join(f'{v:8.3g}' for v in vs)
              + '   scores ' + ' '.join(f'{s:.2f}' for s in sc))


if __name__ == '__main__':
    main()
