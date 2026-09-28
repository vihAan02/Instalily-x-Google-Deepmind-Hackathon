"""Parallel multi-start evaluation of social_contagion grey-box cores (local only, no simulator calls).

  python experiments/soc4.py fit   --core social_contagion_core_v4 [--starts 8] [--nfev 400] [--save p.json]
  python experiments/soc4.py loro  --core social_contagion_core_v4 [--starts 4]
  python experiments/soc4.py both  --core ...          (fit + loro in one pool)
  python experiments/soc4.py perrun --core ...         (fit each run alone: can the structure reproduce its shape?)

Every (fold, start) pair is its own process, so 6 folds x 4 starts use 11 CPUs at once. Scores use the
calibrated sigma (same metric as soc_gb_eval.py / judge.py). Fitting reuses soc_gb_eval.fit (batched
numpy simulation + least_squares, Cauchy loss). Results go to experiments/preds/soc4/<tag>/.
"""
import argparse, importlib, json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
np.seterr(all='ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
import soc_gb_eval as E  # noqa
from score import load_runs  # noqa


def weights_for(runs, late, runeq=False):
    """Per-step weights: steps t < late get weight 0.1 (ad_auction's startup down-weighting); late=0 -> none.
    runeq: every run gets the same total weight (the LORO mean weights runs equally, the plain fit weights steps)."""
    if not late and not runeq:
        return None
    L = np.mean([len(r['actions']) for r in runs])
    return [np.where(np.arange(len(r['actions'])) < late, 0.1, 1.0) * (L / len(r['actions']) if runeq else 1.0)
            for r in runs]


def job(args):
    core_name, kind, key, train_files, start, kw = args
    core = E.fixed_core(importlib.import_module(core_name), kw.get('fixed'))
    runs = load_runs(E.SYS)
    train = [r for r in runs if r['file'] in train_files]
    warm = json.loads(Path(kw['warm']).read_text()) if kw.get('warm') else None
    if kw.get('warm_dir'):   # per-fold warm start from an earlier run's params for the SAME fold (no leakage)
        wd = Path(kw['warm_dir'])
        f = wd / ('fit_params.json' if kind == 'fit' else f'{kind}_params_{key[:3]}.json')
        warm = {**json.loads(f.read_text()), **(kw.get('warm_extra') or {})}
    z0 = E.z_init(core, warm)
    if start > 0:   # start 0 = defaults (or warm start); others jitter around it in the unit box
        z0 = np.clip(z0 + np.random.default_rng(start).normal(0, kw['jitter'], len(z0)), 1e-3, 1 - 1e-3)
    t0 = time.time()
    P = E.fit(core, train, starts=1, max_nfev=kw['nfev'], seed=start, prior_w=kw['prior_w'], z0=z0,
              weights=weights_for(train, kw.get('late', 0), kw.get('runeq', False)))
    P = {**P, **(kw.get('fixed') or {})}
    # objective value on the training runs (metric, not loss)
    tr = [np.mean(E.sc(E.predict(core, P, r), E.arr(r)[2])) for r in train]
    steps = [len(r['actions']) for r in train]
    return kind, key, start, P, float(np.average(tr, weights=steps)), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('--core', required=True)
    ap.add_argument('--starts', type=int, default=4); ap.add_argument('--nfev', type=int, default=300)
    ap.add_argument('--jobs', type=int, default=11); ap.add_argument('--prior_w', type=float, default=1.0)
    ap.add_argument('--fix', default=''); ap.add_argument('--warm', default=None)
    ap.add_argument('--jitter', type=float, default=0.15); ap.add_argument('--late', type=int, default=0)
    ap.add_argument('--runeq', action='store_true')
    ap.add_argument('--save', default=None); ap.add_argument('--tag', default=None)
    ap.add_argument('--folds', default='', help='comma list of run prefixes to hold out (default: all)')
    ap.add_argument('--warm_dir', default=None, help='experiments/preds/soc4/<tag> of an earlier run: warm-start each fold')
    ap.add_argument('--warm_extra', default='', help='name=value,... added to warm params (new params of a bigger core)')
    a = ap.parse_args()
    fixed = {k: float(v) for k, v in (x.split('=') for x in a.fix.split(',') if x)}
    runs = load_runs(E.SYS)
    files = [r['file'] for r in runs]
    kw = dict(nfev=a.nfev, prior_w=a.prior_w, fixed=fixed, warm=a.warm, jitter=a.jitter, late=a.late, runeq=a.runeq,
              warm_dir=a.warm_dir, warm_extra={k: float(v) for k, v in (x.split('=') for x in a.warm_extra.split(',') if x)})
    jobs = []
    if a.mode in ('fit', 'both'):
        jobs += [(a.core, 'fit', 'all', files, s, kw) for s in range(a.starts)]
    if a.mode in ('loro', 'both'):
        folds = [f for f in files if not a.folds or f[:3] in a.folds.split(',')]
        jobs += [(a.core, 'loro', f, [g for g in files if g != f], s, kw) for f in folds for s in range(a.starts)]
    if a.mode == 'perrun':
        jobs += [(a.core, 'perrun', f, [f], s, kw) for f in files for s in range(a.starts)]
    out = ROOT / 'experiments' / 'preds' / 'soc4' / (a.tag or a.core); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(min(a.jobs, len(jobs))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    best = {}
    for kind, key, s, P, obj, dt in res:
        k = (kind, key)
        if k not in best or obj > best[k][1]:
            best[k] = (P, obj, s)
    core = E.fixed_core(importlib.import_module(a.core), fixed)
    # every start's params + training objective (start ensembles are scored offline by soc_blend_loro.py --starts)
    allp = {}
    for kind, key, s, P, obj, dt in res:
        allp.setdefault(f'{kind}:{key[:3]}', []).append({'start': s, 'obj': obj, 'P': P})
    (out / 'all_starts.json').write_text(json.dumps(allp))
    tag = a.tag or a.core
    print(f'{tag}: {len(jobs)} fits in {time.time() - t0:.0f}s (starts {a.starts}, nfev {a.nfev}, fixed {fixed}, late {a.late})')
    summary = {}
    if ('fit', 'all') in best:
        P, obj, s = best[('fit', 'all')]
        tot = []
        line = []
        for r in runs:
            F = E.predict(core, P, r); sc = E.sc(F, E.arr(r)[2])
            np.save(out / f'fit__{r["file"][:-5]}.npy', F)
            tot.append((sc.mean(), len(sc)))
            line.append(f'{r["file"][:3]} {sc.mean():.3f}')
        objs = sorted([o for kd, k, _, _, o, _ in res if kd == 'fit'], reverse=True)
        print(f'  IN-SAMPLE mean {np.mean([x[0] for x in tot]):.3f} [{", ".join(line)}]  starts obj {np.round(objs, 3)}')
        (out / 'fit_params.json').write_text(json.dumps(P, indent=1))
        summary['insample'] = float(np.mean([x[0] for x in tot]))
        if a.save:
            Path(a.save).write_text(json.dumps(P, indent=1) + '\n'); print('  wrote', a.save)
    lor = [(k[1], v) for k, v in best.items() if k[0] == 'loro']
    if lor:
        vals = []
        line = []
        for f, (P, obj, s) in sorted(lor):
            r = next(x for x in runs if x['file'] == f)
            F = E.predict(core, P, r); sc = E.sc(F, E.arr(r)[2])
            np.save(out / f'loro__{f[:-5]}.npy', F)
            (out / f'loro_params_{f[:3]}.json').write_text(json.dumps(P, indent=1))
            vals.append((sc.mean(), sc.mean(0)))
            line.append(f'{f[:3]} {sc.mean():.3f}')
        print(f'  LORO mean {np.mean([v[0] for v in vals]):.3f} [{", ".join(line)}]  per-obs {np.round(np.mean([v[1] for v in vals], 0), 3)}')
        summary['loro'] = float(np.mean([v[0] for v in vals]))
        summary['loro_folds'] = {f[:3]: float(v[0]) for (f, _), v in zip(sorted(lor), vals)}
    pr = [(k[1], v) for k, v in best.items() if k[0] == 'perrun']
    if pr:
        vals = []
        for f, (P, obj, s) in sorted(pr):
            vals.append(obj); print(f'  per-run {f[:3]}: {obj:.3f}')
            (out / f'perrun_params_{f[:3]}.json').write_text(json.dumps(P, indent=1))
        print(f'  PER-RUN mean {np.mean(vals):.3f}')
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
