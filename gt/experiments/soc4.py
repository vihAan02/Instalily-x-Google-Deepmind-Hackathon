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
OBS, CTR = E.OBS, E.CTR


# Share of scored steps per control regime, measured on 40 x 4,000-step eval_like schedules (10 per kind,
# seed 11) - the distribution the public score actually averages over. Regime = which controls are above 20% of
# their bound. Our research runs are distributed very differently (zero controls 28% vs 49%, seeding alone 1.5%
# vs 8.9%, all three on 30% vs 16%), so a plain least-squares fit optimises the wrong mixture.
EVAL_MIX = {0: 0.489, 1: 0.089, 2: 0.101, 3: 0.016, 4: 0.074, 5: 0.033, 6: 0.038, 7: 0.160}
IW_CAP = 6.0


def regime(u, bounds):
    """Regime index of each step: bit 2 = bridge on, bit 1 = incentive on, bit 0 = seeding on (>20% of bound)."""
    hi = np.array([bounds[c][1] for c in CTR])
    on = (np.asarray(u) > 0.2 * hi).astype(int)
    return on[:, CTR.index('bridge_outreach')] * 4 + on[:, CTR.index('incentive')] * 2 \
        + on[:, CTR.index('seeding')]


def iw_weights(runs, bounds):
    """Importance weights p_eval(regime) / p_train(regime), capped and normalised to mean 1."""
    regs = [regime(np.array([[a[c] for c in CTR] for a in r['actions']], float), bounds) for r in runs]
    n = sum(len(x) for x in regs)
    pr = np.bincount(np.concatenate(regs), minlength=8) / n
    w = np.array([min(EVAL_MIX[k] / pr[k], IW_CAP) if pr[k] > 0 else 0.0 for k in range(8)])
    out = [w[x] for x in regs]
    m = np.concatenate(out).mean()
    return [x / m for x in out]


def weights_for(runs, late, runeq=False, ssw=None, iw=False, bounds=None):
    """Per-step weights: steps t < late get weight 0.1 (ad_auction's startup down-weighting); late=0 -> none.
    runeq: every run gets the same total weight (the LORO mean weights runs equally, the plain fit weights steps).
    ssw=(age, w): steps whose controls have been unchanged for >= age steps get weight w. The scored episodes
    hold one setting for 150-800 steps (sustained) or 20-200 (the other three kinds), so most scored steps are
    at or near an equilibrium, while our runs are mostly transient - this reweights the fit towards the levels."""
    if not late and not runeq and not ssw and not iw:
        return None
    L = np.mean([len(r['actions']) for r in runs])
    out = []
    for r in runs:
        n = len(r['actions'])
        w = np.where(np.arange(n) < late, 0.1, 1.0) * (L / n if runeq else 1.0)
        if iw:
            w = w * iw_weights(runs, bounds)[runs.index(r)]
        if ssw:
            u = np.array([[a[c] for c in sorted(r['actions'][0])] for a in r['actions']], float)
            age = np.zeros(n)
            for t in range(1, n):
                age[t] = 0.0 if np.any(u[t] != u[t - 1]) else age[t - 1] + 1
            w = w * np.where(age >= ssw[0], ssw[1], 1.0)
        out.append(w)
    return out


EQ_SPECS = [
    # (reset observation, controls, steps, tail scored, target level, weight)
    # run 004's own reset held at its own setting: adopters settle at 241.3/148.3 by t=100 and stay flat to t=200.
    # The hold runs 1,400 steps and the last 600 are scored, so the anchor pins the model's actual fixed point
    # rather than a transient: the v19c ensemble passes through 152 at t=200 and only settles at 162 by t=1000,
    # and a 400-step window let that creep survive. This is ad_auction's "nothing drifts over 4,000 steps" rule.
    ([48.57, 50.90], (9.0, 2.0, 0.3), 1400, 600, (241.4, 147.1), 1.0, ('004',)),
    # the zero-control attractor, which is where 51% of the scored steps sit (the reference recovery action is
    # all-zero and eval_like spends half its steps there): run 006 holds adopters_b at 78.43 +- 0.40 for 90 steps
    # with every control at zero, and its adopters_a decay extrapolates to 98.8 (tau 49); runs 001/002 approach
    # the same levels from below. v19c settles at 96/84 instead, i.e. b is ~6 high on half of the public episode.
    ([50.00, 38.00], (0.0, 0.0, 0.0), 2200, 800, (99.0, 78.4), 1.0, ('001', '002', '006')),
]


# Cheaper form of the same constraint: start AT the measured level and require the model to hold it. A quarter
# of the simulated steps of EQ_SPECS (which travel to the fixed point from a reset), which matters for the
# 3x-slower segmented cores. The burn-in absorbs the spurious transient from init_state's fragile-member split.
EQ_HOLD = [
    ([241.4, 147.1], (9.0, 2.0, 0.3), 700, 400, (241.4, 147.1), 1.0, ('004',)),
    ([99.0, 78.4], (0.0, 0.0, 0.0), 700, 400, (99.0, 78.4), 1.0, ('001', '002', '006')),
]


def eq_runs(w, holdout=None, hold=False):
    """Steady-state pseudo-runs (constant controls, the observed equilibrium as the target) + their weights.
    The scored episodes hold one setting for 150-800 steps, so the equilibrium map is most of the public score,
    while our research runs are mostly transient; these residuals pin it without touching the transients.
    A spec read off a run that is currently held out is dropped, so LORO stays honest."""
    runs, wts = [], []
    for y0, u, T, tail, tgt, rw, src in (EQ_HOLD if hold else EQ_SPECS):
        if holdout and holdout[:3] in src:
            continue
        obs = dict(zip(OBS, tgt))
        runs.append({'file': f'eq_{u[0]:g}_{u[1]:g}_{u[2]:g}.json', 'initial': dict(zip(OBS, y0)),
                     'actions': [dict(zip(CTR, u))] * T, 'observations': [obs] * T})
        # each pseudo-run carries the weight of one average-length research run (300 steps) times w,
        # so `--eq w` means the same thing whatever tail length a spec uses
        wts.append(np.where(np.arange(T) >= T - tail, w * rw * 300.0 / tail, 0.0))
    return runs, wts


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
    wts = weights_for(train, kw.get('late', 0), kw.get('runeq', False), kw.get('ssw'),
                      kw.get('iw', False), E.SPEC['bounds'])
    if kw.get('eq'):
        er, ew = eq_runs(kw['eq'], key if kind == 'loro' else None, kw.get('eq_hold', False))
        if er:
            wts = (wts if wts is not None else [np.ones(len(r['actions'])) for r in train]) + ew
            train = train + er
    P = E.fit(core, train, starts=1, max_nfev=kw['nfev'], seed=start, prior_w=kw['prior_w'], z0=z0,
              weights=wts)
    P = {**P, **(kw.get('fixed') or {})}
    # objective value on the real training runs (metric, not loss; pseudo-runs excluded)
    real = [r for r in train if not r['file'].startswith('eq_')]
    tr = [np.mean(E.sc(E.predict(core, P, r), E.arr(r)[2])) for r in real]
    steps = [len(r['actions']) for r in real]
    return kind, key, start, P, float(np.average(tr, weights=steps)), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('--core', required=True)
    ap.add_argument('--starts', type=int, default=4); ap.add_argument('--nfev', type=int, default=300)
    ap.add_argument('--jobs', type=int, default=11); ap.add_argument('--prior_w', type=float, default=1.0)
    ap.add_argument('--fix', default=''); ap.add_argument('--warm', default=None)
    ap.add_argument('--jitter', type=float, default=0.15); ap.add_argument('--late', type=int, default=0)
    ap.add_argument('--runeq', action='store_true')
    ap.add_argument('--eq_hold', action='store_true', help='cheaper anchor: start at the measured level and hold it')
    ap.add_argument('--iw', action='store_true', help='importance-weight steps to the scored episodes\' regime mixture')
    ap.add_argument('--eq', type=float, default=0.0, help='weight of the steady-state pseudo-runs (0 = off)')
    ap.add_argument('--ssw', default='', help='age,weight: up-weight steps that are >= age steps after the last control change')
    ap.add_argument('--save', default=None); ap.add_argument('--tag', default=None)
    ap.add_argument('--folds', default='', help='comma list of run prefixes to hold out (default: all)')
    ap.add_argument('--warm_dir', default=None, help='experiments/preds/soc4/<tag> of an earlier run: warm-start each fold')
    ap.add_argument('--warm_extra', default='', help='name=value,... added to warm params (new params of a bigger core)')
    a = ap.parse_args()
    fixed = {k: float(v) for k, v in (x.split('=') for x in a.fix.split(',') if x)}
    runs = load_runs(E.SYS)
    files = [r['file'] for r in runs]
    ssw = tuple(float(x) for x in a.ssw.split(',')) if a.ssw else None
    kw = dict(nfev=a.nfev, prior_w=a.prior_w, fixed=fixed, warm=a.warm, jitter=a.jitter, late=a.late, runeq=a.runeq, ssw=ssw, eq=a.eq, iw=a.iw, eq_hold=a.eq_hold,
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
    print(f'{tag}: {len(jobs)} fits in {time.time() - t0:.0f}s (starts {a.starts}, nfev {a.nfev}, fixed {fixed}, late {a.late}, ssw {ssw}, eq {a.eq}, iw {a.iw})')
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
