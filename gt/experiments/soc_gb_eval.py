"""Local evaluation of social_contagion grey-box cores (no simulator calls).

  python experiments/soc_gb_eval.py fit    --core social_contagion_core_v2 [--save params.json]
  python experiments/soc_gb_eval.py loro   --core social_contagion_core_v2 [--jobs 3]
  python experiments/soc_gb_eval.py h200   --core social_contagion_core_v2
  python experiments/soc_gb_eval.py spread --core social_contagion_core_v2 [--jobs 3]
  python experiments/soc_gb_eval.py all    --core ...        (h200 + loro + spread, one pool)

Scores use the calibrated sigma (proxy std x modeling/sigma_scale.json), same metric as judge.py / fitnp --calsig.
loro  : leave-one-run-out on full runs; per fold + mean, per observable.
h200  : fit on the first 200 steps of every run, forecast every run from reset, score t >= 200 (runs longer than 200).
spread: fit on several run subsets, forecast 8 synthetic 4,000-step eval-like schedules (experiments/schedules.py)
        and report how much the forecasts disagree (mean pairwise agreement 1/(1+|d|/sigma), and the spread of the
        long-run level) - identifiability of the long horizon; higher agreement = better identified.
Optional core attributes: PRIORS = {name: (centre, width, 'log'|'lin')} adds soft penalty residuals (weight --prior_w).
Predictions/params go to experiments/preds/soc_gb/<core>/.
"""
import argparse, importlib, itertools, json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

warnings.filterwarnings('ignore')
np.seterr(all='ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
from fitnp import simulate, unpack, z_init  # noqa

SYS = 'social_contagion'
SPEC = load_specs()[SYS]
OBS = list(SPEC['observables'])
CTR = list(SPEC['bounds'])
SIG = calibrated_sigma(SYS, OBS)
SUBSETS = ['123', '1234', '12345', '1235', '345', '2345', '1245']


def arr(r):
    y0 = np.array([r['initial'][k] for k in OBS], float)
    u = np.array([[a[c] for c in CTR] for a in r['actions']], float)
    Y = np.array([[o[k] for k in OBS] for o in r['observations']], float)
    return y0, u, Y


def trunc(r, n):
    return {**r, 'actions': r['actions'][:n], 'observations': r['observations'][:n]}


def simulate_batch(core, P, y0s, us):
    """All runs at once: params (K,) are tiled over R runs (runs padded with zero actions to the longest).
    Returns a list of T_r x O x K arrays (same numbers as fitnp.simulate run by run)."""
    from xp import NP
    R, K = len(y0s), np.shape(P[next(iter(P))])[0]
    T = max(len(u) for u in us)
    U = np.zeros((T, len(CTR), R))
    for i, u in enumerate(us):
        U[:len(u), :, i] = u
    Pb = {k: np.tile(np.broadcast_to(v, (K,)), R) for k, v in P.items()}
    y0 = np.repeat(np.array(y0s).T, K, axis=1)            # O x (R*K)
    Ub = np.repeat(U, K, axis=2)                           # T x C x (R*K)
    x = core.init_state(y0, Pb, NP)
    out = np.empty((T, len(OBS), R * K))
    for t in range(T):
        x, y = core.step(x, Ub[t], Pb, NP)
        for j in range(len(y)):
            out[t, j] = y[j]
    out = out.reshape(T, len(OBS), R, K)
    return [out[:len(u), :, i, :] for i, u in enumerate(us)]


def fit(core, train, starts=4, max_nfev=200, seed=0, prior_w=1.0, z0=None, weights=None, log=None):
    data = []
    for i, r in enumerate(train):
        y0, u, Y = arr(r)
        w = np.ones(len(u)) if weights is None else weights[i]
        data.append((y0, u, Y, np.sqrt(w)))
    names = list(core.PARAMS)
    n, h = len(names), 1e-4
    pri = getattr(core, 'PRIORS', {})
    pidx = [(names.index(k), c, w, kind) for k, (c, w, kind) in pri.items() if k in names]
    y0s, us = [d[0] for d in data], [d[1] for d in data]

    def resid(Z):
        P = unpack(Z, core)
        out = []
        preds = simulate_batch(core, P, y0s, us)
        for (y0, u, Y, sw), pred in zip(data, preds):
            out.append(((pred - Y[:, :, None]) / SIG[None, :, None] * sw[:, None, None]).reshape(-1, Z.shape[1]))
        for i, c, w, kind in pidx:
            v = P[names[i]]
            d = (np.log(np.maximum(v, 1e-12)) - np.log(c)) / w if kind == 'log' else (v - c) / w
            out.append(prior_w * np.atleast_2d(d))
        R = np.vstack(out)
        return np.where(np.isfinite(R), R, 1e3)

    fun = lambda z: resid(z[:, None])[:, 0]  # noqa: E731

    def jac(z):
        Z = np.repeat(z[:, None], n + 1, axis=1)
        st = np.where(z + h <= 1.0, h, -h)
        Z[np.arange(n), np.arange(n)] += st
        R = resid(Z)
        return (R[:, :n] - R[:, n:n + 1]) / st[None, :]

    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for s in range(starts):
        if s == 0:
            z = z_init(core) if z0 is None else z0
        else:
            base = z_init(core) if (z0 is None or s % 2 == 1) else z0
            z = np.clip(base + rng.normal(0, 0.2, n), 1e-3, 1 - 1e-3)
        t0 = time.time()
        sol = least_squares(fun, z, jac=jac, bounds=(0.0, 1.0), loss='cauchy', max_nfev=max_nfev, x_scale='jac')
        m = -float(np.mean(1 / (1 + np.abs(fun(sol.x)))))
        if log:
            log(f'   start {s}: in-sample {-m:.4f} ({time.time() - t0:.0f}s, nfev {sol.nfev})')
        if m < best[0]:
            best = (m, sol.x)
    return {k: float(v) for k, v in unpack(best[1], core).items()}


def predict(core, P, r):
    y0, u, _ = arr(r)
    return simulate(core, P, y0, u)


def sc(F, Y):
    return 1 / (1 + np.abs(F - Y) / SIG)


def fixed_core(core, fixed):
    """Wrap a core so the parameters in `fixed` are constants (not fitted)."""
    if not fixed:
        return core
    import types
    m = types.ModuleType(core.__name__ + '_fixed')
    m.PARAMS = {k: v for k, v in core.PARAMS.items() if k not in fixed}
    m.PRIORS = {k: v for k, v in getattr(core, 'PRIORS', {}).items() if k not in fixed}
    m.init_state = lambda y0, P, xp: core.init_state(y0, {**P, **fixed}, xp)
    m.step = lambda x, u, P, xp: core.step(x, u, {**P, **fixed}, xp)
    return m


def job(args):
    core_name, kind, key, train_files, H, kw = args
    core = fixed_core(importlib.import_module(core_name), kw.get('fixed'))
    runs = load_runs(SYS)
    train = [r for r in runs if r['file'] in train_files]
    if H:
        train = [trunc(r, H) for r in train]
    t0 = time.time()
    z0 = None
    if kw.get('warm'):
        z0 = z_init(core, json.loads(Path(kw['warm']).read_text()))
    P = fit(core, train, starts=kw['starts'], max_nfev=kw['nfev'], seed=kw['seed'], prior_w=kw['prior_w'], z0=z0)
    return kind, key, {**P, **(kw.get('fixed') or {})}, time.time() - t0


def eval_schedules(n=8, T=4000, seed=123):
    from schedules import eval_like
    rng = np.random.default_rng(seed)
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    out = []
    for i in range(n):
        y0 = np.array([resets[(3 * i) % len(resets)]['observation'][k] for k in OBS], float)
        acts = eval_like(SPEC, T, rng, kind=i % 4)
        out.append((y0, np.array([[a[c] for c in CTR] for a in acts], float)))
    return out


def spread_report(core, fits, tag=''):
    """fits: {subset: P}. Mean pairwise agreement over 8 eval-like 4,000-step schedules."""
    sch = eval_schedules()
    F = {k: [simulate(core, P, y0, u) for y0, u in sch] for k, P in fits.items()}
    keys = list(F)
    agr, agr_late = [], []
    for a, b in itertools.combinations(keys, 2):
        s = [sc(x, y) for x, y in zip(F[a], F[b])]
        agr.append(np.mean([v.mean() for v in s]))
        agr_late.append(np.mean([v[800:].mean() for v in s]))
    lvl = np.array([[f[1000:].mean(0) for f in F[k]] for k in keys])   # subsets x schedules x obs
    rel = (lvl.std(0) / lvl.mean(0)).mean(0)
    print(f'{tag} SPREAD subsets {keys}: pairwise agreement all {np.mean(agr):.3f}  t>=800 {np.mean(agr_late):.3f}  '
          f'min {np.min(agr):.3f};  long-run level (t>=1000) rel. std per obs {np.round(rel, 3)}', flush=True)
    for k in keys:
        print(f'   {k:6s} mean level t>=1000 {np.round(np.mean([f[1000:].mean(0) for f in F[k]], 0), 1)}  '
              f'max {np.round(np.max([f.max(0) for f in F[k]], 0), 1)}  finite {all(np.all(np.isfinite(f)) for f in F[k])}')
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('--core', default='social_contagion_core_v2')
    ap.add_argument('--starts', type=int, default=3); ap.add_argument('--nfev', type=int, default=200)
    ap.add_argument('--jobs', type=int, default=3); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--prior_w', type=float, default=1.0); ap.add_argument('--warm', default=None)
    ap.add_argument('--save', default=None); ap.add_argument('--subsets', default=','.join(SUBSETS))
    ap.add_argument('--fix', default='', help='name=value,... parameters held fixed')
    ap.add_argument('--tag', default=None, help='output subfolder (default: core name)')
    a = ap.parse_args()
    fixed = {k: float(v) for k, v in (x.split('=') for x in a.fix.split(',') if x)}
    core = importlib.import_module(a.core)
    runs = load_runs(SYS)
    files = [r['file'] for r in runs]
    out = ROOT / 'experiments' / 'preds' / 'soc_gb' / (a.tag or a.core); out.mkdir(parents=True, exist_ok=True)
    kw = dict(starts=a.starts, nfev=a.nfev, seed=a.seed, prior_w=a.prior_w, warm=a.warm, fixed=fixed)
    jobs = []
    if a.mode in ('fit',):
        jobs.append((a.core, 'fit', 'all', files, 0, kw))
    if a.mode in ('h200', 'all'):
        jobs.append((a.core, 'h200', 'h200', files, 200, kw))
    if a.mode in ('loro', 'all'):
        jobs += [(a.core, 'loro', f, [g for g in files if g != f], 0, kw) for f in files]
    if a.mode in ('spread', 'all'):
        jobs += [(a.core, 'spread', s, [g for g in files if g[2] in s], 0, kw) for s in a.subsets.split(',')]
    t0 = time.time()
    with Pool(min(a.jobs, len(jobs))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f'{a.core}: {len(jobs)} fits in {time.time() - t0:.0f}s (starts {a.starts}, nfev {a.nfev}, prior_w {a.prior_w})')
    spread = {}
    loro = []
    for kind, key, P, dt in res:
        if kind == 'fit':
            tot = []
            for r in runs:
                F = predict(core, P, r); s = sc(F, arr(r)[2])
                np.save(out / f'fit__{r["file"][:-5]}.npy', F)
                tot.append(s.mean())
                print(f'  in-sample {r["file"]}: {s.mean():.3f} {np.round(s.mean(0), 3)}')
            print(f'{a.core} IN-SAMPLE mean {np.mean(tot):.3f}  ({dt:.0f}s)')
            print(json.dumps({k: round(v, 5) for k, v in P.items()}))
            (out / 'fit_params.json').write_text(json.dumps(P, indent=1))
            if a.save:
                Path(a.save).write_text(json.dumps(P, indent=1) + '\n'); print('wrote', a.save)
        elif kind == 'h200':
            tot, n, pe, te, ne = np.zeros(2), 0, [], 0.0, 0
            from data_audit import step_class
            for r in runs:
                if len(r['actions']) <= 200:
                    continue
                F = predict(core, P, r); s = sc(F, arr(r)[2])[200:]
                np.save(out / f'h200__{r["file"][:-5]}.npy', F)
                m = np.array([step_class(SPEC, x) == 'eval' for x in r['actions']])[200:]
                tot += s.sum(0); n += len(s); te += s.mean(1)[m].sum(); ne += m.sum()
                pe.append(f'{r["file"][:3]} {s.mean():.3f}')
            print(f'{a.core} HORIZON200 all {tot.sum() / n / 2:.3f} per-obs {np.round(tot / n, 3)} eval-like '
                  f'{te / max(ne, 1):.3f}  [{", ".join(pe)}]  ({dt:.0f}s)')
            (out / 'h200_params.json').write_text(json.dumps(P, indent=1))
        elif kind == 'loro':
            r = next(x for x in runs if x['file'] == key)
            F = predict(core, P, r); s = sc(F, arr(r)[2])
            np.save(out / f'loro__{key[:-5]}.npy', F)
            loro.append((key, s.mean(), s.mean(0), len(s)))
            (out / f'loro_params_{key[:3]}.json').write_text(json.dumps(P, indent=1))
        else:
            spread[key] = P
            (out / f'spread_params_{key}.json').write_text(json.dumps(P, indent=1))
    if loro:
        for key, m, per, _ in loro:
            print(f'  loro {key}: {m:.3f} {np.round(per, 3)}')
        per = np.mean([x[2] for x in loro], 0)
        sw = sum(x[1] * x[3] for x in loro) / sum(x[3] for x in loro)
        print(f'{a.core} LORO mean {np.mean([x[1] for x in loro]):.3f} step-weighted {sw:.3f} per-obs {np.round(per, 3)}')
    if spread:
        spread_report(core, spread, a.core)
        for k, P in spread.items():
            print(f'   {k}: ' + json.dumps({n: round(v, 4) for n, v in P.items()}))


if __name__ == '__main__':
    main()
