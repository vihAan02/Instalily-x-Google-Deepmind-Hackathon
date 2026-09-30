"""ad_auction lab: weighted grey-box fits, LORO / horizon judges with per-fold and per-observable scores.

  python experiments/ad_lab.py loro --tag late100 [--core ad_auction_core] [--weighting late100] [--starts 4]
         [--fix '{"rival":0}'] [--init params.json] [--sigma proxy|cal] [--runw 1,1,1,1] [--workers 5]
  python experiments/ad_lab.py show late100 [other tags...]

Outputs experiments/preds/ad_lab/<tag>/: loro__<stem>.npy (held-out forecasts), h200__<stem>.npy (horizon judge:
fit on the first 200 steps of every run, forecast every run), params_fold<i>.json, params_full.json, meta.json.
Scores use the calibrated sigma (proxy std x 0.62), like tools/predict_public.py.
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
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma  # noqa
from data_audit import step_class  # noqa
from xp import NP  # noqa

SYSTEM = 'ad_auction'
OUT = ROOT / 'experiments' / 'preds' / 'ad_lab'
SPEC = load_specs()[SYSTEM]
OBS = list(SPEC['observables'])
CTRL = list(SPEC['bounds'])
CAL_K = json.loads((ROOT / 'modeling' / 'sigma_scale.json').read_text())[SYSTEM]
PSIG = proxy_sigma(SYSTEM, OBS)
SIG_PROXY = np.array([PSIG[k] for k in OBS])
SIG_CAL = SIG_PROXY * CAL_K


def runs_all():
    return load_runs(SYSTEM)


def arrays(r):
    y0 = np.array([r['initial'][k] for k in OBS], float)
    u = np.array([[a[c] for c in CTRL] for a in r['actions']], float)
    Y = np.array([[o[k] for k in OBS] for o in r['observations']], float)
    return y0, u, Y


def evalmask(r):
    return np.array([step_class(SPEC, a) == 'eval' for a in r['actions']])


def weights_for(r, weighting):
    """Per-step weights. late<N>: first N steps x0.1 (hard). ramp<N>: 0.1 -> 1 linearly over N steps.
    exp<N>: 1 - 0.9 exp(-t/N). lateF<N>_<f>: first N steps x f. eq: ones."""
    T = len(r['actions']); t = np.arange(T, dtype=float)
    if weighting == 'eq':
        return np.ones(T)
    if weighting == 'late':
        return np.where(t < 50, 0.3, 1.0)
    if weighting.startswith('lateF'):
        n, f = weighting[5:].split('_')
        return np.where(t < int(n), float(f), 1.0)
    if weighting.startswith('late'):
        return np.where(t < int(weighting[4:]), 0.1, 1.0)
    if weighting.startswith('ramp'):
        n = float(weighting[4:])
        return 0.1 + 0.9 * np.clip(t / n, 0, 1)
    if weighting.startswith('exp'):
        n = float(weighting[3:])
        return 1.0 - 0.9 * np.exp(-t / n)
    raise ValueError(weighting)


def load_core(name):
    return importlib.import_module(name)


def simulate(core, P, y0, u):
    x = core.init_state(y0, P, NP)
    out = np.empty((u.shape[0], len(y0)) + np.shape(P[next(iter(P))]))
    for t in range(u.shape[0]):
        x, y = core.step(x, u[t], P, NP)
        for j in range(len(y)):
            out[t, j] = y[j]
    return out


def fit(core, train, weights, sig, starts=4, max_nfev=200, seed=0, fix=None, init=None, jitter=0.2, loss='cauchy'):
    """Weighted bounded least squares on the unit cube (same recipe as branches.gb_fit), with fixed parameters and an
    optional warm start (start 0 = init if given, else the core defaults)."""
    from scipy.optimize import least_squares
    fix = dict(fix or {})
    names = [k for k in core.PARAMS if k not in fix]
    lo = np.array([core.PARAMS[k][0] for k in names]); hi = np.array([core.PARAMS[k][1] for k in names])
    base = dict(init or {})
    z0 = np.array([min(max((base.get(k, core.PARAMS[k][2]) - core.PARAMS[k][0]) / (hi[i] - lo[i]), 1e-3), 1 - 1e-3)
                   for i, k in enumerate(names)])
    zdef = np.array([min(max((core.PARAMS[k][2] - core.PARAMS[k][0]) / (hi[i] - lo[i]), 1e-3), 1 - 1e-3)
                     for i, k in enumerate(names)])
    data = []
    for r, w in zip(train, weights):
        y0, u, Y = arrays(r)
        data.append((y0, u, Y, np.sqrt(w)))
    n, h = len(names), 1e-4

    def unpack(Z):
        P = {k: lo[i] + (hi[i] - lo[i]) * Z[i] for i, k in enumerate(names)}
        K = Z.shape[1]
        for k, v in fix.items():
            P[k] = np.full(K, float(v))
        return P

    def resid(Z):
        P = unpack(Z)
        out = []
        for y0, u, Y, sw in data:
            pred = simulate(core, P, y0, u)
            out.append(((pred - Y[:, :, None]) / sig[None, :, None] * sw[:, None, None]).reshape(-1, Z.shape[1]))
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
    allsol = []
    for s in range(starts):
        if s == 0:
            z = z0
        else:
            z = np.clip((z0 if init else zdef) + rng.normal(0, jitter, n), 1e-3, 1 - 1e-3)
        sol = least_squares(fun, z, jac=jac, bounds=(0.0, 1.0), loss=loss, max_nfev=max_nfev, x_scale='jac')
        m = -float(np.mean(1 / (1 + np.abs(fun(sol.x)))))
        allsol.append((m, sol.x))
        if m < best[0]:
            best = (m, sol.x)
    P = {k: float(v[0]) for k, v in unpack(best[1][:, None]).items()}
    return {k: P[k] for k in core.PARAMS}   # keep core order


def forecast(core, P, r):
    y0, u, _ = arrays(r)
    return simulate(core, P, y0, u)


def truncate(r, n):
    return {**r, 'actions': r['actions'][:n], 'observations': r['observations'][:n]}


def _job(args):
    kind, i, cfg = args
    core = load_core(cfg['core'])
    runs = runs_all()
    sig = SIG_CAL if cfg['sigma'] == 'cal' else SIG_PROXY
    runw = list(cfg['runw']) + [1.0] * (len(runs) - len(cfg['runw']))   # pad for runs added later (e.g. 005)
    init = json.loads(Path(cfg['init']).read_text()) if cfg.get('init') else None
    kw = dict(starts=cfg['starts'], max_nfev=cfg['max_nfev'], seed=cfg['seed'], fix=cfg['fix'], init=init,
              jitter=cfg['jitter'], loss=cfg['loss'])
    out = OUT / cfg['tag']
    t0 = time.time()
    if kind == 'loro':
        train = [r for j, r in enumerate(runs) if j != i]
        w = [weights_for(r, cfg['weighting']) * runw[j] for j, r in enumerate(runs) if j != i]
        if cfg.get('init_fold'):
            p = Path(cfg['init_fold'].format(i=i))
            if p.exists():
                kw['init'] = json.loads(p.read_text())
        P = fit(core, train, w, sig, **kw)
        (out / f'params_fold{i}.json').write_text(json.dumps(P, indent=1))
        np.save(out / f'loro__{runs[i]["file"][:-5]}.npy', forecast(core, P, runs[i]))
    elif kind == 'full':
        w = [weights_for(r, cfg['weighting']) * runw[j] for j, r in enumerate(runs)]
        P = fit(core, runs, w, sig, **kw)
        (out / 'params_full.json').write_text(json.dumps(P, indent=1))
    elif kind == 'h200':
        H = 200
        if cfg.get('init_h200'):
            kw['init'] = json.loads(Path(cfg['init_h200']).read_text())
        train = [truncate(r, H) for r in runs]
        w = [weights_for(r, cfg['weighting'])[:H] * runw[j] for j, r in enumerate(runs)]
        P = fit(core, train, w, sig, **kw)
        (out / 'params_h200.json').write_text(json.dumps(P, indent=1))
        for r in runs:
            np.save(out / f'h200__{r["file"][:-5]}.npy', forecast(core, P, r))
    return kind, i, time.time() - t0


def score_arr(P, Y, sig=SIG_CAL):
    return 1 / (1 + np.abs(P - Y) / sig)


def show(tag, judge='loro', quiet=False):
    runs = runs_all()
    d = OUT / tag
    per_fold, tot, n, tot_e, n_e = [], np.zeros(3), 0, np.zeros(3), 0
    start = 200 if judge == 'h200' else 0
    for r in runs:
        stem = r['file'][:-5]
        p = d / f'{judge}__{stem}.npy'
        if not p.exists():
            return None
        _, _, Y = arrays(r)
        s = score_arr(np.load(p), Y)[start:]
        m = evalmask(r)[start:]
        per_fold.append(s.mean())
        tot += s.sum(0); n += len(s); tot_e += s[m].sum(0); n_e += m.sum()
    per_obs = tot / n
    res = dict(tag=tag, judge=judge, all=float(per_obs.mean()), eval=float((tot_e / n_e).mean()),
               per_obs=per_obs.round(4).tolist(), folds=[round(float(x), 4) for x in per_fold],
               fold_mean=float(np.mean(per_fold)))
    if not quiet:
        print(f'{tag:28s} {judge:5s} all {res["all"]:.4f} eval {res["eval"]:.4f} fold-mean {res["fold_mean"]:.4f} '
              f'obs {per_obs.round(3)} folds {np.round(per_fold, 3)}')
    return res


def run(cfg, kinds=('loro', 'full', 'h200'), workers=5):
    out = OUT / cfg['tag']; out.mkdir(parents=True, exist_ok=True)
    (out / 'meta.json').write_text(json.dumps(cfg, indent=1))
    jobs = []
    if 'loro' in kinds:
        jobs += [('loro', i, cfg) for i in range(len(runs_all()))]
    if 'full' in kinds:
        jobs.append(('full', -1, cfg))
    if 'h200' in kinds:
        jobs.append(('h200', -1, cfg))
    with Pool(min(workers, len(jobs))) as pool:
        for kind, i, dt in pool.imap_unordered(_job, jobs):
            print(f'  {cfg["tag"]} {kind} {i} done {dt:.0f}s', flush=True)
    show(cfg['tag'], 'loro'); show(cfg['tag'], 'h200')


if __name__ == '__main__':
    import os
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    p = argparse.ArgumentParser()
    p.add_argument('mode'); p.add_argument('tags', nargs='*')
    p.add_argument('--tag'); p.add_argument('--core', default='ad_auction_core')
    p.add_argument('--weighting', default='late100'); p.add_argument('--starts', type=int, default=4)
    p.add_argument('--max_nfev', type=int, default=200); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--fix', default='{}'); p.add_argument('--init', default=None)
    p.add_argument('--init_fold', default=None, help='per-fold warm start, path with {i}')
    p.add_argument('--init_h200', default=None, help='warm start for the horizon200 fit')
    p.add_argument('--sigma', default='proxy'); p.add_argument('--runw', default='1,1,1,1')
    p.add_argument('--jitter', type=float, default=0.2); p.add_argument('--loss', default='cauchy')
    p.add_argument('--kinds', default='loro,full,h200'); p.add_argument('--workers', type=int, default=5)
    a = p.parse_args()
    if a.mode == 'show':
        for t in a.tags:
            show(t, 'loro'); show(t, 'h200')
    else:
        cfg = dict(tag=a.tag, core=a.core, weighting=a.weighting, starts=a.starts, max_nfev=a.max_nfev, seed=a.seed,
                   fix=json.loads(a.fix), init=a.init, init_fold=a.init_fold, init_h200=a.init_h200, sigma=a.sigma,
                   runw=[float(x) for x in a.runw.split(',')], jitter=a.jitter, loss=a.loss)
        run(cfg, tuple(a.kinds.split(',')), a.workers)
