"""market lab: grey-box fits with the ad_auction recipe (bounded LSQ, multi-start, cauchy loss), plus the judges
that matter for market -- LORO, the structural holdout (fit runs 001-004 only, score 005+006), per-observable
and per-regime scores, and long-run stability.

  python experiments/mk_lab.py fit --tag t1 --core market_core_p1 [--weighting eq] [--starts 4] [--fix '{}']
         [--kinds loro,s14,full] [--workers 6] [--sigma cal]
  python experiments/mk_lab.py show t1 [t2 ...]
  python experiments/mk_lab.py long t1            # 4,000-step eval-like stability + agreement with v4

Judges written to experiments/preds/mk_lab/<tag>/:
  loro__<stem>.npy   leave-one-run-out forecast of the held-out run
  s14__<stem>.npy    fit on runs 001-004 only, forecast every run (005/006 are true structural holdouts)
"""
import argparse, importlib, json, os, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
np.seterr(all='ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from score import load_runs, proxy_sigma  # noqa
from data_audit import step_class  # noqa
from xp import NP  # noqa
from mk_anchor import pseudo_runs  # noqa

SYSTEM = 'market'
OUT = ROOT / 'experiments' / 'preds' / 'mk_lab'
SPEC = load_specs()[SYSTEM]
OBS = list(SPEC['observables'])
CTRL = list(SPEC['bounds'])
CAL_K = json.loads((ROOT / 'modeling' / 'sigma_scale.json').read_text())[SYSTEM]
PSIG = proxy_sigma(SYSTEM, OBS)
SIG_PROXY = np.array([PSIG[k] for k in OBS])
SIG_CAL = SIG_PROXY * CAL_K
TRAIN14 = ('001', '002', '003', '004')


CLEAN = os.environ.get('GT_MARKET_CLEAN') == '1'


def runs_all():
    """The six runs; with GT_MARKET_CLEAN=1 the observations come from data/market/clean (experiments/mk_clean.py),
    which is what the board actually scores against ("the underlying noiseless physical observables")."""
    runs = load_runs(SYSTEM)
    if not CLEAN:
        return runs
    out = []
    for r in runs:
        f = ROOT / 'data' / SYSTEM / 'clean' / r['file']
        out.append({**r, 'observations': json.loads(f.read_text())['observations']} if f.exists() else r)
    return out


def arrays(r):
    y0 = np.array([r['initial'][k] for k in OBS], float)
    u = np.array([[a[c] for c in CTRL] for a in r['actions']], float)
    Y = np.array([[o[k] for k in OBS] for o in r['observations']], float)
    return y0, u, Y


def evalmask(r):
    return np.array([step_class(SPEC, a) == 'eval' for a in r['actions']])


def weights_for(r, weighting):
    T = len(r['actions']); t = np.arange(T, dtype=float)
    if weighting == 'eq':
        return np.ones(T)
    if weighting.startswith('lateF'):
        n, f = weighting[5:].split('_')
        return np.where(t < int(n), float(f), 1.0)
    if weighting.startswith('late'):
        return np.where(t < int(weighting[4:]), 0.1, 1.0)
    if weighting.startswith('ramp'):
        n = float(weighting[4:]); return 0.1 + 0.9 * np.clip(t / n, 0, 1)
    if weighting.startswith('exp'):
        n = float(weighting[3:]); return 1.0 - 0.9 * np.exp(-t / n)
    raise ValueError(weighting)


def load_core(name):
    return importlib.import_module(name)


def simulate(core, P, y0, u):
    x = core.init_state(y0, P, NP)
    out = np.empty((u.shape[0], len(OBS)) + np.shape(P[next(iter(P))]))
    for t in range(u.shape[0]):
        x, y = core.step(x, u[t], P, NP)
        for j in range(len(y)):
            out[t, j] = y[j]
    return out


def fit(core, train, weights, sig, starts=4, max_nfev=200, seed=0, fix=None, init=None, jitter=0.2,
        loss='cauchy', obsw=None):
    from scipy.optimize import least_squares
    fix = dict(fix or {})
    names = [k for k in core.PARAMS if k not in fix]
    lo = np.array([core.PARAMS[k][0] for k in names]); hi = np.array([core.PARAMS[k][1] for k in names])
    base = dict(init or {})
    z0 = np.array([min(max((base.get(k, core.PARAMS[k][2]) - lo[i]) / (hi[i] - lo[i]), 1e-3), 1 - 1e-3)
                   for i, k in enumerate(names)])
    zdef = np.array([min(max((core.PARAMS[k][2] - lo[i]) / (hi[i] - lo[i]), 1e-3), 1 - 1e-3)
                     for i, k in enumerate(names)])
    ow = np.ones(len(OBS)) if obsw is None else np.asarray(obsw, float)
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
            e = (pred - Y[:, :, None]) / sig[None, :, None] * sw[:, None, None] * ow[None, :, None]
            out.append(e.reshape(-1, Z.shape[1]))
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
        z = z0 if s == 0 else np.clip((z0 if init else zdef) + rng.normal(0, jitter, n), 1e-3, 1 - 1e-3)
        sol = least_squares(fun, z, jac=jac, bounds=(0.0, 1.0), loss=loss, max_nfev=max_nfev, x_scale='jac')
        m = -float(np.mean(1 / (1 + np.abs(fun(sol.x)))))
        if m < best[0]:
            best = (m, sol.x)
    P = {k: float(v[0]) for k, v in unpack(best[1][:, None]).items()}
    return {k: P[k] for k in core.PARAMS}


def forecast(core, P, r):
    y0, u, _ = arrays(r)
    return simulate(core, P, y0, u)


def _add_anchor(train, w, cfg):
    """Append v4-forecast pseudo-episodes at weight cfg['anchor'] (0 = off)."""
    lam = float(cfg.get('anchor') or 0.0)
    if lam <= 0:
        return train, w
    extra = pseudo_runs()
    return train + extra, w + [np.full(len(r['actions']), lam) for r in extra]


def _job(args):
    kind, i, cfg = args
    core = load_core(cfg['core'])
    runs = runs_all()
    sig = SIG_CAL if cfg['sigma'] == 'cal' else SIG_PROXY
    runw = {r['file'][:3]: 1.0 for r in runs}
    runw.update(cfg.get('runw') or {})
    init = json.loads(Path(cfg['init']).read_text()) if cfg.get('init') else None
    kw = dict(starts=cfg['starts'], max_nfev=cfg['max_nfev'], seed=cfg['seed'], fix=cfg['fix'], init=init,
              jitter=cfg['jitter'], loss=cfg['loss'], obsw=cfg.get('obsw'))
    out = OUT / cfg['tag']
    t0 = time.time()
    if kind == 'loro':
        train = [r for j, r in enumerate(runs) if j != i]
        w = [weights_for(r, cfg['weighting']) * runw[r['file'][:3]] for r in train]
        train, w = _add_anchor(train, w, cfg)
        P = fit(core, train, w, sig, **kw)
        (out / f'params_fold{i}.json').write_text(json.dumps(P, indent=1))
        np.save(out / f'loro__{runs[i]["file"][:-5]}.npy', forecast(core, P, runs[i]))
    elif kind == 's14':
        train = [r for r in runs if r['file'][:3] in TRAIN14]
        w = [weights_for(r, cfg['weighting']) * runw[r['file'][:3]] for r in train]
        train, w = _add_anchor(train, w, cfg)
        P = fit(core, train, w, sig, **kw)
        (out / 'params_s14.json').write_text(json.dumps(P, indent=1))
        for r in runs:
            np.save(out / f's14__{r["file"][:-5]}.npy', forecast(core, P, r))
    elif kind == 'full':
        w = [weights_for(r, cfg['weighting']) * runw[r['file'][:3]] for r in runs]
        tr, w = _add_anchor(list(runs), w, cfg)
        P = fit(core, tr, w, sig, **kw)
        (out / 'params_full.json').write_text(json.dumps(P, indent=1))
    return kind, i, time.time() - t0


def score_arr(P, Y, sig=SIG_CAL):
    return 1 / (1 + np.abs(P - Y) / sig)


def show(tag, judge='loro', quiet=False):
    runs = runs_all(); d = OUT / tag
    rows, tot, n, tot_e, n_e = [], np.zeros(len(OBS)), 0, np.zeros(len(OBS)), 0
    hold = np.zeros(len(OBS)); nh = 0
    for r in runs:
        stem = r['file'][:-5]; p = d / f'{judge}__{stem}.npy'
        if not p.exists():
            return None
        _, _, Y = arrays(r)
        s = score_arr(np.load(p), Y)
        m = evalmask(r)
        rows.append((r['file'][:3], s.mean(), s.mean(0)))
        tot += s.sum(0); n += len(s); tot_e += s[m].sum(0); n_e += m.sum()
        if judge == 's14' and r['file'][:3] not in TRAIN14:
            hold += s.sum(0); nh += len(s)
    per_obs = tot / n
    res = dict(tag=tag, judge=judge, all=float(per_obs.mean()), eval=float((tot_e / n_e).mean()),
               per_obs=per_obs.round(4).tolist(), folds={k: round(float(v), 4) for k, v, _ in rows},
               fold_mean=float(np.mean([v for _, v, _ in rows])))
    if nh:
        res['holdout'] = float((hold / nh).mean()); res['holdout_obs'] = (hold / nh).round(4).tolist()
    if not quiet:
        extra = f' HOLD56 {res["holdout"]:.4f} obs {np.round(res["holdout_obs"],3)}' if nh else ''
        print(f'{tag:26s} {judge:5s} all {res["all"]:.4f} eval {res["eval"]:.4f} obs {per_obs.round(3)}'
              f' folds ' + ' '.join(f'{k}:{v:.3f}' for k, v, _ in rows) + extra)
    return res


def run(cfg, kinds=('loro', 's14', 'full'), workers=6):
    out = OUT / cfg['tag']; out.mkdir(parents=True, exist_ok=True)
    (out / 'meta.json').write_text(json.dumps(cfg, indent=1))
    jobs = []
    if 'loro' in kinds:
        jobs += [('loro', i, cfg) for i in range(len(runs_all()))]
    for k in ('s14', 'full'):
        if k in kinds:
            jobs.append((k, -1, cfg))
    with Pool(min(workers, len(jobs))) as pool:
        for kind, i, dt in pool.imap_unordered(_job, jobs):
            print(f'  {cfg["tag"]} {kind} {i} done {dt:.0f}s', flush=True)
    for k in kinds:
        if k != 'full':
            show(cfg['tag'], k)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    p = argparse.ArgumentParser()
    p.add_argument('mode'); p.add_argument('tags', nargs='*')
    p.add_argument('--tag'); p.add_argument('--core', default='market_core')
    p.add_argument('--weighting', default='eq'); p.add_argument('--starts', type=int, default=4)
    p.add_argument('--max_nfev', type=int, default=200); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--fix', default='{}'); p.add_argument('--init', default=None)
    p.add_argument('--sigma', default='cal'); p.add_argument('--runw', default='{}')
    p.add_argument('--obsw', default=None, help='per-observable loss weights, e.g. 2,1,1')
    p.add_argument('--jitter', type=float, default=0.25); p.add_argument('--loss', default='cauchy')
    p.add_argument('--anchor', type=float, default=0.0, help='weight of the v4 long-run anchor episodes')
    p.add_argument('--kinds', default='loro,s14'); p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    if a.mode == 'show':
        for t in a.tags:
            show(t, 'loro'); show(t, 's14')
    else:
        cfg = dict(tag=a.tag, core=a.core, weighting=a.weighting, starts=a.starts, max_nfev=a.max_nfev,
                   seed=a.seed, fix=json.loads(a.fix), init=a.init, sigma=a.sigma,
                   runw=json.loads(a.runw), jitter=a.jitter, loss=a.loss, anchor=a.anchor,
                   obsw=[float(x) for x in a.obsw.split(',')] if a.obsw else None)
        run(cfg, tuple(a.kinds.split(',')), a.workers)
