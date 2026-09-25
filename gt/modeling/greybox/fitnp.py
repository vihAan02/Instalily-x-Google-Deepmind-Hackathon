"""Fast grey-box fitter: numpy simulation vectorized over parameter perturbations (whole Jacobian in one
pass) + scipy least_squares (TRF, bounded, robust loss). Leave-one-run-out CV, multi-start.

  python modeling/greybox/fitnp.py cv epidemic [--starts 6]
  python modeling/greybox/fitnp.py build epidemic
"""
import argparse, importlib, json, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

warnings.filterwarnings('ignore')
np.seterr(all='ignore')
ROOT = Path(__file__).resolve().parents[2]
for p in ('tools', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma, score  # noqa
from xp import NP  # noqa


def unpack(z, core):
    """z in [0,1]^n (possibly shape n x K) -> dict of physical params."""
    return {k: lo + (hi - lo) * z[i] for i, (k, (lo, hi, _)) in enumerate(core.PARAMS.items())}


def z_init(core, values=None):
    values = values or {}
    return np.array([min(max((values.get(k, init) - lo) / (hi - lo), 1e-3), 1 - 1e-3)
                     for k, (lo, hi, init) in core.PARAMS.items()])


def prep(spec, runs):
    controls, obs = list(spec['bounds']), list(spec['observables'])
    return [(np.array([r['initial'][k] for k in obs], float),
             np.array([[a[c] for c in controls] for a in r['actions']], float),
             np.array([[o[k] for k in obs] for o in r['observations']], float)) for r in runs]


def simulate(core, P, y0, u):
    """P values may be scalars or arrays of shape (K,); returns T x O (x K)."""
    x = core.init_state(y0, P, NP)
    out = np.empty((u.shape[0], len(y0)) + np.shape(P[next(iter(P))]))
    for t in range(u.shape[0]):
        x, y = core.step(x, u[t], P, NP)
        for j in range(len(y)):
            out[t, j] = y[j]
    return out


def residuals_batch(core, Z, data, sig):
    """Z: n x K -> residual matrix M x K."""
    P = unpack(Z, core)
    res = []
    for y0, u, Y in data:
        pred = simulate(core, P, y0, u)
        r = (pred - Y[:, :, None]) / sig[None, :, None]
        res.append(r.reshape(-1, Z.shape[1]))
    R = np.vstack(res)
    return np.where(np.isfinite(R), R, 1e3)


def fit(core, spec, runs, sigma, starts=6, seed=0, max_nfev=200, log=print, z0=None):
    data = prep(spec, runs)
    sig = np.array([sigma[k] for k in spec['observables']])
    h = 1e-4
    n = len(core.PARAMS)

    def fun(z):
        return residuals_batch(core, z[:, None], data, sig)[:, 0]

    def jac(z):
        Z = np.repeat(z[:, None], n + 1, axis=1)
        step = np.where(z + h <= 1.0, h, -h)
        Z[np.arange(n), np.arange(n)] += step
        R = residuals_batch(core, Z, data, sig)
        return (R[:, :n] - R[:, n:n + 1]) / step[None, :]

    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for s in range(starts):
        if s == 0:
            z = z0 if z0 is not None else z_init(core)
        else:
            z = np.clip(z_init(core) + rng.normal(0, 0.2, n), 1e-3, 1 - 1e-3)
        t0 = time.time()
        sol = least_squares(fun, z, jac=jac, bounds=(0.0, 1.0), loss='cauchy', f_scale=1.0, max_nfev=max_nfev,
                            x_scale='jac')
        e = np.abs(fun(sol.x))
        metric = float(np.mean(1 / (1 + e)))
        log(f'   start {s}: in-sample score {metric:.4f} ({time.time()-t0:.0f}s, nfev {sol.nfev})')
        if -metric < best[0]:
            best = (-metric, sol.x)
    return {k: float(v) for k, v in unpack(best[1], core).items()}


def forecast(core, P, spec, r):
    (y0, u, _), = prep(spec, [r])
    return simulate(core, P, y0, u)


def cal_sigma(system, obs, calsig):
    sigma = proxy_sigma(system, obs)
    if calsig:
        k = json.loads((ROOT / 'modeling' / 'sigma_scale.json').read_text()).get(system, 1.0)
        sigma = {o: v * k for o, v in sigma.items()}
    return sigma


def cv(system, calsig=False, exclude=(), tag='gb', **kw):
    core = importlib.import_module(f'{system}_core')
    spec = load_specs()[system]; runs = [r for r in load_runs(system) if r['file'][:3] not in exclude]
    obs = list(spec['observables'])
    sigma = cal_sigma(system, obs, calsig)
    res = []
    for i, test in enumerate(runs):
        t0 = time.time()
        P = fit(core, spec, [r for j, r in enumerate(runs) if j != i], sigma, **kw)
        Y = np.array([[o[k] for k in obs] for o in test['observations']])
        F = forecast(core, P, spec, test)
        oof = ROOT / 'data' / system / 'oof'; oof.mkdir(exist_ok=True)
        np.save(oof / f'{tag}_{test["file"].replace(".json", "")}.npy', F)
        s, per = score(F, Y, sigma)
        res.append(s)
        print(f'{system} fold {test["file"]}: {s:.3f} {({k: round(v, 3) for k, v in per.items()})} ({time.time()-t0:.0f}s)', flush=True)
    print(f'{system} greybox CV mean {np.mean(res):.3f}', flush=True)


def build(system, calsig=False, exclude=(), out_name=None, **kw):
    core = importlib.import_module(f'{system}_core')
    spec = load_specs()[system]; runs = [r for r in load_runs(system) if r['file'][:3] not in exclude]
    P = fit(core, spec, runs, cal_sigma(system, list(spec['observables']), calsig), **kw)
    out = ROOT / 'modeling' / 'greybox' / (out_name or f'{system}_params.json')
    out.write_text(json.dumps(P, indent=1) + '\n')
    print('wrote', out, P)
    return P


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode'); p.add_argument('system')
    p.add_argument('--starts', type=int, default=6); p.add_argument('--max_nfev', type=int, default=200)
    p.add_argument('--calsig', action='store_true'); p.add_argument('--exclude', default='')
    p.add_argument('--tag', default='gb'); p.add_argument('--out', default=None)
    a = p.parse_args()
    kw = dict(starts=a.starts, max_nfev=a.max_nfev, calsig=a.calsig, exclude=tuple(x for x in a.exclude.split(',') if x))
    if a.mode == 'cv':
        cv(a.system, tag=a.tag, **kw)
    else:
        build(a.system, out_name=a.out, **kw)
