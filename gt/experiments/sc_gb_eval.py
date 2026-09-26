"""Local evaluation of a supply_chain grey-box core (no simulator calls).

  python experiments/sc_gb_eval.py <core_module> [--mode loro|h200|both|fit] [--starts 4] [--max_nfev 200]

loro : leave-one-run-out on full runs (calibrated sigma, same metric as fitnp cv --calsig)
h200 : fit on the first 200 steps of every run, forecast every run from reset, score t >= 200 (all steps and
       eval-like steps), like experiments/judge.py horizon200
fit  : fit on all runs, print in-sample scores, save params to experiments/preds/sc_gb/<core>_params.json
Predictions are saved under experiments/preds/sc_gb/<core>/.
"""
import argparse, importlib, json, sys, time, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
np.seterr(all='ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
from data_audit import step_class  # noqa
from judge import calibrated_sigma  # noqa
from fitnp import simulate  # noqa
from branches import truncate  # noqa
from fitnp import unpack, z_init  # noqa


def gb_fit(core, spec, train, weights, sigma, starts=4, max_nfev=200, seed=0, pert=0.25, top=3, refine=400):
    """Multi-start bounded TRF least squares (Cauchy loss) on sigma-scaled residuals; the best `top` starts are
    refined with `refine` more evaluations. Same objective as branches.gb_fit."""
    from scipy.optimize import least_squares
    data = []
    for r, w in zip(train, weights):
        y0, u, Y = arr(spec, r)
        data.append((y0, u, Y, np.sqrt(w)))
    sig = np.array([sigma[k] for k in spec['observables']])
    n, h = len(core.PARAMS), 1e-4

    def resid(Z):
        P = unpack(Z, core)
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

    def solve(z, nfev):
        sol = least_squares(fun, z, jac=jac, bounds=(0.0, 1.0), loss='cauchy', max_nfev=nfev, x_scale='jac')
        return float(np.sum(np.log1p(sol.fun ** 2))), sol.x

    rng = np.random.default_rng(seed)
    cands = []
    for s in range(starts):
        z = z_init(core) if s == 0 else np.clip(z_init(core) + rng.normal(0, pert, n), 1e-3, 1 - 1e-3)
        cands.append(solve(z, max_nfev))
    cands.sort(key=lambda c: c[0])
    if refine:
        cands = sorted([solve(z, refine) for _, z in cands[:top]], key=lambda c: c[0])
    return {k: float(v) for k, v in unpack(cands[0][1], core).items()}

SYS = 'supply_chain'


def arr(spec, r):
    obs, ctr = list(spec['observables']), list(spec['bounds'])
    y0 = np.array([r['initial'][k] for k in obs], float)
    u = np.array([[a[c] for c in ctr] for a in r['actions']], float)
    Y = np.array([[o[k] for k in obs] for o in r['observations']], float)
    return y0, u, Y


def sc(P, Y, sig):
    return 1 / (1 + np.abs(P - Y) / sig)


def long_check(core, spec, params_path, name, T=4000, n=12):
    """4,000-step open-loop rollouts on synthetic eval-like schedules (3 per category) from recorded resets."""
    from schedules import eval_like
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    P = json.loads(Path(params_path).read_text())
    obs, ctr = list(spec['observables']), list(spec['bounds'])
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(4, 1, figsize=(18, 13))
    for i in range(n):
        y0 = np.array([resets[i % len(resets)]['observation'][k] for k in obs], float)
        acts = eval_like(spec, T, rng, kind=i % 4)
        u = np.array([[x[c] for c in ctr] for x in acts], float)
        F = simulate(core, P, y0, u)
        ok = np.all(np.isfinite(F))
        print(f'  kind {i % 4} ep {i}: finite={ok} min {np.round(F.min(0), 1)} max {np.round(F.max(0), 1)} '
              f'mean {np.round(F.mean(0), 1)} last {np.round(F[-1], 1)}')
        if i < 4:
            for j in range(3):
                ax[j].plot(F[:, j], lw=0.7, label=f'kind {i}')
            ax[3].plot(u[:, 0] / 80 + i * 1.2, lw=0.7)
    for j in range(3):
        ax[j].set_ylabel(obs[j]); ax[j].legend(fontsize=7)
    ax[3].set_ylabel('order/80 (offset per kind)')
    plt.tight_layout(); plt.savefig(ROOT / 'data' / SYS / 'plots' / f'long_{name}.png', dpi=50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('core'); ap.add_argument('--mode', default='both')
    ap.add_argument('--starts', type=int, default=4); ap.add_argument('--max_nfev', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--refine', type=int, default=400)
    ap.add_argument('--pert', type=float, default=0.25); ap.add_argument('--tag', default='')
    ap.add_argument('--params', default=None)
    a = ap.parse_args()
    core = importlib.import_module(a.core)
    spec = load_specs()[SYS]; runs = load_runs(SYS); obs = list(spec['observables'])
    sig = calibrated_sigma(SYS, obs)
    sigma = {o: s for o, s in zip(obs, sig)}   # fit with calibrated sigma (only relative scale matters)
    out = ROOT / 'experiments' / 'preds' / 'sc_gb' / (a.core + a.tag); out.mkdir(parents=True, exist_ok=True)
    fitkw = dict(starts=a.starts, max_nfev=a.max_nfev, seed=a.seed, refine=a.refine, pert=a.pert)

    def predict(P, r):
        y0, u, _ = arr(spec, r)
        return simulate(core, P, y0, u)

    if a.mode in ('h200', 'both'):
        t0 = time.time()
        train = [truncate(r, 200) for r in runs]
        P = gb_fit(core, spec, train, [np.ones(200) for _ in train], sigma, **fitkw)
        tot = np.zeros(3); n = 0; te = 0.0; ne = 0
        for r in runs:
            F = predict(P, r); _, u, Y = arr(spec, r)
            np.save(out / f'h200__{r["file"][:-5]}.npy', F)
            s = sc(F, Y, sig)[200:]
            m = np.array([step_class(spec, x) == 'eval' for x in r['actions']])[200:]
            tot += s.sum(0); n += len(s); te += s.mean(1)[m].sum(); ne += m.sum()
            print(f'  h200 {r["file"]}: {s.mean():.3f} {np.round(s.mean(0), 3)}')
        print(f'{a.core} HORIZON200 all {tot.sum() / n / 3:.3f} per-obs {np.round(tot / n, 3)} eval-like '
              f'{te / max(ne, 1):.3f} ({time.time() - t0:.0f}s)', flush=True)
        (out / 'h200_params.json').write_text(json.dumps(P, indent=1))
    if a.mode in ('loro', 'both'):
        res = []; tw = 0.0; nw = 0
        for i, test in enumerate(runs):
            t0 = time.time()
            train = [r for j, r in enumerate(runs) if j != i]
            P = gb_fit(core, spec, train, [np.ones(len(r['actions'])) for r in train], sigma, **fitkw)
            F = predict(P, test); _, _, Y = arr(spec, test)
            np.save(out / f'loro__{test["file"][:-5]}.npy', F)
            s = sc(F, Y, sig)
            res.append(s.mean()); tw += s.mean(1).sum(); nw += len(s)
            print(f'  loro {test["file"]}: {s.mean():.3f} {np.round(s.mean(0), 3)} ({time.time() - t0:.0f}s)', flush=True)
        print(f'{a.core} LORO mean {np.mean(res):.3f} step-weighted {tw / nw:.3f} folds {np.round(res, 3)}', flush=True)
    if a.mode == 'long':
        long_check(core, spec, a.params or str(out / 'fit_params.json'), a.core + a.tag)
    if a.mode == 'fit':
        t0 = time.time()
        P = gb_fit(core, spec, runs, [np.ones(len(r['actions'])) for r in runs], sigma, **fitkw)
        for r in runs:
            F = predict(P, r); _, _, Y = arr(spec, r)
            np.save(out / f'fit__{r["file"][:-5]}.npy', F)
            s = sc(F, Y, sig)
            print(f'  in-sample {r["file"]}: {s.mean():.3f} {np.round(s.mean(0), 3)}')
        (out / 'fit_params.json').write_text(json.dumps(P, indent=1))
        print(f'{a.core} fit done ({time.time() - t0:.0f}s)', P, flush=True)


if __name__ == '__main__':
    main()
