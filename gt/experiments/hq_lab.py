"""hospital_queue lab = hq_gb_eval with per-step/per-observable fit weights (no simulator calls).

  python experiments/hq_lab.py <core_module> --mode fit|loro|h200 [--wmode eq|subcap|subcap2] [...]

Why: 1400 of the 1850 observed steps sit at the overflow cap (queue 320-331), where the truth is pinned whatever
the parameters do, so those steps carry almost no information about the population dynamics - yet they dominate
the loss. Only the sub-cap plateaus constrain it, and they are exactly the held-out folds that fail
(004 dg 0.35 -> 271.6 observed vs 304-322 predicted, 003 t482-520 dg 0.10 -> 249). `subcap` keeps the weight on
wait/discharges everywhere but down-weights the QUEUE residual at capped steps; `subcap2` down-weights all three.
Scores printed are unweighted, so they stay comparable with hq_gb_eval.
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
from score import load_runs  # noqa
from data_audit import step_class  # noqa
from judge import calibrated_sigma  # noqa
from fitnp import simulate, unpack, z_init  # noqa

SYS = 'hospital_queue'
OBS = ['wait_time', 'queue', 'discharges']


def arr(spec, r):
    ctr = list(spec['bounds'])
    y0 = np.array([r['initial'][k] for k in OBS], float)
    u = np.array([[a[c] for c in ctr] for a in r['actions']], float)
    Y = np.array([[o[k] for k in OBS] for o in r['observations']], float)
    return y0, u, Y


def truncate(r, H):
    return {**r, 'actions': r['actions'][:H], 'observations': r['observations'][:H]}


def sc(P, Y, sig):
    return 1 / (1 + np.abs(P - Y) / sig)


CAP = 300.0   # observed queue above this = at the overflow cap (observed max 334.6)


def step_weights(Y, wmode):
    """T x 3 fit weights. 'subcap' down-weights the queue residual where the queue is pinned at the cap."""
    W = np.ones_like(Y)
    if wmode == 'eq':
        return W
    m = Y[:, 1] > CAP
    if wmode == 'subcap':
        W[m, 1] = 0.2
    elif wmode == 'subcap2':
        W[m, :] = 0.2
    else:
        raise ValueError(wmode)
    return W


def gb_fit(core, spec, train, sig, starts=4, max_nfev=200, seed=0, pert=0.25, top=2, refine=300, z0=None,
           log=None, wobs=(1.0, 1.0, 1.0), wmode='eq'):
    """Multi-start bounded TRF least squares (Cauchy loss) on sigma-scaled residuals; best `top` starts refined."""
    from scipy.optimize import least_squares
    data = [arr(spec, r) for r in train]
    sw = [step_weights(d[2], wmode) for d in data]
    wv = np.array(wobs)
    n, h = len(core.PARAMS), 1e-4

    def resid(Z):
        P = unpack(Z, core)
        out = []
        for (y0, u, Y), w in zip(data, sw):
            pred = simulate(core, P, y0, u)
            out.append(((pred - Y[:, :, None]) / sig[None, :, None] * wv[None, :, None]
                        * w[:, :, None]).reshape(-1, Z.shape[1]))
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
    base = z_init(core) if z0 is None else z0
    cands = []
    for s in range(starts):
        z = base if (s == 0 and seed == 0) else np.clip(base + rng.normal(0, pert, n), 1e-3, 1 - 1e-3)
        t0 = time.time()
        cands.append(solve(z, max_nfev))
        if log:
            log(f'   start {s}: loss {cands[-1][0]:.1f} ({time.time() - t0:.0f}s)')
    cands.sort(key=lambda c: c[0])
    if refine:
        cands = sorted([solve(z, refine) for _, z in cands[:top]], key=lambda c: c[0])
        if log:
            log(f'   refined best loss {cands[0][0]:.1f}')
    return {k: float(v) for k, v in unpack(cands[0][1], core).items()}


def emask(spec, r):
    return np.array([step_class(spec, a) == 'eval' for a in r['actions']])


def _loro_job(a):
    core_name, i, kw, warm = a
    core = importlib.import_module(core_name)
    spec = load_specs()[SYS]; runs = load_runs(SYS)
    sig = calibrated_sigma(SYS, OBS)
    z0 = z_init(core, json.loads(Path(warm).read_text())) if warm else None
    train = [r for j, r in enumerate(runs) if j != i]
    return gb_fit(core, spec, train, sig, z0=z0, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('core'); ap.add_argument('--mode', default='fit')
    ap.add_argument('--starts', type=int, default=4); ap.add_argument('--max_nfev', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--refine', type=int, default=300)
    ap.add_argument('--pert', type=float, default=0.25); ap.add_argument('--tag', default='')
    ap.add_argument('--params', default=None); ap.add_argument('--warm', default=None)
    ap.add_argument('--jobs', type=int, default=3); ap.add_argument('--top', type=int, default=2)
    ap.add_argument('--save', default=None, help='fit: also write params json here')
    ap.add_argument('--wmode', default='eq', help='eq | subcap | subcap2')
    ap.add_argument('--ens', type=int, default=1, help='loro: independent fits (seeds seed..seed+ens-1) per fold, '
                                                        'predictions averaged')
    a = ap.parse_args()
    core = importlib.import_module(a.core)
    spec = load_specs()[SYS]; runs = load_runs(SYS)
    sig = calibrated_sigma(SYS, OBS)
    out = ROOT / 'experiments' / 'preds' / 'hq_gb' / (a.core + a.tag); out.mkdir(parents=True, exist_ok=True)
    fitkw = dict(starts=a.starts, max_nfev=a.max_nfev, seed=a.seed, refine=a.refine, pert=a.pert, top=a.top,
                 wmode=a.wmode)
    z0 = z_init(core, json.loads(Path(a.warm).read_text())) if a.warm else None

    def predict(P, r):
        y0, u, _ = arr(spec, r)
        return simulate(core, P, y0, u)

    if a.mode == 'fit':
        t0 = time.time()
        P = gb_fit(core, spec, runs, sig, z0=z0, log=print, **fitkw)
        tw = 0.0; nw = 0; per = np.zeros(3)
        for r in runs:
            F = predict(P, r); _, _, Y = arr(spec, r)
            np.save(out / f'fit__{r["file"][:-5]}.npy', F)
            s = sc(F, Y, sig)
            tw += s.mean(1).sum(); nw += len(s); per += s.sum(0)
            print(f'  in-sample {r["file"]}: {s.mean():.3f} {np.round(s.mean(0), 3)}')
        print(f'{a.core}{a.tag} in-sample step-weighted {tw / nw:.4f} per-obs {np.round(per / nw, 3)} '
              f'({time.time() - t0:.0f}s)', flush=True)
        (out / 'fit_params.json').write_text(json.dumps(P, indent=1))
        if a.save:
            Path(a.save).write_text(json.dumps(P, indent=1) + '\n')
        print(json.dumps({k: round(v, 4) for k, v in P.items()}))
    elif a.mode == 'loro':
        t0 = time.time()
        seeds = list(range(a.seed, a.seed + a.ens))
        jobs = [(a.core, i, {**fitkw, 'seed': sd}, a.warm) for i in range(len(runs)) for sd in seeds]
        with Pool(min(a.jobs, len(jobs))) as pool:
            Ps = pool.map(_loro_job, jobs)
        res = []; tw = 0.0; nw = 0; per = np.zeros(3); te = 0.0; ne = 0
        for i, test in enumerate(runs):
            Pk = Ps[i * len(seeds):(i + 1) * len(seeds)]
            F = np.mean([predict(P, test) for P in Pk], axis=0); _, _, Y = arr(spec, test)
            np.save(out / f'loro__{test["file"][:-5]}.npy', F)
            (out / f'loro__{test["file"][:-5]}_params.json').write_text(json.dumps(Pk[0] if len(Pk) == 1 else Pk, indent=1))
            s = sc(F, Y, sig)
            m = emask(spec, test)
            te += s.mean(1)[m].sum(); ne += m.sum()
            res.append(s.mean()); tw += s.mean(1).sum(); nw += len(s); per += s.sum(0)
            print(f'  loro {test["file"]}: {s.mean():.3f} {np.round(s.mean(0), 3)}', flush=True)
        print(f'{a.core}{a.tag} LORO step-weighted {tw / nw:.4f} fold-mean {np.mean(res):.4f} per-obs '
              f'{np.round(per / nw, 3)} eval-steps {te / max(ne, 1):.3f} folds {np.round(res, 3)} '
              f'({time.time() - t0:.0f}s)', flush=True)
    elif a.mode == 'h200':
        t0 = time.time()
        train = [truncate(r, 200) for r in runs]
        P = gb_fit(core, spec, train, sig, z0=z0, **fitkw)
        tot = np.zeros(3); n = 0; te = 0.0; ne = 0
        for r in runs:
            if len(r['actions']) <= 200:
                continue
            F = predict(P, r); _, u, Y = arr(spec, r)
            np.save(out / f'h200__{r["file"][:-5]}.npy', F)
            s = sc(F, Y, sig)[200:]
            m = emask(spec, r)[200:]
            tot += s.sum(0); n += len(s); te += s.mean(1)[m].sum(); ne += m.sum()
            print(f'  h200 {r["file"]}: {s.mean():.3f} {np.round(s.mean(0), 3)}')
        print(f'{a.core}{a.tag} HORIZON200 all {tot.sum() / n / 3:.4f} per-obs {np.round(tot / n, 3)} eval-like '
              f'{te / max(ne, 1):.3f} ({time.time() - t0:.0f}s)', flush=True)
        (out / 'h200_params.json').write_text(json.dumps(P, indent=1))
    elif a.mode == 'mix':
        oof = ROOT / 'data' / SYS / 'oof'

        def load(name, r):
            if name == 'gb':
                return np.load(out / f'loro__{r["file"][:-5]}.npy')
            return np.load(oof / f'{name}_{r["file"][:-5]}.npy')

        mixes = [{'gb': 1}, {'gb': .75, 'gru': .25}, {'gb': .5, 'gru': .5}, {'gb': .25, 'gru': .75},
                 {'gb': .5, 'gru': .25, 'fm_et': .25}, {'gb': .5, 'gru': .375, 'fm_et': .125},
                 {'gb': .375, 'gru': .5, 'fm_et': .125}, {'gru': .75, 'fm_et': .25}, {'gru': 1}]
        for mix in mixes:
            tw = 0.0; nw = 0; per = np.zeros(3); folds = []
            for r in runs:
                _, _, Y = arr(spec, r)
                F = sum(w * load(k, r) for k, w in mix.items())
                s = sc(F, Y, sig)
                tw += s.mean(1).sum(); nw += len(s); per += s.sum(0); folds.append(s.mean())
            name = ' + '.join(f'{w:g} {k}' for k, w in mix.items())
            print(f'  LORO {name:36s} {tw / nw:.4f} per-obs {np.round(per / nw, 3)} folds {np.round(folds, 3)}')
    elif a.mode == 'long':
        from schedules import eval_like
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        P = json.loads(Path(a.params or str(out / 'fit_params.json')).read_text())
        ctr = list(spec['bounds'])
        resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
        rng = np.random.default_rng(0)
        fig, ax = plt.subplots(4, 1, figsize=(18, 13))
        for i in range(12):
            y0 = np.array([resets[i % len(resets)]['observation'][k] for k in OBS], float)
            acts = eval_like(spec, 4000, rng, kind=i % 4)
            u = np.array([[x[c] for c in ctr] for x in acts], float)
            F = simulate(core, P, y0, u)
            ok = np.all(np.isfinite(F))
            print(f'  kind {i % 4} ep {i}: finite={ok} min {np.round(F.min(0), 1)} max {np.round(F.max(0), 1)} '
                  f'mean {np.round(F.mean(0), 1)} last {np.round(F[-1], 1)}')
            if i < 4:
                for j in range(3):
                    ax[j].plot(F[:, j], lw=0.7, label=f'kind {i}')
                ax[3].plot(u[:, 0] / 20 + i * 1.2, lw=0.7)
        for j in range(3):
            ax[j].set_ylabel(OBS[j]); ax[j].legend(fontsize=7)
        ax[3].set_ylabel('staffing/20 (offset per kind)')
        plt.tight_layout(); plt.savefig(ROOT / 'data' / SYS / 'plots' / f'long_{a.core}{a.tag}.png', dpi=50)
    elif a.mode == 'plot':
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        P = json.loads(Path(a.params or str(out / 'fit_params.json')).read_text())
        fig, ax = plt.subplots(5, 3, figsize=(24, 18))
        for i, r in enumerate(runs):
            F = predict(P, r); _, u, Y = arr(spec, r)
            for j in range(3):
                ax[i, j].plot(Y[:, j], '.', ms=2, color='k')
                ax[i, j].plot(F[:, j], lw=1, color='r')
                if a.tag == '' and (out / f'loro__{r["file"][:-5]}.npy').exists():
                    ax[i, j].plot(np.load(out / f'loro__{r["file"][:-5]}.npy')[:, j], lw=0.8, color='b')
                ax[i, j].set_title(f'{r["file"][:-5]} {OBS[j]}', fontsize=8)
        plt.tight_layout(); plt.savefig(ROOT / 'data' / SYS / 'plots' / f'fit_{a.core}{a.tag}.png', dpi=45)


if __name__ == '__main__':
    main()
