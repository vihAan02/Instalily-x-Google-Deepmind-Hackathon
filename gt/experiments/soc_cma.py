"""Global fit of a social_contagion grey-box core with CMA-ES on the metric itself (local only, no simulator calls).

  python experiments/soc_cma.py --core social_contagion_core_v5 [--gens 400] [--pop 32] [--seeds 11]
        [--fix name=value,...] [--hold 003] [--polish 300] [--save params.json] [--tag name]

The whole population is simulated in one numpy batch (soc_gb_eval.simulate_batch), so a generation costs about one
simulation. The objective is minus the step-weighted mean of 1/(1+|err|/sigma) over the training runs (calibrated
sigma), i.e. the scoring metric, plus the core's soft priors (weight --prior_w, as in soc_gb_eval). Each seed is an
independent CMA-ES run from a random point of the unit box; the best is optionally polished with least_squares.
--hold 003 leaves that run out of training and reports it as a holdout.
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
from fitnp import unpack, z_init  # noqa


class Obj:
    def __init__(self, core, train, prior_w=1.0, late=0):
        self.core = core
        self.data = [E.arr(r) for r in train]
        self.y0s = [d[0] for d in self.data]; self.us = [d[1] for d in self.data]
        self.w = [np.where(np.arange(len(d[1])) < late, 0.1, 1.0) for d in self.data]
        self.wsum = sum(w.sum() for w in self.w)
        names = list(core.PARAMS)
        pri = getattr(core, 'PRIORS', {})
        self.pidx = [(names.index(k), c, wd, kind) for k, (c, wd, kind) in pri.items() if k in names]
        self.names, self.prior_w = names, prior_w

    def __call__(self, Z):
        """Z: n x K in the unit box -> K objective values (lower is better)."""
        P = unpack(Z, self.core)
        preds = E.simulate_batch(self.core, P, self.y0s, self.us)
        tot = np.zeros(Z.shape[1])
        for (y0, u, Y), w, pred in zip(self.data, self.w, preds):
            s = 1.0 / (1.0 + np.abs(pred - Y[:, :, None]) / E.SIG[None, :, None])
            s = np.where(np.isfinite(s), s, 0.0)
            tot += (s.mean(1) * w[:, None]).sum(0)
        f = -tot / self.wsum
        pen = np.zeros(Z.shape[1])
        for i, c, wd, kind in self.pidx:
            v = P[self.names[i]]
            d = (np.log(np.maximum(v, 1e-12)) - np.log(c)) / wd if kind == 'log' else (v - c) / wd
            pen += 0.5 * d ** 2
        # priors enter at a small weight relative to the metric (the metric is O(1), penalties O(1) per param)
        return f + self.prior_w * 1e-3 * pen


def cma(obj, n, seed, gens, pop, x0=None, sigma0=0.25):
    rng = np.random.default_rng(seed)
    mean = rng.uniform(0.05, 0.95, n) if x0 is None else x0.copy()
    sigma = sigma0
    mu = pop // 2
    wts = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); wts /= wts.sum()
    mueff = 1.0 / (wts ** 2).sum()
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    pc = np.zeros(n); ps = np.zeros(n); C = np.eye(n); B = np.eye(n); D = np.ones(n)
    best = (np.inf, mean.copy())
    for g in range(gens):
        if g % 5 == 0:
            C = np.triu(C) + np.triu(C, 1).T
            ev, B = np.linalg.eigh(C); D = np.sqrt(np.maximum(ev, 1e-20))
        zs = rng.standard_normal((pop, n))
        ys = zs @ (B * D).T
        xs = mean + sigma * ys
        xc = np.clip(xs, 0.0, 1.0)
        f = obj(xc.T)
        f = f + 1e-2 * ((xs - xc) ** 2).sum(1)          # boundary penalty: keep the mean inside the box
        order = np.argsort(f)
        if f[order[0]] < best[0]:
            best = (f[order[0]], xc[order[0]].copy())
        ysel = ys[order[:mu]]
        old = mean
        mean = mean + sigma * (wts @ ysel)
        yw = (mean - old) / sigma
        Cinvsqrt = (B / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (Cinvsqrt @ yw)
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C) + cmu * (ysel.T * wts) @ ysel
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        sigma = min(sigma, 0.5)
        if sigma * D.max() < 1e-5:
            break
    return best


def job(args):
    core_name, fixed, train_files, seed, kw = args
    core = E.fixed_core(importlib.import_module(core_name), fixed)
    runs = load_runs(E.SYS)
    train = [r for r in runs if r['file'] in train_files]
    obj = Obj(core, train, kw['prior_w'], kw['late'])
    n = len(core.PARAMS)
    t0 = time.time()
    x0 = None
    if kw.get('warm'):
        x0 = z_init(core, json.loads(Path(kw['warm']).read_text()))
    f, z = cma(obj, n, seed, kw['gens'], kw['pop'], x0=x0 if seed == 0 else None,
               sigma0=kw['sigma0'] if (x0 is None or seed != 0) else 0.1)
    P = {k: float(v) for k, v in unpack(z, core).items()}
    return seed, -f, {**P, **fixed}, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--core', required=True); ap.add_argument('--fix', default='')
    ap.add_argument('--gens', type=int, default=400); ap.add_argument('--pop', type=int, default=32)
    ap.add_argument('--seeds', type=int, default=11); ap.add_argument('--jobs', type=int, default=11)
    ap.add_argument('--prior_w', type=float, default=1.0); ap.add_argument('--late', type=int, default=0)
    ap.add_argument('--sigma0', type=float, default=0.3); ap.add_argument('--warm', default=None)
    ap.add_argument('--hold', default=''); ap.add_argument('--save', default=None); ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    fixed = {k: float(v) for k, v in (x.split('=') for x in a.fix.split(',') if x)}
    runs = load_runs(E.SYS)
    hold = [x for x in a.hold.split(',') if x]
    train_files = [r['file'] for r in runs if r['file'][:3] not in hold]
    kw = dict(gens=a.gens, pop=a.pop, prior_w=a.prior_w, late=a.late, sigma0=a.sigma0, warm=a.warm)
    t0 = time.time()
    with Pool(min(a.jobs, a.seeds)) as pool:
        res = pool.map(job, [(a.core, fixed, train_files, s, kw) for s in range(a.seeds)], chunksize=1)
    res.sort(key=lambda r: -r[1])
    core = E.fixed_core(importlib.import_module(a.core), fixed)
    tag = a.tag or (a.core + ('_hold' + a.hold if a.hold else ''))
    out = ROOT / 'experiments' / 'preds' / 'soc_cma' / tag; out.mkdir(parents=True, exist_ok=True)
    print(f'{tag}: {a.seeds} CMA-ES runs x {a.gens} gens x pop {a.pop} in {time.time() - t0:.0f}s; '
          f'train objective per seed {np.round([r[1] for r in res], 3)}')
    for rank, (seed, fval, P, dt) in enumerate(res[:3]):
        line, tr, ho = [], [], []
        for r in runs:
            F = E.predict(core, P, r); s = E.sc(F, E.arr(r)[2]).mean()
            (ho if r['file'][:3] in hold else tr).append(s)
            line.append(f'{r["file"][:3]}{"*" if r["file"][:3] in hold else ""} {s:.3f}')
            if rank == 0:
                np.save(out / f'pred__{r["file"][:-5]}.npy', F)
        print(f'  #{rank} seed {seed}: train mean {np.mean(tr):.3f}' + (f'  HOLDOUT {np.mean(ho):.3f}' if ho else '')
              + f'  [{", ".join(line)}]')
    (out / 'params.json').write_text(json.dumps(res[0][2], indent=1))
    (out / 'all_params.json').write_text(json.dumps([{'seed': s, 'obj': f, 'P': P} for s, f, P, _ in res], indent=1))
    if a.save:
        Path(a.save).write_text(json.dumps(res[0][2], indent=1) + '\n'); print('  wrote', a.save)


if __name__ == '__main__':
    main()
