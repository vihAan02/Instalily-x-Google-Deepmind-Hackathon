"""Market grey-box evaluation (local only, no simulator calls).

  python experiments/mk_gb_eval.py insample --core market_core_v1            # fit all runs, per-run in-sample score
  python experiments/mk_gb_eval.py loro --core market_core_v1 [--jobs 3]     # leave-one-run-out
  python experiments/mk_gb_eval.py horizon --core market_core_v1 --recipe 1235  # train t<200, score t>=200 (runs 1-4)
  python experiments/mk_gb_eval.py mix --core market_core_v1                 # score gb / GRU / 50-50 mixes

Scores use the calibrated sigma (proxy std x modeling/sigma_scale.json), same as judge.py / fitnp --calsig.
Predictions: data/market/oof/<tag>_<run>.npy (loro), experiments/preds/horizon200/market/<tag>__<recipe>__<run>.npy.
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
import fitnp  # noqa
from data_audit import step_class  # noqa

SYSTEM = 'market'
OBS = ['price', 'volume', 'depth']
VERBOSE = '-v' in sys.argv
if VERBOSE:
    sys.argv.remove('-v')


def sig():
    s = fitnp.cal_sigma(SYSTEM, OBS, True)
    return s, np.array([s[o] for o in OBS])


def truth(r):
    return np.array([[o[k] for k in OBS] for o in r['observations']], float)


def sc(P, Y, sg, start=0):
    s = 1 / (1 + np.abs(P - Y) / sg)
    return s[start:].mean(), s[start:].mean(0)


def emask(r):
    spec = load_specs()[SYSTEM]
    return np.array([step_class(spec, a) == 'eval' for a in r['actions']])


def warm(core, path):
    if path and Path(path).exists():
        return fitnp.z_init(core, json.loads(Path(path).read_text()))
    return None


def batch_score(core, Z, data, sg):
    """Z: n x K in [0,1] -> mean metric per column (step-weighted over all training runs)."""
    P = fitnp.unpack(Z, core)
    tot = np.zeros(Z.shape[1]); n = 0
    for y0, u, Y in data:
        F = fitnp.simulate(core, P, y0, u)
        s = 1 / (1 + np.abs(F - Y[:, :, None]) / sg[None, :, None])
        s = np.where(np.isfinite(s), s, 0.0)
        tot += s.sum((0, 1)); n += Y.size
    return tot / n


def es_fit(core, data, sg, z0, iters=120, pop=256, seed=0, sigma0=0.2, log=None):
    """Diagonal CEM/ES on the true metric, vectorised over the population (one simulate pass per generation)."""
    rng = np.random.default_rng(seed)
    n = len(z0); mu, sd = z0.copy(), np.full(n, sigma0)
    best = (-1.0, z0)
    elite = max(pop // 5, 4)
    for it in range(iters):
        Z = np.clip(mu[:, None] + sd[:, None] * rng.standard_normal((n, pop)), 1e-3, 1 - 1e-3)
        Z[:, 0] = mu if it else z0
        f = batch_score(core, Z, data, sg)
        idx = np.argsort(-f)[:elite]
        if f[idx[0]] > best[0]:
            best = (float(f[idx[0]]), Z[:, idx[0]].copy())
        mu = 0.5 * mu + 0.5 * Z[:, idx].mean(1)
        sd = np.maximum(0.85 * sd + 0.15 * Z[:, idx].std(1), 0.003)
        if log and it % 20 == 0:
            log(f'   es it {it}: best {best[0]:.4f} mean-sd {sd.mean():.3f}')
    return best


def fit_job(args):
    core_name, train_idx, H, starts, nfev, seed, warm_path = args[:7]
    es_iters = args[7] if len(args) > 7 else 0
    core = importlib.import_module(core_name)
    spec = load_specs()[SYSTEM]; runs = load_runs(SYSTEM)
    train = [runs[i] for i in train_idx]
    if H:
        train = [{**r, 'actions': r['actions'][:H], 'observations': r['observations'][:H]} for r in train]
    sigma, sg = sig()
    log = print if VERBOSE else (lambda *a: None)
    z0 = warm(core, warm_path)
    if es_iters:
        data = fitnp.prep(spec, train)
        zs = z0 if z0 is not None else fitnp.z_init(core)
        cands = []
        for k in range(max(starts, 1)):
            zk = zs if k == 0 else np.clip(zs + np.random.default_rng(seed * 100 + k).normal(0, 0.25, len(zs)), 1e-3, 1 - 1e-3)
            f, z = es_fit(core, data, sg, zk, iters=es_iters, seed=seed * 100 + k, log=log)
            log(f'  es restart {k}: {f:.4f}')
            cands.append((f, z))
        z0 = max(cands, key=lambda c: c[0])[1]
        if nfev == 0:
            return {k: float(v) for k, v in fitnp.unpack(z0, core).items()}
        starts = 1
    P = fitnp.fit(core, spec, train, sigma, starts=starts, seed=seed, max_nfev=nfev, log=log, z0=z0)
    if es_iters:   # keep the ES solution if the least-squares polish lowered the true metric
        data = fitnp.prep(spec, train)
        zp = np.array([(P[k] - lo) / (hi - lo) for k, (lo, hi, _) in core.PARAMS.items()])
        f = batch_score(core, np.stack([z0, zp], 1), data, sg)
        log(f'  es {f[0]:.4f} vs polished {f[1]:.4f}')
        if f[0] > f[1]:
            P = {k: float(v) for k, v in fitnp.unpack(z0, core).items()}
    return P


def predict(core, P, r):
    spec = load_specs()[SYSTEM]
    return fitnp.forecast(core, P, spec, r)


def train_score(core, P, train, H):
    _, sg = sig(); tot, n = 0.0, 0
    for r in train:
        Y = truth(r)[:H or None]
        F = predict(core, P, r)[:len(Y)]
        s_ = 1 / (1 + np.abs(F - Y) / sg)
        tot += np.nansum(s_); n += s_.size
    return tot / n


def ens_predict(core, Pk, train, H, r, keep=0):
    if keep and keep < len(Pk):
        scores = [train_score(core, P, train, H) for P in Pk]
        Pk = [Pk[i] for i in np.argsort(scores)[::-1][:keep]]
    return np.mean([predict(core, P, r) for P in Pk], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('--core', default='market_core')
    ap.add_argument('--starts', type=int, default=3); ap.add_argument('--nfev', type=int, default=150)
    ap.add_argument('--jobs', type=int, default=3); ap.add_argument('--recipe', default='1235')
    ap.add_argument('--H', type=int, default=200); ap.add_argument('--tag', default=None)
    ap.add_argument('--warm', default=None, help='params json to start from')
    ap.add_argument('--save', default=None, help='insample: write fitted params json here')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ens', type=int, default=1, help='independent fits (seeds) per training set')
    ap.add_argument('--keep', type=int, default=0, help='average the best `keep` fits by training score (0 = all)')
    ap.add_argument('--es', type=int, default=0, help='ES generations per restart before LSQ polish (0 = LSQ only)')
    a = ap.parse_args()
    runs = load_runs(SYSTEM); _, sg = sig()
    core = importlib.import_module(a.core)
    tag = a.tag or a.core.replace('market_core', 'gbmk')
    t0 = time.time()
    if a.mode == 'insample':
        P = fit_job((a.core, list(range(len(runs))), 0, a.starts, a.nfev, a.seed, a.warm, a.es))
        tot = []
        for r in runs:
            s, per = sc(predict(core, P, r), truth(r), sg); tot.append(s)
            print(f'  {r["file"]:28s} {s:.3f} {np.round(per, 3)}')
        print(f'{a.core} insample mean {np.mean(tot):.3f} ({time.time()-t0:.0f}s)')
        out = a.save or str(ROOT / 'data' / SYSTEM / 'oof' / f'{tag}_insample_params.json')
        Path(out).write_text(json.dumps(P, indent=1) + '\n')
        print('params ->', out)
    elif a.mode == 'loro':
        seeds = range(a.seed, a.seed + a.ens)
        jobs = [(a.core, [j for j in range(len(runs)) if j != i], 0, a.starts, a.nfev, sd, a.warm, a.es)
                for i in range(len(runs)) for sd in seeds]
        with Pool(a.jobs) as pool:
            Ps = pool.map(fit_job, jobs)
        tot = []; es, en = 0.0, 0
        for i, r in enumerate(runs):
            Pk = Ps[i * a.ens:(i + 1) * a.ens]
            F = ens_predict(core, Pk, [runs[j] for j in range(len(runs)) if j != i], 0, r, a.keep)
            np.save(ROOT / 'data' / SYSTEM / 'oof' / f'{tag}_{r["file"][:-5]}.npy', F)
            (ROOT / 'data' / SYSTEM / 'oof' / f'{tag}_{r["file"][:-5]}_params.json').write_text(json.dumps(Pk, indent=1))
            s_, per = sc(F, truth(r), sg); tot.append(s_)
            m = emask(r); st = (1 / (1 + np.abs(F - truth(r)) / sg)).mean(1)
            es += st[m].sum(); en += m.sum()
            print(f'  fold {r["file"]:28s} {s_:.3f} {np.round(per, 3)}  eval-steps {st[m].mean() if m.any() else float("nan"):.3f}')
        print(f'{a.core} LORO mean {np.mean(tot):.3f} eval-steps {es/en:.3f} ({time.time()-t0:.0f}s)')
    elif a.mode == 'horizon':
        idx = [i for i, r in enumerate(runs) if r['file'][2] in a.recipe]
        jobs = [(a.core, idx, a.H, a.starts, a.nfev, sd, a.warm, a.es) for sd in range(a.seed, a.seed + a.ens)]
        if a.ens > 1:
            with Pool(min(a.jobs, a.ens)) as pool:
                Pk = pool.map(fit_job, jobs)
        else:
            Pk = [fit_job(jobs[0])]
        out = ROOT / 'experiments' / 'preds' / f'horizon{a.H}' / SYSTEM; out.mkdir(parents=True, exist_ok=True)
        tot, n = 0.0, 0; es, en = 0.0, 0
        for r in runs:
            if len(r['actions']) <= a.H:
                continue
            F = ens_predict(core, Pk, [runs[i] for i in idx], a.H, r, a.keep)
            np.save(out / f'{tag}__{a.recipe}-eq__{r["file"][:-5]}.npy', F)
            s_ = (1 / (1 + np.abs(F - truth(r)) / sg)).mean(1)[a.H:]
            m = emask(r)[a.H:]; es += s_[m].sum(); en += m.sum()
            tot += s_.sum(); n += len(s_)
            print(f'  {r["file"]:28s} t>={a.H}: {s_.mean():.3f} {np.round(sc(F, truth(r), sg, a.H)[1], 3)}')
        print(f'{a.core} horizon{a.H} recipe {a.recipe}: {tot/n:.3f} eval-steps {es/en:.3f} ({time.time()-t0:.0f}s)')
    elif a.mode == 'mix':
        for name, pref in (('gb', tag), ('gru', 'gru')):
            pass
        rows = {}
        for w in (1.0, 0.75, 0.5, 0.25, 0.0):
            tot = []; pers = []
            for r in runs:
                G = np.load(ROOT / 'data' / SYSTEM / 'oof' / f'{tag}_{r["file"][:-5]}.npy')
                N = np.load(ROOT / 'data' / SYSTEM / 'oof' / f'gru_{r["file"][:-5]}.npy')
                s, per = sc(w * G + (1 - w) * N, truth(r), sg); tot.append(s); pers.append(per)
            rows[w] = (np.mean(tot), np.round(tot, 3), np.round(np.mean(pers, 0), 3))
            print(f'  LORO {w:.2f} gb + {1-w:.2f} GRU: {np.mean(tot):.3f} folds {np.round(tot, 3)} per-obs {np.round(np.mean(pers, 0), 3)}')
        # per-observable best splice
        d = ROOT / 'experiments' / 'preds' / f'horizon{a.H}' / SYSTEM
        for rec in ('1235', '1234', '12345', '123'):
            if not (d / f'{tag}__{rec}-eq__001_probe.npy').exists() or not (d / f'gru__{rec}-eq__001_probe.npy').exists():
                continue
            for w in (1.0, 0.5, 0.0):
                tot, n = 0.0, 0
                for r in runs:
                    if len(r['actions']) <= a.H:
                        continue
                    G = np.load(d / f'{tag}__{rec}-eq__{r["file"][:-5]}.npy'); N = np.load(d / f'gru__{rec}-eq__{r["file"][:-5]}.npy')
                    s = (1 / (1 + np.abs(w * G + (1 - w) * N - truth(r)) / sg)).mean(1)[a.H:]
                    tot += s.sum(); n += len(s)
                print(f'  horizon{a.H} {rec}: {w:.2f} gb + {1-w:.2f} GRU: {tot/n:.3f}')


if __name__ == '__main__':
    main()
