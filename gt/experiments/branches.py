"""Branch tests: model families x training-data recipes, judged locally (no simulator calls).

Judge `horizon` (default): train on the first H steps of every run, forecast every run from reset and score
only steps t >= H. This copies our real situation - we train on <=800 steps from reset but the hidden
episodes run 4,000 steps - so it rewards models that extrapolate in time, not models that memorise the
startup transient. Judge `loro` is leave-one-run-out on full runs (what select.py has used so far).

Recipe = <runs>-<weighting>
  runs:      1234 = runs 001-004, 123 = without the max-disagreement sustain run 004, 12345 = + valid150
  weighting: eq    = every step equal (production recipe)
             evalw = off-distribution steps (not recovery / 65-105% pulse) weighted 0.3
             late  = the first 50 steps after reset (startup transient) weighted 0.3
             teach* = GRU only: pretrain on grey-box rollouts of synthetic eval-like schedules, then
                     fine-tune on the real runs (needs a grey-box member for the system); variants in TEACH

Members: gru (2 seeds, averaged), gb (grey-box core), fm_ridge / fm_hgb / fm_et (M1).
Predictions go to experiments/preds/<judge>/<system>/<member>__<recipe>__<run>.npy

  python experiments/branches.py hospital_queue --members gru,fm_et,fm_hgb --recipes 1234-eq,123-eq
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
from score import load_runs, proxy_sigma  # noqa
from data_audit import step_class  # noqa
import fmcore  # noqa
import fm as fmmod  # noqa
from xp import NP  # noqa

GB_SYSTEMS = {'epidemic', 'social_contagion', 'ad_auction', 'hospital_queue', 'wildlife', 'supply_chain', 'market'}
OFF_WEIGHT = 0.3
# synthetic-data (teacher) variants: n episodes, length T, joint = weight of synthetic data during fine-tuning
# (0 = pretrain then fine-tune on real only), ens = number of grey-box fits (seeds) used as teachers
TEACH = {'teach': dict(n=24, T=800, joint=0.0, ens=1),
         'teachL': dict(n=24, T=2000, joint=0.0, ens=1),      # long synthetic episodes (scored episodes are 4,000)
         'teachJ': dict(n=24, T=800, joint=0.25, ens=1),      # keep synthetic data in the fine-tuning loss
         'teachN': dict(n=64, T=800, joint=0.0, ens=1),       # more synthetic episodes
         'teachE': dict(n=24, T=800, joint=0.0, ens=3),       # teacher = 3 grey-box fits (diversity)
         'teachLJ': dict(n=24, T=2000, joint=0.25, ens=1)}


# ---- data ----------------------------------------------------------------------------------------------

def truncate(r, n):
    return {**r, 'actions': r['actions'][:n], 'observations': r['observations'][:n]}


def recipe_runs(runs, recipe):
    sel, weighting = recipe.split('-')
    keep = [r for r in runs if r['file'][2] in sel]
    return keep, weighting


def step_weights(spec, run, weighting):
    if weighting == 'late':
        return np.where(np.arange(len(run['actions'])) < 50, OFF_WEIGHT, 1.0)
    if weighting == 'late100':
        return np.where(np.arange(len(run['actions'])) < 100, 0.1, 1.0)
    if weighting == 'late200':
        return np.where(np.arange(len(run['actions'])) < 200, 0.1, 1.0)
    if weighting != 'evalw':
        return np.ones(len(run['actions']))
    return np.array([1.0 if step_class(spec, a) == 'eval' else OFF_WEIGHT for a in run['actions']])


def arrays(spec, run):
    obs, controls = list(spec['observables']), list(spec['bounds'])
    y0 = np.array([run['initial'][k] for k in obs], float)
    Y = np.array([[o[k] for k in obs] for o in run['observations']], float)
    return y0, controls, Y


def norm(spec, runs):
    obs = list(spec['observables'])
    v = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
    return v.mean(0), np.maximum(v.std(0), 1e-9)


# ---- M1 ------------------------------------------------------------------------------------------------

def fm_member(kind, spec, train, weights, center, scale):
    XS, YS = zip(*[fmmod.prep(spec, r, center, scale) for r in train])
    X, Y, W = np.vstack(XS), np.vstack(YS), np.concatenate(weights)
    make = fmmod.make_model(kind)
    if kind == 'et':
        models = [make().set_params(n_jobs=1).fit(X, Y, sample_weight=W)]
    else:
        models = [make().fit(X, Y[:, j], sample_weight=W) for j in range(Y.shape[1])]
    return lambda run: fmmod.predict_run(models, spec, run, center, scale)


# ---- GRU (batched, masked, weighted) ------------------------------------------------------------------

def gru_train(spec, seqs, center, scale, hidden=32, epochs=1500, lr=3e-3, wd=1e-4, seed=0, net=None):
    """seqs: list of (y0, u_norm, Y, w). Returns a torch Net."""
    import torch
    import torch.nn as nn
    from gru import Net
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    B, T = len(seqs), max(len(s[1]) for s in seqs)
    C, O = seqs[0][1].shape[1], len(center)
    U, Yt, M = np.zeros((B, T, C)), np.zeros((B, T, O)), np.zeros((B, T))
    Y0 = np.zeros((B, O))
    for i, (y0, u, Y, w) in enumerate(seqs):
        n = len(u)
        Y0[i] = (y0 - center) / scale; U[i, :n] = u; Yt[i, :n] = (Y - center) / scale; M[i, :n] = w
    Y0, U, Yt, M = (torch.tensor(a, dtype=torch.float32) for a in (Y0, U, Yt, M))
    net = net or Net(C, O, hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    msum = M.sum()
    for ep in range(epochs):
        opt.zero_grad()
        P = net(Y0 + 0.02 * torch.randn_like(Y0), U)
        l = torch.nn.functional.smooth_l1_loss(P, Yt, beta=0.1, reduction='none').mean(-1)
        loss = (l * M).sum() / msum
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
    return net


def gru_member(spec, train, weights, center, scale, seeds=(0, 1), teacher=None, epochs=1500, joint=0.0):
    import torch
    controls = list(spec['bounds'])
    seqs = []
    for r, w in zip(train, weights):
        y0, _, Y = arrays(spec, r)
        seqs.append((y0, fmcore.normalize_actions(r['actions'], controls, spec['bounds']), Y, w))
    nets = []
    for s in seeds:
        net = None
        if teacher is not None:
            net = gru_train(spec, teacher, center, scale, seed=s, epochs=epochs // 2)
        fine = seqs + [(y0, u, Y, joint * w) for y0, u, Y, w in teacher] if (teacher and joint > 0) else seqs
        nets.append(gru_train(spec, fine, center, scale, seed=s, net=net, epochs=epochs))

    def predict(run):
        y0, _, _ = arrays(spec, run)
        u = fmcore.normalize_actions(run['actions'], controls, spec['bounds'])
        y0n = torch.tensor((y0 - center) / scale, dtype=torch.float32)[None]
        ut = torch.tensor(u, dtype=torch.float32)[None]
        with torch.no_grad():
            P = np.mean([n(y0n, ut)[0].numpy() for n in nets], axis=0)
        return center + scale * P
    return predict


# ---- grey-box (weighted version of fitnp.fit) ---------------------------------------------------------

def gb_fit(core, spec, train, weights, sigma, starts=4, max_nfev=200, seed=0):
    from scipy.optimize import least_squares
    from fitnp import simulate, unpack, z_init
    data = []
    for r, w in zip(train, weights):
        y0, controls, Y = arrays(spec, r)
        u = np.array([[a[c] for c in controls] for a in r['actions']], float)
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

    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for s in range(starts):
        z = z_init(core) if s == 0 else np.clip(z_init(core) + rng.normal(0, 0.2, n), 1e-3, 1 - 1e-3)
        sol = least_squares(fun, z, jac=jac, bounds=(0.0, 1.0), loss='cauchy', max_nfev=max_nfev, x_scale='jac')
        m = -float(np.mean(1 / (1 + np.abs(fun(sol.x)))))
        if m < best[0]:
            best = (m, sol.x)
    return {k: float(v) for k, v in unpack(best[1], core).items()}


def gb_member(system, spec, train, weights, sigma, starts=4, seed=0, core_name=None, params=None):
    """Fit a grey-box (or, with params=dict, use given parameters) and return its forecaster."""
    from fitnp import simulate
    core = importlib.import_module(core_name or f'{system}_core')
    P = params if params is not None else gb_fit(core, spec, train, weights, sigma, starts=starts, seed=seed)
    controls = list(spec['bounds'])

    def predict(run):
        y0, _, _ = arrays(spec, run)
        return simulate(core, P, y0, np.array([[a[c] for c in controls] for a in run['actions']], float))
    predict.params = P
    predict.core = core
    return predict


def teacher_data(system, spec, gb_pred, n_eps=24, T=800, seed=0, offset=0):
    """Synthetic training episodes: grey-box rollouts of eval-like schedules from sampled reset observations."""
    from schedules import eval_like
    from fitnp import simulate
    rng = np.random.default_rng(seed)
    obs, controls = list(spec['observables']), list(spec['bounds'])
    resets = json.loads((ROOT / 'data' / system / 'resets.json').read_text())
    seqs = []
    for i in range(n_eps):
        y0 = np.array([resets[(i + offset) % len(resets)]['observation'][k] for k in obs], float)
        acts = eval_like(spec, T, rng, kind=i % 4)
        u_raw = np.array([[a[c] for c in controls] for a in acts], float)
        Y = simulate(gb_pred.core, gb_pred.params, y0, u_raw)
        if not np.all(np.isfinite(Y)):
            continue
        seqs.append((y0, fmcore.normalize_actions(acts, controls, spec['bounds']), Y, np.ones(T)))
    return seqs


# ---- driver --------------------------------------------------------------------------------------------

def splits(runs, judge, H):
    """Yields (train_runs, test_runs, score_from) pairs."""
    if judge == 'horizon':
        yield [truncate(r, H) for r in runs], [r for r in runs if len(r['actions']) > H], H
    else:
        for i, test in enumerate(runs):
            yield [r for j, r in enumerate(runs) if j != i], [test], 0


def run_branch(system, members, recipes, judge='horizon', H=200, seeds=(0, 1), starts=4, epochs=1500, fold=None,
               suffix='', core=None, teacher_params=None):
    """teacher_params: path to grey-box params json used as teacher instead of fitting one per fold; may contain
    {stem} (LORO: replaced by the held-out run's file stem) - e.g. an agent's per-fold fits."""
    spec = load_specs()[system]; all_runs = load_runs(system); obs = list(spec['observables'])
    sigma = proxy_sigma(system, obs)
    out = ROOT / 'experiments' / 'preds' / ((judge if judge != 'horizon' else f'horizon{H}') + suffix) / system
    out.mkdir(parents=True, exist_ok=True)
    for recipe in recipes:
        runs, weighting = recipe_runs(all_runs, recipe)
        if judge == 'horizon':
            test_all = [r for r in all_runs if len(r['actions']) > H]   # always score every run
        for i, (train, tests, _) in enumerate(splits(runs, judge, H)):
            if fold is not None and i != fold:
                continue
            if judge == 'horizon':
                tests = test_all
            weights = [step_weights(spec, r, weighting) for r in train]
            center, scale = norm(spec, train)
            fitted = {}
            for mem in members:
                if mem == 'gb' and system not in GB_SYSTEMS:
                    continue
                if weighting.startswith('teach') and mem != 'gru':
                    continue
                t0 = time.time()
                if mem.startswith('fm_'):
                    f = fm_member(mem[3:], spec, train, weights, center, scale)
                elif mem == 'gb':
                    f = gb_member(system, spec, train, weights, sigma, starts=starts, core_name=core)
                elif mem == 'gru':
                    teacher = None
                    cfg = TEACH.get(weighting)
                    if cfg:
                        if system not in GB_SYSTEMS:
                            continue
                        ones = [np.ones(len(r['actions'])) for r in train]
                        if teacher_params:
                            stem = tests[0]['file'][:-5] if judge != 'horizon' else ''
                            tp = json.loads(Path(teacher_params.format(stem=stem, stem3=stem[:3])).read_text())
                            tps = tp if isinstance(tp, list) else [tp]
                            gbps = [gb_member(system, spec, train, ones, sigma, core_name=core, params=q) for q in tps]
                        else:
                            gbps = [gb_member(system, spec, train, ones, sigma, starts=starts, seed=k, core_name=core)
                                    for k in range(cfg['ens'])]
                        teacher = []
                        for k, gbp in enumerate(gbps):
                            teacher += teacher_data(system, spec, gbp, n_eps=cfg['n'] // len(gbps), T=cfg['T'], seed=k,
                                                    offset=k * 7)
                    f = gru_member(spec, train, weights, center, scale, seeds=seeds, teacher=teacher, epochs=epochs,
                                   joint=cfg['joint'] if cfg else 0.0)
                fitted[mem] = f
                for test in tests:
                    np.save(out / f'{mem}__{recipe}__{test["file"][:-5]}.npy', f(test))
                print(f'{system} {judge} {recipe} {mem} done ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('system'); p.add_argument('--judge', default='horizon'); p.add_argument('--H', type=int, default=200)
    p.add_argument('--members', default='gru,gb,fm_ridge,fm_hgb,fm_et')
    p.add_argument('--recipes', default='1234-eq,123-eq')
    p.add_argument('--seeds', default='0,1'); p.add_argument('--starts', type=int, default=4)
    p.add_argument('--epochs', type=int, default=1500)
    p.add_argument('--fold', type=int, default=None); p.add_argument('--suffix', default='')
    p.add_argument('--core', default=None, help='grey-box core module (default <system>_core)')
    p.add_argument('--teacher-params', default=None, help='teacher params json, may contain {stem}')
    a = p.parse_args()
    run_branch(a.system, a.members.split(','), a.recipes.split(','), a.judge, a.H,
               tuple(int(s) for s in a.seeds.split(',')), a.starts, a.epochs, a.fold, a.suffix, a.core,
               a.teacher_params)
