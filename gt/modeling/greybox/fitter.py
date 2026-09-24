"""Generic grey-box fitter: simulate a *_core model in torch from each run's initial observation and fit
bounded parameters by Adam on a robust multi-step loss. Leave-one-run-out CV and export.

  python modeling/greybox/fitter.py cv epidemic [--iters 1500 --restarts 4]
"""
import argparse, importlib, json, sys, time, warnings
from pathlib import Path
import numpy as np
import torch

warnings.filterwarnings('ignore')
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
for p in ('tools', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma, score  # noqa
from xp import NP  # noqa
from xp_torch import torch_ns  # noqa

TH = torch_ns()


def to_phys(theta, core):
    P = {}
    for i, (k, (lo, hi, _)) in enumerate(core.PARAMS.items()):
        P[k] = lo + (hi - lo) * torch.sigmoid(theta[i])
    return P


def from_phys(values, core):
    out = []
    for k, (lo, hi, init) in core.PARAMS.items():
        v = values.get(k, init)
        z = min(max((v - lo) / (hi - lo), 1e-4), 1 - 1e-4)
        out.append(np.log(z / (1 - z)))
    return torch.tensor(out, dtype=torch.float64)


def run_arrays(spec, r):
    controls, obs = list(spec['bounds']), list(spec['observables'])
    u = torch.tensor([[a[c] for c in controls] for a in r['actions']], dtype=torch.float64)
    Y = torch.tensor([[o[k] for k in obs] for o in r['observations']], dtype=torch.float64)
    y0 = torch.tensor([r['initial'][k] for k in obs], dtype=torch.float64)
    return y0, u, Y


def simulate(core, P, y0, u, xp):
    x = core.init_state(y0, P, xp)
    outs = []
    for t in range(u.shape[0]):
        x, y = core.step(x, u[t], P, xp)
        outs.append(xp.stack(y))
    return xp.stack(outs)


def fit(core, spec, runs, sigma, iters=1500, restarts=4, lr=0.05, seed=0, log=print):
    data = [run_arrays(spec, r) for r in runs]
    sig = torch.tensor([sigma[k] for k in spec['observables']], dtype=torch.float64)
    best = (np.inf, None)
    rng = np.random.default_rng(seed)
    for rs in range(restarts):
        theta = from_phys({}, core)
        if rs > 0:
            theta = theta + torch.tensor(rng.normal(0, 1.0, len(theta)))
        theta.requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        for it in range(iters):
            opt.zero_grad()
            P = to_phys(theta, core)
            loss = 0.0; n = 0
            for y0, u, Y in data:
                pred = simulate(core, P, y0, u, TH)
                e = torch.abs(pred - Y) / sig
                loss = loss + (e / (1 + e)).sum()   # the competition metric (1 - score)
                n += Y.numel()
            loss = loss / n
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([theta], 5.0)
            opt.step(); sched.step()
        final = loss.item() if torch.isfinite(loss) else np.inf
        log(f'   restart {rs}: 1-score {final:.4f}')
        if final < best[0]:
            best = (final, theta.detach().clone())
    P = {k: float(v) for k, v in to_phys(best[1], core).items()}
    return P


def forecast(core, P, spec, r):
    obs = list(spec['observables'])
    controls = list(spec['bounds'])
    u = np.array([[a[c] for c in controls] for a in r['actions']], dtype=float)
    y0 = np.array([r['initial'][k] for k in obs], dtype=float)
    return simulate(core, P, y0, u, NP)


def cv(system, **kw):
    core = importlib.import_module(f'{system}_core')
    spec = load_specs()[system]; runs = load_runs(system); obs = list(spec['observables'])
    sigma = proxy_sigma(system, obs)
    res = []
    for i, test in enumerate(runs):
        t0 = time.time()
        P = fit(core, spec, [r for j, r in enumerate(runs) if j != i], sigma, **kw)
        Y = np.array([[o[k] for k in obs] for o in test['observations']])
        s, per = score(forecast(core, P, spec, test), Y, sigma)
        res.append(s)
        print(f'{system} fold {test["file"]}: {s:.3f} {per} ({time.time()-t0:.0f}s)', flush=True)
    print(f'{system} greybox CV mean {np.mean(res):.3f}', flush=True)


def build_params(system, **kw):
    core = importlib.import_module(f'{system}_core')
    spec = load_specs()[system]; runs = load_runs(system)
    P = fit(core, spec, runs, proxy_sigma(system, list(spec['observables'])), **kw)
    out = ROOT / 'modeling' / 'greybox' / f'{system}_params.json'
    out.write_text(json.dumps(P, indent=1))
    print('wrote', out)
    return P


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode'); p.add_argument('system')
    p.add_argument('--iters', type=int, default=1500); p.add_argument('--restarts', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.05)
    a = p.parse_args()
    kw = dict(iters=a.iters, restarts=a.restarts, lr=a.lr)
    cv(a.system, **kw) if a.mode == 'cv' else build_params(a.system, **kw)
