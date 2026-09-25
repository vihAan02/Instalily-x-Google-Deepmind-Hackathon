"""M2: GRU state-space model trained on full trajectories from reset (PyTorch), numpy export.

  python modeling/gru.py cv <system> [--hidden 32 --epochs 1500]
  python modeling/gru.py build <system>
"""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings('ignore')
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'modeling'))
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma, score  # noqa
import fmcore  # noqa


class Net(nn.Module):
    def __init__(self, n_in, n_obs, hidden):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_obs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.cell = nn.GRUCell(n_in, hidden)
        self.out = nn.Linear(hidden, n_obs)

    def forward(self, y0, u):
        # y0: B x O, u: B x T x C
        h = self.enc(y0)
        outs = []
        for t in range(u.shape[1]):
            h = self.cell(u[:, t], h)
            outs.append(self.out(h))
        return torch.stack(outs, 1)


def tensors(spec, runs, center, scale):
    controls, obs = list(spec['bounds']), list(spec['observables'])
    data = []
    for r in runs:
        u = fmcore.normalize_actions(r['actions'], controls, spec['bounds'])
        y0 = (np.array([r['initial'][k] for k in obs]) - center) / scale
        Y = (np.array([[o[k] for k in obs] for o in r['observations']]) - center) / scale
        data.append((torch.tensor(y0, dtype=torch.float32)[None], torch.tensor(u, dtype=torch.float32)[None],
                     torch.tensor(Y, dtype=torch.float32)[None]))
    return data


def train(spec, runs, center, scale, hidden=32, epochs=1500, lr=3e-3, wd=1e-4, seed=0, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    data = tensors(spec, runs, center, scale)
    net = Net(len(spec['bounds']), len(spec['observables']), hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        opt.zero_grad()
        loss = 0.0
        for y0, u, Y in data:
            # small noise on the initial observation mimics its measurement noise
            P = net(y0 + 0.02 * torch.randn_like(y0), u)
            loss = loss + torch.nn.functional.smooth_l1_loss(P, Y, beta=0.1) * Y.shape[1]
        loss = loss / sum(d[2].shape[1] for d in data)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if log and ep % 300 == 0:
            log(f'  ep {ep} loss {loss.item():.4f}')
    return net


def forecast(net, spec, run, center, scale):
    (y0, u, _), = tensors(spec, [run], center, scale)
    with torch.no_grad():
        P = net(y0, u)[0].numpy()
    return center + scale * P


def norm_stats(spec, runs):
    obs = list(spec['observables'])
    allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
    return allv.mean(0), np.maximum(allv.std(0), 1e-9)


def cv(system, **kw):
    spec = load_specs()[system]; runs = load_runs(system); obs = list(spec['observables'])
    sigma = proxy_sigma(system, obs); center, scale = norm_stats(spec, runs)
    res = []
    for i, test in enumerate(runs):
        t0 = time.time()
        net = train(spec, [r for j, r in enumerate(runs) if j != i], center, scale, **kw)
        Y = np.array([[o[k] for k in obs] for o in test['observations']])
        P = forecast(net, spec, test, center, scale)
        s = score(P, Y, sigma)[0]
        res.append(s)
        oof = ROOT / 'data' / system / 'oof'; oof.mkdir(exist_ok=True)
        np.save(oof / f'gru_{test["file"].replace(".json", "")}.npy', P)
        print(f'{system} fold {test["file"]}: {s:.3f} ({time.time()-t0:.0f}s)', flush=True)
    print(f'{system} GRU CV mean {np.mean(res):.3f} {kw}', flush=True)
    return float(np.mean(res))


def export(net):
    sd = {k: v.detach().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    return sd


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode'); p.add_argument('system')
    p.add_argument('--hidden', type=int, default=32); p.add_argument('--epochs', type=int, default=1500)
    p.add_argument('--lr', type=float, default=3e-3); p.add_argument('--wd', type=float, default=1e-4)
    a = p.parse_args()
    kw = dict(hidden=a.hidden, epochs=a.epochs, lr=a.lr, wd=a.wd)
    if a.mode == 'cv':
        cv(a.system, **kw)


def build(system, seeds=(0, 1), **kw):
    """Train GRUs on all runs (several seeds) and save state dicts to modeling/gru_models/<system>.joblib."""
    import joblib
    spec = load_specs()[system]; runs = load_runs(system)
    center, scale = norm_stats(spec, runs)
    sds = []
    for sd_seed in seeds:
        net = train(spec, runs, center, scale, seed=sd_seed, **kw)
        sds.append(export(net))
    out = ROOT / 'modeling' / 'gru_models'; out.mkdir(exist_ok=True)
    joblib.dump({'sds': sds, 'center': center, 'scale': scale, 'kw': kw, 'trained_on': [r['file'] for r in runs]},
                out / f'{system}.joblib')
    print('saved', out / f'{system}.joblib', flush=True)


if __name__ == '__main__' and a.mode == 'build':
    build(a.system, **kw)


def add_seeds(system, seeds, **kw):
    """Train extra seeds on the same runs/normalization and append them to modeling/gru_models/<system>.joblib."""
    import joblib
    path = ROOT / 'modeling' / 'gru_models' / f'{system}.joblib'
    g = joblib.load(path)
    spec = load_specs()[system]; runs = load_runs(system)
    assert g['trained_on'] == [r['file'] for r in runs], 'runs changed; rebuild instead'
    center, scale = np.asarray(g['center']), np.asarray(g['scale'])
    for sd_seed in seeds:
        net = train(spec, runs, center, scale, seed=sd_seed, **kw)
        g = joblib.load(path)  # reload in case of concurrent edits
        g['sds'].append(export(net))
        joblib.dump(g, path)
        print(f'{system}: seed {sd_seed} added -> {len(g["sds"])} seeds', flush=True)


if __name__ == '__main__' and a.mode == 'addseeds':
    import joblib as _jl
    _have = len(_jl.load(ROOT / 'modeling' / 'gru_models' / f'{a.system}.joblib')['sds'])
    add_seeds(a.system, tuple(range(_have, 5)), **kw)
