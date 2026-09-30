"""Anchored fine-tune of existing GRU seeds (market): teach new regimes from new runs while pinning every other
regime to the seed's own original forecasts.

Loss = real-run smooth-L1 (runs weighted, new runs up-weighted by --wnew) + lam * smooth-L1 to the ORIGINAL seed's
forecasts on synthetic eval-like schedules that contain no rate-only segment (rate on while tax ~off). The v4 seeds'
behaviour outside the rate-only regime (where the public score liked them) should stay put; only rate-only
responses are learned from runs 005/006. Same normalization (v4 center/scale), same architecture -> drop-in seeds.

  python modeling/gru_ft.py --seed 0 --runs 12346 --tag ft6 [--epochs 300 --lr 1e-3 --lam 1.0 --wnew 3]
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
from schedules import eval_like  # noqa
import fmcore  # noqa
import grucore  # noqa
import torch  # noqa
import torch.nn as nn  # noqa
torch.set_num_threads(1)
from gru import Net, tensors, export  # noqa

SYS = 'market'
EX = ROOT / 'modeling' / 'gru_models' / 'extra'


def load_seed(seed):
    if seed < 5:
        return joblib.load(ROOT / 'submission' / SYS / 'model.joblib')['members'][0]['sds'][seed]
    return joblib.load(EX / f'{SYS}_v4_s{seed}.joblib')['sd']


def to_net(sd, n_in, n_obs, hidden=32):
    net = Net(n_in, n_obs, hidden)
    net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in sd.items()})
    return net


def no_rate_only(u, r_on=0.2, t_off=0.2):
    """Replace rate-only steps (rate > r_on of max while tax < t_off of max) by the zero action."""
    u = u.copy()
    m = (u[:, 0] > r_on) & (u[:, 1] < t_off)
    u[m] = 0.0
    return u


def anchors(spec, sd, center, scale, n, T, seed):
    obs, ctrls = list(spec['observables']), list(spec['bounds'])
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    rng = np.random.default_rng(1000 + seed)
    Y0, U, Yt = [], [], []
    for e in range(n):
        u = no_rate_only(fmcore.normalize_actions(eval_like(spec, T, rng, kind=e % 4), ctrls, spec['bounds']))
        init = resets[int(rng.integers(len(resets)))]['observation']
        y0n = (np.array([init[k] for k in obs]) - center) / scale
        Y0.append(y0n); U.append(u); Yt.append(grucore.run(sd, y0n, u))
    f = lambda a: torch.tensor(np.array(a), dtype=torch.float32)  # noqa
    return f(Y0), f(U), f(Yt)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True); p.add_argument('--runs', default='12346')
    p.add_argument('--tag', default='ft6'); p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--lam', type=float, default=1.0)
    p.add_argument('--wnew', type=float, default=3.0); p.add_argument('--nanchor', type=int, default=8)
    p.add_argument('--tanchor', type=int, default=1200)
    a = p.parse_args()
    spec = load_specs()[SYS]
    v4 = joblib.load(ROOT / 'submission' / SYS / 'model.joblib')
    center, scale = np.asarray(v4['center']), np.asarray(v4['scale'])
    runs = [r for r in load_runs(SYS, extend=False) if r['file'][2] in a.runs]
    w = [a.wnew if r['file'][:3] in ('005', '006') else 1.0 for r in runs]
    sd0 = load_seed(a.seed)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    net = to_net(sd0, len(spec['bounds']), len(spec['observables']))
    data = tensors(spec, runs, center, scale)
    if a.lam > 0:
        aY0, aU, aY = anchors(spec, sd0, center, scale, a.nanchor, a.tanchor, a.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    nreal = sum(wi * d[2].shape[1] for wi, d in zip(w, data))
    for ep in range(a.epochs):
        opt.zero_grad()
        loss = 0.0
        for wi, (y0, u, Y) in zip(w, data):
            P = net(y0 + 0.02 * torch.randn_like(y0), u)
            loss = loss + wi * nn.functional.smooth_l1_loss(P, Y, beta=0.1) * Y.shape[1]
        loss = loss / nreal
        if a.lam > 0:
            loss = loss + a.lam * nn.functional.smooth_l1_loss(net(aY0, aU), aY, beta=0.1)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if ep % 100 == 0:
            print(f'  ep {ep} loss {loss.item():.4f}', flush=True)
    EX.mkdir(parents=True, exist_ok=True)
    joblib.dump({'sd': export(net), 'runs': [r['file'] for r in runs], 'seed': a.seed, 'from': 'v4 seed',
                 'kw': vars(a)}, EX / f'{SYS}_{a.tag}_s{a.seed}.joblib')
    print(f'{SYS} {a.tag} seed {a.seed} done on {[r["file"] for r in runs]}', flush=True)
