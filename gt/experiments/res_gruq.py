"""Reservoir quality GRU variants (same net and optimiser settings as the live GRU5: hidden 32, 1000 epochs,
lr 0.005, wd 1e-4, live center/scale), trained per leave-one-run-out fold.

  --extra phys:<variant>   append physics covariates (simulated level/1000, outflow/20, inflow/15 from the fold's
                           physics fit experiments/preds/res/phys/<variant>__f<fold>.json, or __all.json for fold 0)
                           to the GRU inputs
  --qw W                   loss weight on quality (others 1); --qonly = loss on quality only
Output: experiments/preds/res/<tag>/f<fold>_s<seed>.joblib {'sd', 'preds', 'extra', ...}

  python experiments/res_gruq.py --fold 1 --seed 0 --tag q_phys --extra phys:capLiC
"""
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
import fmcore  # noqa
import torch  # noqa
import torch.nn as nn  # noqa
torch.set_num_threads(1)
from gru import Net, export  # noqa
import res_phys  # noqa

OBS = ['level', 'inflow', 'outflow', 'quality']


def covariates(p, run):
    A = res_phys.arrays(run)[0]
    P = res_phys.simulate(p, run['initial']['level'], A)
    return np.column_stack([P[:, 0] / 1000.0, P[:, 2] / 20.0, P[:, 1] / 15.0])


def inputs(spec, run, p):
    u = fmcore.normalize_actions(run['actions'], list(spec['bounds']), spec['bounds'])
    if p is not None:
        u = np.hstack([u, covariates(p, run)])
    return u


def train(spec, runs, center, scale, ps, lw, seed, hidden=32, epochs=1000, lr=0.005, wd=1e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    data = []
    for r in runs:
        u = inputs(spec, r, ps)
        y0 = (np.array([r['initial'][k] for k in OBS]) - center) / scale
        Y = (np.array([[o[k] for k in OBS] for o in r['observations']]) - center) / scale
        data.append((torch.tensor(y0, dtype=torch.float32)[None], torch.tensor(u, dtype=torch.float32)[None],
                     torch.tensor(Y, dtype=torch.float32)[None]))
    net = Net(data[0][1].shape[2], len(OBS), hidden)
    W = torch.tensor(lw, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        opt.zero_grad()
        loss = 0.0
        for y0, u, Y in data:
            P = net(y0 + 0.02 * torch.randn_like(y0), u)
            l = torch.nn.functional.smooth_l1_loss(P, Y, beta=0.1, reduction='none').mean((0, 1))
            loss = loss + (l * W).sum() / W.sum() * Y.shape[1]
        loss = loss / sum(d[2].shape[1] for d in data)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
    return net


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--tag', required=True); ap.add_argument('--extra', default='')
    ap.add_argument('--qw', type=float, default=1.0); ap.add_argument('--qonly', action='store_true')
    a = ap.parse_args()
    spec = load_specs()['reservoir']
    runs = load_runs('reservoir', extend=False)
    g = joblib.load(ROOT / 'modeling' / 'gru_models' / 'reservoir.joblib')
    center, scale = np.asarray(g['center']), np.asarray(g['scale'])
    ps = None
    if a.extra.startswith('phys:'):
        v = a.extra.split(':', 1)[1]
        f = res_phys.OUT / (f'{v}__all.json' if a.fold == 0 else f'{v}__f{a.fold}.json')
        ps = json.loads(f.read_text())
    lw = [0.0, 0.0, 0.0, 1.0] if a.qonly else [1.0, 1.0, 1.0, a.qw]
    train_runs = [r for r in runs if int(r['file'][:3]) != a.fold]
    t0 = time.time()
    net = train(spec, train_runs, center, scale, ps, lw, a.seed)
    preds = {}
    with torch.no_grad():
        for r in runs:
            u = torch.tensor(inputs(spec, r, ps), dtype=torch.float32)[None]
            y0 = torch.tensor((np.array([r['initial'][k] for k in OBS]) - center) / scale, dtype=torch.float32)[None]
            preds[r['file'][:-5]] = center + scale * net(y0, u)[0].numpy()
    out = ROOT / 'experiments' / 'preds' / 'res' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({'sd': export(net), 'preds': preds, 'train': [r['file'] for r in train_runs], 'seed': a.seed,
                 'extra': a.extra, 'phys': ps, 'lw': lw, 'center': center, 'scale': scale},
                out / f'f{a.fold}_s{a.seed}.joblib', compress=3)
    print(f'{a.tag} fold {a.fold} seed {a.seed} done in {time.time() - t0:.0f}s', flush=True)
