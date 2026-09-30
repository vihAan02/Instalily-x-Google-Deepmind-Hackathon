"""Market teacher-GRU: synthesise training data from the grey-box over the *disclosed* episode distribution, pretrain
a GRU on it, then fine-tune on the real runs. This is the recipe that won epidemic; for market only a 75%-grey-box
*mix* was ever scored publicly (v13b, -0.048), never the teacher-GRU on its own.

Why synthesis is the only lever left: market has 0 simulator steps, so no new trajectories exist. What we can add is
coverage - the grey-box generalises to unseen resets and long holds (s14 holdout price 0.63 vs v4's 0.25) but fits the
runs poorly (in-sample 0.80 vs 0.97), while the GRU is the reverse. Teacher data lets one model have the grey-box's
behaviour where we have no data and the GRU's accuracy where we do.

The synthetic episodes follow docs/market/context.json exactly (experiments/mk_episodes.py): ten of each scored
category, initial observables uniform over the disclosed reset box, noisy initial measurement. Real targets are the
denoised runs (experiments/mk_clean.py), which is what the board scores.

  python experiments/mk_teach.py --seed 0 --params experiments/preds/mk_lab/c_v12/params_s14.json --runs 1234
  python experiments/mk_teach.py --eval t14 --runs 1234
"""
import argparse, importlib, json, sys, time
from pathlib import Path
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
import fmcore  # noqa
import grucore  # noqa
from gru import export  # noqa
from branches import gru_train  # noqa
from mk_episodes import episodes as disclosed_episodes  # noqa
from mk_lab import runs_all, arrays, simulate, OBS, CTRL, SIG_CAL, evalmask  # noqa
from judge import calibrated_sigma  # noqa

SYS = 'market'
OUT = ROOT / 'modeling' / 'gru_models' / 'extra'
SPEC = load_specs()[SYS]


def v4_norm():
    m = joblib.load(ROOT / 'submission' / SYS / 'model.joblib')
    return np.asarray(m['center']), np.asarray(m['scale']), np.asarray(m['lo']), np.asarray(m['hi'])


def teacher_seqs(core, P, n_per_kind, T, seed):
    """Grey-box rollouts over the disclosed episode distribution."""
    Pv = {k: np.array([v]) for k, v in P.items()}
    out = []
    for init, acts in disclosed_episodes(n_per_kind=n_per_kind, T=T, seed=seed):
        y0 = np.array([float(init[k]) for k in OBS])
        u_raw = np.array([[float(a[c]) for c in CTRL] for a in acts])
        Y = simulate(core, Pv, y0, u_raw)[:, :, 0]
        if not np.all(np.isfinite(Y)):
            continue
        out.append((y0, fmcore.normalize_actions(acts, CTRL, SPEC['bounds']), Y, np.ones(len(Y))))
    return out


def train(seed, params, core_name, runs_sel, tag, n_per_kind, T, epochs):
    core = importlib.import_module(core_name)
    P = json.loads(Path(params).read_text())
    center, scale, _, _ = v4_norm()
    runs = [r for r in runs_all() if runs_sel is None or r['file'][2] in runs_sel]
    real = [(arrays(r)[0], fmcore.normalize_actions(r['actions'], CTRL, SPEC['bounds']), arrays(r)[2],
             np.ones(len(r['actions']))) for r in runs]
    t0 = time.time()
    seqs = teacher_seqs(core, P, n_per_kind, T, seed * 100 + 7)
    net = gru_train(SPEC, seqs, center, scale, seed=seed, epochs=epochs // 2)
    net = gru_train(SPEC, real, center, scale, seed=seed, net=net, epochs=epochs)
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({'sd': export(net), 'center': center, 'scale': scale, 'teacher': str(params),
                 'core': core_name, 'n_teacher_eps': len(seqs),
                 'trained_on': [r['file'] for r in runs]}, OUT / f'{SYS}_{tag}_s{seed}.joblib')
    print(f'{tag} seed {seed}: {len(seqs)} teacher episodes x {T}, {len(real)} real runs, {time.time()-t0:.0f}s',
          flush=True)


def evaluate(tag, seeds):
    center, scale, lo, hi = v4_norm()
    sds = []
    for s in seeds:
        f = OUT / f'{SYS}_{tag}_s{s}.joblib'
        if f.exists():
            sds.append(joblib.load(f)['sd'])
    if not sds:
        print('no seeds for', tag); return
    sig = calibrated_sigma(SYS, OBS)
    runs = runs_all()
    tot, n, ev, hold, ins = [], 0, [], [], []
    print(f'{tag}: {len(sds)} seeds (trained on runs 001-004, so 005/006 are structural holdouts)')
    for r in runs:
        y0, u, Y = arrays(r)
        un = fmcore.normalize_actions(r['actions'], CTRL, SPEC['bounds'])
        y0n = (y0 - center) / scale
        Pm = np.clip(center + scale * np.mean([grucore.run(sd, y0n, un) for sd in sds], 0), lo, hi)
        s = 1 / (1 + np.abs(Pm - Y) / sig)
        tot.append(s); ev.append(s[evalmask(r)])
        (hold if r['file'][:3] in ('005', '006') else ins).append(s)
        print(f'  {r["file"][:3]} {s.mean():.3f} obs {np.round(s.mean(0), 3)}')
    A, E, H, I = (np.concatenate(x) for x in (tot, ev, hold, ins))
    print(f'  all6 {A.mean():.3f} eval {E.mean():.3f} in-sample {I.mean():.3f} '
          f'HOLD56 {H.mean():.3f} obs {np.round(H.mean(0), 3)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0); p.add_argument('--params', default=None)
    p.add_argument('--core', default='market_core'); p.add_argument('--runs', default=None)
    p.add_argument('--tag', default='t14'); p.add_argument('--n-per-kind', type=int, default=6)
    p.add_argument('--T', type=int, default=1200); p.add_argument('--epochs', type=int, default=1500)
    p.add_argument('--eval', default=None); p.add_argument('--seeds', default='0,1,2,3,4')
    a = p.parse_args()
    if a.eval:
        evaluate(a.eval, [int(x) for x in a.seeds.split(',')])
    else:
        train(a.seed, a.params or (ROOT / 'experiments' / 'preds' / 'mk_lab' / 'c_v12' / 'params_s14.json'),
              a.core, a.runs, a.tag, a.n_per_kind, a.T, a.epochs)
