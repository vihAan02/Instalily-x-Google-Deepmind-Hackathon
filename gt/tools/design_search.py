"""Max-disagreement experiment design: random search over eval-like schedules (from reset) for the one where two
forecasters disagree most (mean 1/(1+|a-b|/sigma_cal), lower = more informative). Run 006 for social (chosen this way)
moved the public score +0.044 after a refit.

Segments: each moving control alone, all together, or a random subset, at 70-100% of the reference pulse
(the briefs' recovery-scenario rule), 15-60 steps each, separated by recovery gaps of 10-60 steps.

  python tools/design_search.py <system> <folder A> <folder B> --steps 300 [--n 150] [--seed 0] [--out file.json]
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from judge import calibrated_sigma  # noqa


def load(folder, tag):
    spec = importlib.util.spec_from_file_location(f'ds_{tag}', Path(folder) / 'predict.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def pulse(spec, rng, ctrls):
    rec, pul, b = spec['recovery'], spec['pulse'], spec['bounds']
    act = dict(rec)
    for k in ctrls:
        f = rng.uniform(0.7, 1.0)
        act[k] = float(min(max(rec[k] + f * (pul[k] - rec[k]), b[k][0]), b[k][1]))
    return act


def random_design(spec, rng, T):
    rec = dict(spec['recovery'])
    moving = [c for c in spec['bounds'] if abs(spec['pulse'][c] - rec[c]) > 1e-12]
    segs = []
    if rng.random() < 0.5:
        segs.append(['recovery', {}, int(rng.integers(5, 30))])
    while sum(n for _, _, n in segs) < T:
        r = rng.random()
        ctrls = [moving[rng.integers(len(moving))]] if r < 0.5 else (moving if r < 0.75 else
                 list(rng.choice(moving, rng.integers(1, len(moving) + 1), replace=False)))
        act = pulse(spec, rng, ctrls)
        segs.append(['+'.join(c[:6] for c in ctrls) if len(ctrls) < len(moving) else 'pulse',
                     {k: v for k, v in act.items() if abs(v - rec[k]) > 1e-12}, int(rng.integers(15, 61))])
        segs.append(['recovery', {}, int(rng.integers(10, 61))])
    # trim to exactly T steps
    out, tot = [], 0
    for lab, a, n in segs:
        n = min(n, T - tot)
        if n > 0:
            out.append([lab, a, n]); tot += n
    return out


def expand(spec, segs):
    rec = dict(spec['recovery'])
    return [{**rec, **a} for _, a, n in segs for _ in range(n)]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('system'); p.add_argument('a'); p.add_argument('b')
    p.add_argument('--steps', type=int, default=300); p.add_argument('--n', type=int, default=150)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--out', default=None)
    a = p.parse_args()
    spec = load_specs()[a.system]; ctx = make_context(spec); obs = ctx['observables']
    sig = calibrated_sigma(a.system, obs)
    A, B = load(ROOT / a.a, 'a'), load(ROOT / a.b, 'b')
    resets = json.loads((ROOT / 'data' / a.system / 'resets.json').read_text())
    inits = [resets[i % len(resets)]['observation'] for i in range(3)]
    rng = np.random.default_rng(a.seed)
    best = None
    for i in range(a.n):
        segs = random_design(spec, rng, a.steps)
        acts = expand(spec, segs)
        ag = []
        for init in inits:
            ya = np.array([[d[k] for k in obs] for d in A.predict(dict(init), [dict(x) for x in acts], ctx)])
            yb = np.array([[d[k] for k in obs] for d in B.predict(dict(init), [dict(x) for x in acts], ctx)])
            ag.append((1 / (1 + np.abs(ya - yb) / sig)).mean(0))
        ag = np.mean(ag, 0)
        if best is None or ag.mean() < best[0]:
            best = (float(ag.mean()), ag.tolist(), segs)
            print(f'  cand {i}: agreement {ag.mean():.3f} per-obs {np.round(ag, 3)}', flush=True)
    print(f'{a.system}: best agreement {best[0]:.3f} per-obs {np.round(best[1], 3)}')
    for s in best[2]:
        print('   ', s)
    if a.out:
        Path(a.out).write_text(json.dumps({'system': a.system, 'a': a.a, 'b': a.b, 'agreement': best[0],
                                           'per_obs': best[1], 'segments': best[2]}, indent=1) + '\n')
