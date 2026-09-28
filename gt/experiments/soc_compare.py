"""Compare social_contagion forecaster folders through their real predict.py (local only).

  python experiments/soc_compare.py submission/social_contagion candidates/v18_soc_v2rt150/social_contagion ...

Per folder: score on each stored run (calibrated sigma; in-sample for models trained on that run), and on 8
eval-like 4,000-step schedules (experiments/schedules.py, from real reset observations): mean level over t >= 1000,
the drift between the 2nd and 4th thousand steps under identical schedule statistics, the level after a long
zero-control tail, max, finiteness, and the mean pairwise agreement 1/(1+|d|/sigma) with the first folder.
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
from schedules import eval_like  # noqa

SYS = 'social_contagion'
SPEC = load_specs()[SYS]
OBS = list(SPEC['observables']); CTR = list(SPEC['bounds'])
SIG = calibrated_sigma(SYS, OBS)
CTX = make_context(SPEC)


def load(folder):
    spec = importlib.util.spec_from_file_location('pred_' + str(abs(hash(folder))), Path(folder) / 'predict.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.predict


def run(pred, initial, acts):
    out = pred(initial, acts, CTX)
    return np.array([[o[k] for k in OBS] for o in out], float)


def schedules(n=8, T=4000, seed=123):
    rng = np.random.default_rng(seed)
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    res = []
    for i in range(n):
        init = {k: resets[(3 * i) % len(resets)]['observation'][k] for k in OBS}
        acts = eval_like(SPEC, T, rng, kind=i % 4)
        # long zero-control tail: last 600 steps at the recovery action
        acts = acts[:T - 600] + [dict(SPEC['recovery']) for _ in range(600)]
        res.append((init, acts))
    return res


def main():
    folders = sys.argv[1:]
    runs = load_runs(SYS)
    sch = schedules()
    ref = None
    for f in folders:
        pred = load(f)
        t0 = time.time()
        rs = []
        for r in runs:
            Y = np.array([[o[k] for k in OBS] for o in r['observations']])
            F = run(pred, r['initial'], r['actions'])
            rs.append(float((1 / (1 + np.abs(F - Y) / SIG)).mean()))
        Fs = [run(pred, init, acts) for init, acts in sch]
        # pure drift: the same 1,000-step block repeated 4 times; block 4 minus block 2 = memory build-up
        Ts = [run(pred, init, acts[1000:2000] * 4) for init, acts in sch]
        tile = np.mean([T[3000:4000].mean(0) - T[1000:2000].mean(0) for T in Ts], 0)
        dt = time.time() - t0
        lvl = np.mean([F[1000:3400].mean(0) for F in Fs], 0)
        d2, d4 = np.mean([F[1000:2000].mean(0) for F in Fs], 0), np.mean([F[2400:3400].mean(0) for F in Fs], 0)
        tail = np.mean([F[-1] for F in Fs], 0)
        mx = np.max([F.max(0) for F in Fs], 0)
        fin = all(np.all(np.isfinite(F)) for F in Fs)
        agr = '' if ref is None else f'  agreement with first {np.mean([(1 / (1 + np.abs(F - G) / SIG)).mean() for F, G in zip(Fs, ref)]):.3f}'
        if ref is None:
            ref = Fs
        print(f'{f}\n   runs [{", ".join(f"{r["file"][:3]} {s:.3f}" for r, s in zip(runs, rs))}] mean {np.mean(rs):.3f}\n'
              f'   eval-like 4000: level {np.round(lvl, 1)}  1st-2nd k vs 3rd-4th k {np.round(d2, 1)} -> {np.round(d4, 1)}  '
              f'zero-tail end {np.round(tail, 1)}  tiled drift {np.round(tile, 1)}  max {np.round(mx, 0)}  finite {fin}  ({dt:.0f}s){agr}', flush=True)


if __name__ == '__main__':
    main()
