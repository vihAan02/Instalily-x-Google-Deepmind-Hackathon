"""Metric-aligned estimate (see soc_pubest.py) for a weighted MIX of models, and for the per-observable splice
of the best mixes. Each part is CORE:params:predsdir=weight.

  python experiments/soc_mix_est.py "v8:p1,p2:dirA=0.75" "v9:p3:dirB=0.25"
  python experiments/soc_mix_est.py --grid "v8:..:dirA" "v9:..:dirB"     # 0,.25,..,1 weights, best per observable
"""
import argparse, glob, importlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
from fitnp import simulate  # noqa
import soc_gb_eval as E  # noqa
import soc4  # noqa

OBS = ['adopters_a', 'adopters_b']
SIG = calibrated_sigma('social_contagion', OBS)
W_DEEP, W_ZERO = 0.315, 0.508
TZ, TP = np.array([99.0, 78.4]), np.array([241.4, 147.1])
runs = load_runs('social_contagion')
Y = [np.array([[o[k] for k in OBS] for o in r['observations']]) for r in runs]
IW = soc4.iw_weights(runs, E.SPEC['bounds'])
AGE = []
for r in runs:
    u = np.array([[a[c] for c in soc4.CTR] for a in r['actions']], float)
    age = np.zeros(len(u))
    for t in range(1, len(u)):
        age[t] = 0 if np.any(u[t] != u[t - 1]) else age[t - 1] + 1
    AGE.append(age)


def load(spec):
    body = spec.split('=')[0]
    core_name, params, pdir = body.split(':')
    core = importlib.import_module('social_contagion_core_' + core_name)
    files = sorted(sum([glob.glob(x) for x in params.split(',')], []))
    Ps = [json.loads(Path(p).read_text()) for p in files]
    z = np.mean([simulate(core, P, np.array([50., 38.]), np.tile([0., 0., 0.], (2500, 1)))[-1] for P in Ps], 0)
    p4 = np.mean([simulate(core, P, np.array([48.57, 50.90]), np.tile([9., 2., .3], (1500, 1)))[-1] for P in Ps], 0)
    F = [np.load(ROOT / pdir / f'loro__{r["file"][:-5]}.npy') for r in runs]
    return dict(name=Path(pdir).name, z=z, p4=p4, F=F)


def est(parts, ws):
    tot = sum(ws)
    z = sum(w * p['z'] for w, p in zip(ws, parts)) / tot
    p4 = sum(w * p['p4'] for w, p in zip(ws, parts)) / tot
    deep_o = W_ZERO / (1 + np.abs(z - TZ) / SIG) + (1 - W_ZERO) / (1 + np.abs(p4 - TP) / SIG)
    num = np.zeros(2); den = 0.0
    for i in range(len(runs)):
        M = sum(w * p['F'][i] for w, p in zip(ws, parts)) / tot
        s = 1 / (1 + np.abs(M - Y[i]) / SIG)
        m = AGE[i] < 100
        num += (s[m] * IW[i][m][:, None]).sum(0); den += IW[i][m].sum()
    return (1 - W_DEEP) * (num / den) + W_DEEP * deep_o


ap = argparse.ArgumentParser()
ap.add_argument('specs', nargs='+'); ap.add_argument('--grid', action='store_true')
a = ap.parse_args()
parts = [load(s) for s in a.specs]
if not a.grid:
    ws = [float(s.split('=')[1]) if '=' in s else 1.0 for s in a.specs]
    e = est(parts, ws)
    print(f'mix {[f"{p["name"]}={w}" for p, w in zip(parts, ws)]}\n  est {e.mean():.4f}  a {e[0]:.4f}  b {e[1]:.4f}')
else:
    rows = []
    for w in np.arange(0, 1.01, 0.125):
        if len(parts) != 2:
            raise SystemExit('--grid needs exactly 2 parts')
        e = est(parts, [w, 1 - w])
        rows.append((w, e))
        print(f'  w({parts[0]["name"]})={w:.3f}  est {e.mean():.4f}  a {e[0]:.4f}  b {e[1]:.4f}')
    ba = max(rows, key=lambda r: r[1][0]); bb = max(rows, key=lambda r: r[1][1])
    print(f'  best a at w={ba[0]:.3f} ({ba[1][0]:.4f}), best b at w={bb[0]:.3f} ({bb[1][1]:.4f})'
          f' -> splice est {(ba[1][0] + bb[1][1]) / 2:.4f}')
