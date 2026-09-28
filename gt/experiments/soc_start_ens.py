"""Score start-ensembles from a soc4.py run: per LORO fold, average the forecasts of the top-k starts (by training
objective) instead of keeping only the best one. Writes loro__<run>.npy of the k-ensemble to <tag>_ens<k>/ so
soc_blend_loro.py can blend it with other models.

  python experiments/soc_start_ens.py --tag v8_all --core social_contagion_core_v8 [--k 1,2,3,4] [--min_obj 0.6]
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
import soc_gb_eval as E  # noqa
from score import load_runs  # noqa

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True); ap.add_argument('--core', required=True)
ap.add_argument('--k', default='1,2,3,4'); ap.add_argument('--min_obj', type=float, default=0.6)
a = ap.parse_args()
core = importlib.import_module(a.core)
d = ROOT / 'experiments' / 'preds' / 'soc4' / a.tag
allp = json.loads((d / 'all_starts.json').read_text())
runs = load_runs(E.SYS)
for k in [int(x) for x in a.k.split(',')]:
    out = d.parent / f'{a.tag}_ens{k}'; out.mkdir(exist_ok=True)
    sc = []
    for r in runs:
        fits = sorted(allp[f'loro:{r["file"][:3]}'], key=lambda x: -x['obj'])
        fits = [f for f in fits if f['obj'] >= a.min_obj][:k] or fits[:1]
        F = np.mean([E.predict(core, f['P'], r) for f in fits], 0)
        np.save(out / f'loro__{r["file"][:-5]}.npy', F)
        sc.append(E.sc(F, E.arr(r)[2]).mean())
    print(f'{a.tag} top-{k} start ensemble: LORO {np.mean(sc):.3f} {np.round(sc, 3)}')
