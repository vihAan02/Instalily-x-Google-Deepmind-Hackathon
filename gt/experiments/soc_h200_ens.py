"""Score the average of several saved horizon-200 forecasts (experiments/preds/soc_gb/<tag>/h200__<run>.npy).

  python experiments/soc_h200_ens.py tagA,tagB,...
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import soc_gb_eval as E  # noqa
from score import load_runs  # noqa
from data_audit import step_class  # noqa

tags = sys.argv[1].split(',')
tot, n, te, ne = np.zeros(2), 0, 0.0, 0
for r in load_runs(E.SYS):
    if len(r['actions']) <= 200:
        continue
    F = np.mean([np.load(ROOT / 'experiments' / 'preds' / 'soc_gb' / t / f'h200__{r["file"][:-5]}.npy') for t in tags], 0)
    s = E.sc(F, E.arr(r)[2])[200:]
    m = np.array([step_class(E.SPEC, x) == 'eval' for x in r['actions']])[200:]
    tot += s.sum(0); n += len(s); te += s.mean(1)[m].sum(); ne += m.sum()
print(f'ensemble of {len(tags)}: HORIZON200 all {tot.sum() / n / 2:.3f} per-obs {np.round(tot / n, 3)} eval-like {te / ne:.3f}')
