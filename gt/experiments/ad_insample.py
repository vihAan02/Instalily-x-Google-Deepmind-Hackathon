"""In-sample scores (calibrated sigma) of lab fits: python experiments/ad_insample.py core:params.json ..."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import ad_lab as L  # noqa

for spec in sys.argv[1:]:
    core_name, pp = spec.split(':', 1)
    core = L.load_core(core_name); P = json.loads(Path(pp).read_text())
    rows, tot, n, totl, nl = [], np.zeros(3), 0, np.zeros(3), 0
    for r in L.runs_all():
        _, _, Y = L.arrays(r)
        s = L.score_arr(L.forecast(core, P, r), Y)
        rows.append(round(float(s.mean()), 3)); tot += s.sum(0); n += len(s)
        totl += s[100:].sum(0); nl += len(s[100:])
    print(f'{spec[-60:]:60s} in-sample {(tot/n).mean():.4f} obs {(tot/n).round(3)} t>=100 {(totl/nl).mean():.4f} runs {rows}')
