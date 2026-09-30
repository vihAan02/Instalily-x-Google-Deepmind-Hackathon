"""Score LORO mixes of a hospital_queue grey-box core with the existing trees/GRU members (no fitting).
  python experiments/hq_mix.py <core_dir> [<core_dir> ...]
Only runs 001-005 have tree/GRU OOF predictions, so the mix judge uses those five."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, 'tools'); sys.path.insert(0, 'experiments')
from score import load_runs
from judge import calibrated_sigma

OBS = ['wait_time', 'queue', 'discharges']
SIG = calibrated_sigma('hospital_queue', OBS)
Y = {r['file'][:-5]: np.array([[o[k] for k in OBS] for o in r['observations']]) for r in load_runs('hospital_queue')}
KEEP = ['001_probe', '002_recovery_spacing', '003_random800', '004_sustain300', '005_valid150']
OOF = Path('data/hospital_queue/oof')
live = {k: .25 * np.load(OOF / f'fm_et_{k}.npy') + .75 * np.load(OOF / f'gru_{k}.npy') for k in KEEP}


def sc(F, k, j=None):
    y = Y[k] if j is None else Y[k][:, j]
    f = F if j is None else F[:, j]
    return 1 / (1 + np.abs(f - y) / (SIG if j is None else SIG[j]))


for d in sys.argv[1:]:
    p = Path('experiments/preds/hq_gb') / d
    gb = {k: np.load(p / f'loro__{k}.npy') for k in KEEP}
    best = None
    for w in np.arange(0.4, 1.001, 0.05):
        tot = np.zeros(3); n = 0
        for k in KEEP:
            s = sc(w * gb[k] + (1 - w) * live[k], k); tot += s.sum(0); n += len(s)
        o = float(tot.sum() / n / 3)
        if best is None or o > best[0]:
            best = (o, round(float(w), 2), np.round(tot / n, 3))
    per = []; tot = 0.0
    for j, ob in enumerate(OBS):
        bb = None
        for w in np.arange(0.0, 1.001, 0.05):
            s = 0.0; n = 0
            for k in KEEP:
                ss = sc(w * gb[k] + (1 - w) * live[k], k, j); s += ss.sum(); n += len(ss)
            if bb is None or s / n > bb[0]:
                bb = (s / n, round(float(w), 2))
        per.append((ob, bb[1], round(bb[0], 3))); tot += bb[0]
    gbonly = 0.0; n = 0; t3 = np.zeros(3)
    for k in KEEP:
        s = sc(gb[k], k); t3 += s.sum(0); n += len(s)
    print('%-34s gb-only %.4f %s | best scalar %.4f @ w_gb %.2f %s | per-obs %.4f %s'
          % (d.replace('hospital_queue_core_', ''), t3.sum() / n / 3, np.round(t3 / n, 3),
             best[0], best[1], best[2], tot / 3, per))
