"""LORO of teacher-GRUs for social_contagion (epidemic's teacher recipe with the v19c core as teacher) and of their
mixes with the v19c grey-box ensemble. Each fold's GRU seeds (modeling/gru_models/social_contagion_<tag>_f<run>_s*)
were pretrained on rollouts of that fold's own v19c fits (which never saw the held-out run), then fine-tuned on the
other five runs.

  python experiments/soc_teach_eval.py [--tag tv19c] [--gb experiments/preds/soc4/v8_sN_d0_nocr_ens6]
Writes the GRU-only LORO forecasts to experiments/preds/soc4/<tag>_gru/ (for soc_blend_loro.py).
"""
import argparse, sys
from pathlib import Path
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
import fmcore, grucore  # noqa

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='tv19c'); ap.add_argument('--gb', default='experiments/preds/soc4/v8_sN_d0_nocr_ens6')
a = ap.parse_args()
spec = load_specs()['social_contagion']
OBS, CTR = list(spec['observables']), list(spec['bounds'])
SIG = calibrated_sigma('social_contagion', OBS)
runs = load_runs('social_contagion')
GM = ROOT / 'modeling' / 'gru_models'
out = ROOT / 'experiments' / 'preds' / 'soc4' / f'{a.tag}_gru'; out.mkdir(parents=True, exist_ok=True)
S = {w: [] for w in (0.0, 0.25, 0.5, 0.75, 1.0)}
per = {w: [] for w in S}
for r in runs:
    stem = r['file'][:-5]
    files = sorted(GM.glob(f'social_contagion_{a.tag}_f{stem[:3]}_s*.joblib'))
    gs = [joblib.load(f) for f in files]
    Y = np.array([[o[k] for k in OBS] for o in r['observations']])
    y0 = np.array([r['initial'][k] for k in OBS], float)
    u = fmcore.normalize_actions(r['actions'], CTR, spec['bounds'])
    preds = []
    for g in gs:
        c, s = np.asarray(g['center']), np.asarray(g['scale'])
        preds += [c + s * grucore.run(sd, (y0 - c) / s, u) for sd in g['sds']]
    G = np.mean(preds, 0)
    np.save(out / f'loro__{stem}.npy', G)
    B = np.load(ROOT / a.gb / f'loro__{stem}.npy')
    for w in S:
        F = w * G + (1 - w) * B
        sc = 1 / (1 + np.abs(F - Y) / SIG)
        S[w].append(sc.mean()); per[w].append(sc.mean(0))
    print(f'{stem}: {len(preds)} GRU seeds; GRU alone {S[1.0][-1]:.3f}  gb {S[0.0][-1]:.3f}')
for w in S:
    print(f'GRU weight {w:.2f}: LORO {np.mean(S[w]):.3f} {np.round(S[w], 3)}  per-obs {np.round(np.mean(per[w], 0), 3)}')
