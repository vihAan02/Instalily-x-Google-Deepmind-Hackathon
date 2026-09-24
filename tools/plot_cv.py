"""Plot leave-one-run-out M1 forecasts vs observations for a system. python tools/plot_cv.py <system> [kinds...]"""
import sys, warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'modeling'))
from fm import fit, predict_run, load_specs, load_runs  # noqa: E402
from build_fm import KINDS  # noqa: E402

system = sys.argv[1]
kinds = sys.argv[2:] or KINDS[system]
spec = load_specs()[system]; obs = list(spec['observables']); runs = load_runs(system)
allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
center, scale = allv.mean(0), np.maximum(allv.std(0), 1e-9)
fig, axes = plt.subplots(len(obs), len(runs), figsize=(6 * len(runs), 2.2 * len(obs)), squeeze=False)
for i, test in enumerate(runs):
    train = [r for j, r in enumerate(runs) if j != i]
    P = np.mean([predict_run(fit(spec, train, k, center, scale), spec, test, center, scale) for k in kinds], 0)
    Y = np.array([[o[k] for k in obs] for o in test['observations']])
    for c, k in enumerate(obs):
        ax = axes[c, i]; ax.plot(Y[:, c], lw=0.8, label='obs'); ax.plot(P[:, c], lw=0.8, label='cv pred')
        ax.set_title(f"{test['file']} {k}", fontsize=8)
axes[0, 0].legend(fontsize=7)
fig.tight_layout(); out = ROOT / 'data' / system / 'plots' / 'cv_m1.png'; fig.savefig(out, dpi=80); print(out)
