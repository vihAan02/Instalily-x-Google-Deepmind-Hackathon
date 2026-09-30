"""Plot truth vs forecasts of several lab fits: python experiments/ad_plot.py outdir core:params[:label] ..."""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import ad_lab as L  # noqa

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
specs = sys.argv[2:]
for r in L.runs_all():
    stem = r['file'][:-5]; y0, u, Y = L.arrays(r)
    fig, ax = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    for j in range(3):
        ax[j].plot(Y[:, j], 'k.', ms=2, label='truth')
    for s in specs:
        parts = s.split(':')
        if parts[0] == 'npy':
            F = np.load(parts[1].format(stem=stem)); lab = parts[2] if len(parts) > 2 else parts[1][-30:]
        else:
            core = L.load_core(parts[0]); P = json.loads(Path(parts[1]).read_text())
            F = L.forecast(core, P, r); lab = parts[2] if len(parts) > 2 else parts[1].split('/')[-2]
        sc = L.score_arr(F, Y).mean()
        for j in range(3):
            ax[j].plot(F[:, j], lw=1, label=f'{lab} {sc:.3f}')
    for j in range(3):
        ax[j].set_ylabel(L.OBS[j]); ax[j].legend(fontsize=7)
    un = (u - np.array([0, 0, 0.1])) / np.array([5, 100, 0.9])
    for j in range(3):
        ax[3].plot(un[:, j], label=L.CTRL[j])
    ax[3].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / f'{stem}.png', dpi=65); plt.close(fig)
