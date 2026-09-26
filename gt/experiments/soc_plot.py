"""Plot social_contagion grey-box fits vs data (local only).

  python experiments/soc_plot.py <core_module> <params.json> <out.png> [--long]
--long adds 4 synthetic 4,000-step eval-like forecasts (experiments/schedules.py).
"""
import importlib, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
import soc_gb_eval as E  # noqa
from score import load_runs  # noqa
from fitnp import simulate  # noqa


def main():
    core = importlib.import_module(sys.argv[1])
    Ps = [json.loads(Path(p).read_text()) for p in sys.argv[2].split(',')]
    runs = load_runs(E.SYS)
    long = '--long' in sys.argv
    n = len(runs) + (4 if long else 0)
    fig, axes = plt.subplots(n, 1, figsize=(16, 3.2 * n))
    for ax, r in zip(axes, runs):
        y0, u, Y = E.arr(r)
        t = np.arange(1, len(Y) + 1)
        ax.plot(t, Y[:, 0], 'C0.', ms=2); ax.plot(t, Y[:, 1], 'C1.', ms=2)
        for i, P in enumerate(Ps):
            F = simulate(core, P, y0, u)
            s = E.sc(F, Y)
            ax.plot(t, F[:, 0], 'C0-', lw=1, alpha=1 - 0.3 * i); ax.plot(t, F[:, 1], 'C1-', lw=1, alpha=1 - 0.3 * i)
            ax.text(0.01, 0.9 - 0.1 * i, f'fit{i} {s.mean():.3f} {np.round(s.mean(0), 3)}', transform=ax.transAxes)
        ax2 = ax.twinx()
        ax2.step(t, u[:, 0] / 10, 'g', lw=.8); ax2.step(t, u[:, 1] / 2, 'r', lw=.8); ax2.step(t, u[:, 2], 'm', lw=.8)
        ax2.set_ylim(-0.05, 4); ax.set_title(r['file'], fontsize=9); ax.grid(alpha=.3)
    if long:
        sch = E.eval_schedules(4)
        for ax, (y0, u) in zip(axes[len(runs):], sch):
            t = np.arange(1, len(u) + 1)
            for i, P in enumerate(Ps):
                F = simulate(core, P, y0, u)
                ax.plot(t, F[:, 0], f'C{2 * i}-', lw=1); ax.plot(t, F[:, 1], f'C{2 * i + 1}-', lw=1)
            ax2 = ax.twinx()
            ax2.step(t, u[:, 0] / 10, 'g', lw=.6); ax2.step(t, u[:, 1] / 2, 'r', lw=.6); ax2.step(t, u[:, 2], 'm', lw=.6)
            ax2.set_ylim(-0.05, 4); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(sys.argv[3], dpi=70)
    print('saved', sys.argv[3])


if __name__ == '__main__':
    main()
