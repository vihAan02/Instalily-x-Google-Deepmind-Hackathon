"""Plot runs: observables over time with segment labels. python tools/plot_runs.py <system> [run files...]"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def plot(system, files, out):
    runs = [json.loads(Path(f).read_text()) for f in files]
    obs = list(runs[0]['initial'])
    fig, axes = plt.subplots(len(obs), 1, figsize=(13, 2.3 * len(obs)), sharex=True)
    axes = [axes] if len(obs) == 1 else axes
    for r in runs:
        for ax, k in zip(axes, obs):
            y = [r['initial'][k]] + [o[k] for o in r['observations']]
            ax.plot(range(len(y)), y, lw=0.9, label=r['name'])
            ax.set_ylabel(k)
    # segment boundaries of the first run
    t = 0
    for label, _, n in runs[0]['segments']:
        for ax in axes:
            ax.axvline(t, color='k', lw=0.4, alpha=0.4)
        axes[0].text(t + 1, axes[0].get_ylim()[1], label, fontsize=7, va='top', rotation=0)
        t += n
    axes[0].legend(fontsize=7, loc='lower right')
    axes[-1].set_xlabel('step')
    fig.suptitle(system)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


if __name__ == '__main__':
    system = sys.argv[1]
    files = sys.argv[2:] or sorted((ROOT / 'data' / system / 'runs').glob('*.json'))
    out = ROOT / 'data' / system / 'plots'
    out.mkdir(parents=True, exist_ok=True)
    print(plot(system, files, out / (Path(files[-1]).stem + '.png')))
