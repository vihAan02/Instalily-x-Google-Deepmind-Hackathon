"""Plot 4000-step forecasts of submission/<system> on eval-like schedules (sanity check for drift/blow-ups).
  python tools/long_plot.py <system> [tag]"""
import importlib.util, json, random, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import load_specs, make_context  # noqa

system = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'current'
spec = load_specs()[system]; ctx = make_context(spec); b = ctx['intervention_bounds']
mod_spec = importlib.util.spec_from_file_location('p', ROOT / 'submission' / system / 'predict.py')
m = importlib.util.module_from_spec(mod_spec); mod_spec.loader.exec_module(m)
resets = json.loads((ROOT / 'data' / system / 'resets.json').read_text())
obs = ctx['observables']
fig, axes = plt.subplots(len(obs) + 1, 1, figsize=(13, 2 * (len(obs) + 1)), sharex=True)
rec, pul = spec['recovery'], spec['pulse']
for seed in range(4):
    rng = random.Random(seed); sched = []
    kind = seed % 4
    while len(sched) < 4000:
        if kind == 2:  # recovery-style pulses
            f = {k: rng.uniform(0.7, 1.0) for k in b}
            sched += [{k: rec[k] + f[k] * (pul[k] - rec[k]) for k in b}] * rng.randint(20, 80)
            sched += [dict(rec)] * rng.randint(20, 400)
        else:
            sched += [{k: rng.uniform(*v) for k, v in b.items()}] * rng.randint(20 if kind else 300, 600)
    sched = sched[:4000]
    out = m.predict(dict(resets[seed]['observation']), sched, ctx)
    for ax, k in zip(axes, obs):
        ax.plot([o[k] for o in out], lw=0.7); ax.set_ylabel(k)
    c0 = list(b)[0]
    axes[-1].plot([(a[c0] - b[c0][0]) / (b[c0][1] - b[c0][0]) for a in sched], lw=0.6)
axes[-1].set_ylabel(f'{list(b)[0]} (norm)')
fig.suptitle(f'{system} 4000-step forecasts ({tag})'); fig.tight_layout()
out = ROOT / 'data' / system / 'plots' / f'long_{tag}.png'; fig.savefig(out, dpi=65); print(out)
