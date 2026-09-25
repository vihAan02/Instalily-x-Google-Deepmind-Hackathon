"""Where do our models disagree? Roll each member of the live submission (grey-box / GRU / M1 trees) over
synthetic eval-like 4,000-step schedules and measure member-vs-member agreement, with the metric
1/(1+|a-b|/sigma_cal), inside the horizon we have data for (t < 800) and beyond it (t >= 800).
No ground truth is involved - this only shows where the extrapolation uncertainty lives.

  python tools/long_members.py [systems...] [--n 8]
"""
import argparse, importlib.util, itertools, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from schedules import eval_like  # noqa
from judge import calibrated_sigma  # noqa


def load_predict(system):
    folder = ROOT / 'submission' / system
    spec = importlib.util.spec_from_file_location(f'sub_{system}', folder / 'predict.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def member_forecasts(mod, initial, acts):
    """Forecast with each member alone by temporarily giving it all the weight."""
    st = mod._load(); m = st['m']
    saved = [mem['weight'] for mem in m['members']]
    out = {}
    try:
        for i, mem in enumerate(m['members']):
            for j, other in enumerate(m['members']):
                other['weight'] = 1.0 if j == i else 0.0
            name = mem['type'] + (f"_{mem.get('kind', '')}" if mem['type'] == 'fm' else '')
            out[name] = np.array([[d[k] for k in m['observables']] for d in mod.predict(initial, acts, None)])
    finally:
        for mem, w in zip(m['members'], saved):
            mem['weight'] = w
    return out, saved


def main(system, n):
    spec = load_specs()[system]; obs = list(spec['observables'])
    mod = load_predict(system)
    try:
        mod._load()['m']['members']
    except Exception:
        print(f'{system:17s} (not a mixture submission; skipped)'); return
    sig = calibrated_sigma(system, obs)
    resets = json.loads((ROOT / 'data' / system / 'resets.json').read_text())
    rng = np.random.default_rng(0)
    agree = {}
    for e in range(n):
        acts = eval_like(spec, 4000, rng, kind=e % 4)
        preds, weights = member_forecasts(mod, resets[e]['observation'], acts)
        for a, b in itertools.combinations(sorted(preds), 2):
            s = (1 / (1 + np.abs(preds[a] - preds[b]) / sig)).mean(1)
            agree.setdefault(f'{a}~{b}', []).append((s[:800].mean(), s[800:].mean()))
    live = {mem['type'] + (f"_{mem.get('kind', '')}" if mem['type'] == 'fm' else ''): w
            for mem, w in zip(mod._load()['m']['members'], weights)}
    txt = '  '.join(f'{k}: {np.mean([x[0] for x in v]):.2f} -> {np.mean([x[1] for x in v]):.2f}'
                    for k, v in agree.items())
    print(f'{system:17s} live weights {live}  agreement t<800 -> t>=800:  {txt}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('systems', nargs='*'); p.add_argument('--n', type=int, default=8)
    a = p.parse_args()
    for s in a.systems or ['epidemic', 'market', 'traffic', 'power_grid', 'wildlife', 'ad_auction',
                           'social_contagion', 'hospital_queue']:
        main(s, a.n)
