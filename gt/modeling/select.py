"""Choose per-system ensemble weights from out-of-fold predictions in data/<system>/oof/.

Members: fm_<kind> (M1), gru (M2), gb (grey-box). Score = mean over folds of the local metric, with the
sustained-run fold (004_*) weighted double because it is closest to the hidden test episodes.

  python modeling/select.py [systems...]
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import SYSTEMS, load_specs  # noqa
from score import load_runs, proxy_sigma, score  # noqa


def load_oof(system):
    runs = load_runs(system); obs = list(load_specs()[system]['observables'])
    oof = ROOT / 'data' / system / 'oof'
    members = {}
    for r in runs:
        stem = r['file'].replace('.json', '')
        for p in oof.glob(f'*_{stem}.npy'):
            name = p.name[: -len(f'_{stem}.npy')]
            members.setdefault(name, {})[stem] = np.load(p)
    truth = {r['file'].replace('.json', ''): np.array([[o[k] for k in obs] for o in r['observations']]) for r in runs}
    complete = {m: v for m, v in members.items() if set(v) == set(truth)}
    return complete, truth


def evaluate(pred_by_fold, truth, sig):
    tot, wsum, per = 0.0, 0.0, {}
    for stem, Y in truth.items():
        s = score(pred_by_fold[stem], Y, sig)[0]
        w = 2.0 if stem.startswith('004') else 1.0
        tot += w * s; wsum += w; per[stem] = round(s, 3)
    return tot / wsum, per


def select(system, grid=(0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)):
    members, truth = load_oof(system)
    sig = proxy_sigma(system, list(load_specs()[system]['observables']))
    kpath = ROOT / 'modeling' / 'sigma_scale.json'
    if kpath.exists():
        k = json.loads(kpath.read_text()).get(system, 1.0)
        sig = {o: v * k for o, v in sig.items()}
    base = {k: v for k, v in members.items() if k in ('fm_hgb', 'fm_et')}
    for k in ('gru', 'gb'):
        if k in members:
            base[k] = members[k]
    results = []
    names = list(base)
    for w in itertools.product(grid, repeat=len(names)):
        if abs(sum(w) - 1.0) > 1e-9:
            continue
        pred = {s: sum(wi * base[n][s] for wi, n in zip(w, names)) for s in truth}
        sc, per = evaluate(pred, truth, sig)
        results.append((sc, dict(zip(names, w)), per))
    results.sort(key=lambda r: -r[0])
    singles = {n: evaluate(base[n], truth, sig)[0] for n in names}
    return results[0], singles


if __name__ == '__main__':
    out = {}
    for s in sys.argv[1:] or SYSTEMS:
        try:
            (sc, w, per), singles = select(s)
        except Exception as e:
            print(s, 'skip', e); continue
        out[s] = {'score': sc, 'weights': w, 'per_fold': per, 'singles': singles}
        print(f"{s:17s} best {sc:.3f} w={w}  singles={ {k: round(v, 3) for k, v in singles.items()} }  folds={per}")
    (ROOT / 'modeling' / 'selection.json').write_text(json.dumps(out, indent=1))
