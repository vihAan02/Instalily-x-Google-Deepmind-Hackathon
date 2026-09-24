"""Query-by-committee: disagreement between M1 and GRU seeds on candidate [hold A 200, hold B 100] schedules from reset.

  python research/committee.py [systems...]   -> writes data/<system>/committee.json and prints the choice
"""
import json, random, sys, warnings
from pathlib import Path
import numpy as np
import joblib
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma  # noqa
import fmcore, grucore  # noqa
from fm import fit, predict_run  # noqa
from build_fm import KINDS  # noqa


def members(system):
    spec = load_specs()[system]; runs = load_runs(system)
    g = joblib.load(ROOT / 'modeling' / 'gru_models' / f'{system}.joblib')
    c, s = np.asarray(g['center']), np.asarray(g['scale'])
    fms = {k: fit(spec, runs, k, c, s) for k in KINDS[system]}
    return spec, g, c, s, fms


def committee(spec, g, c, s, fms, sched, initial):
    run = {'actions': sched, 'initial': initial, 'observations': [initial] * len(sched)}
    P = [np.mean([predict_run(fms[k], spec, run, c, s) for k in fms], 0)]
    u = fmcore.normalize_actions(sched, list(spec['bounds']), spec['bounds'])
    y0n = (np.array([initial[k] for k in spec['observables']]) - c) / s
    P += [c + s * grucore.run(sd, y0n, u) for sd in g['sds']]
    return np.array(P)


def disagreement(P, sig):
    # mean absolute deviation of members around their mean, in sigma units, averaged over time and observables
    return float((np.abs(P - P.mean(0)) / sig).mean())


def main(system, n_random=150, seed=0):
    spec, g, c, s, fms = members(system)
    sig = np.array(list(proxy_sigma(system, spec['observables']).values()))
    initial = json.loads((ROOT / 'data' / system / 'resets.json').read_text())[0]['observation']
    rng = random.Random(seed)
    gem_path = ROOT / 'docs' / system / 'gemma' / 'sustain_settings.json'
    gem = json.loads(gem_path.read_text()) if gem_path.exists() else []
    rand = [{k: rng.uniform(lo, hi) for k, (lo, hi) in spec['bounds'].items()} for _ in range(n_random)]
    # score single holds A (as the 200-step part), then pair best A with candidate B
    def d_of(a, b):
        return disagreement(committee(spec, g, c, s, fms, [a] * 200 + [b] * 100, initial), sig)
    rec = spec['recovery']
    scoresA = [(d_of(a, rec), i) for i, a in enumerate(rand)]
    scoresA.sort(reverse=True)
    bestA = rand[scoresA[0][1]]
    scoresB = sorted([(d_of(bestA, b), i) for i, b in enumerate(rand[:60])], reverse=True)
    bestB = rand[scoresB[0][1]]
    res = {'random_best': {'A': bestA, 'B': bestB, 'd': d_of(bestA, bestB)},
           'random_median_d': float(np.median([x for x, _ in scoresA]))}
    if len(gem) >= 2:
        res['gemma'] = {'A': gem[0], 'B': gem[1], 'd': d_of(gem[0], gem[1])}
    (ROOT / 'data' / system / 'committee.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    for system in sys.argv[1:]:
        r = main(system)
        gd = r.get('gemma', {}).get('d', float('nan'))
        print(f"{system:15s} gemma d={gd:.3f}  random-best d={r['random_best']['d']:.3f}  random-median d={r['random_median_d']:.3f}", flush=True)
