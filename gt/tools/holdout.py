"""Score member models (trained on runs 001-004) on a held-out run and grid-search mixes (calibrated sigma).
  python tools/holdout.py <system> <run file>"""
import itertools, json, sys, warnings
from pathlib import Path
import numpy as np, joblib
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma  # noqa
import fmcore, grucore  # noqa
from fm import fit, predict_run  # noqa
import fitnp  # noqa
import importlib


def members(system, test, train_files):
    spec = load_specs()[system]; obs = list(spec['observables'])
    runs = [r for r in load_runs(system) if r['file'] in train_files]
    g = joblib.load(ROOT / 'modeling' / 'gru_models' / f'{system}.joblib')
    assert g['trained_on'] == train_files
    c, s = np.asarray(g['center']), np.asarray(g['scale'])
    out = {}
    for kind in ('et', 'hgb'):
        out[f'fm_{kind}'] = predict_run(fit(spec, runs, kind, c, s), spec, test, c, s)
    u = fmcore.normalize_actions(test['actions'], list(spec['bounds']), spec['bounds'])
    y0n = (np.array([test['initial'][k] for k in obs]) - c) / s
    runs_g = [c + s * grucore.run(sd, y0n, u) for sd in g['sds']]
    out['gru'] = np.mean(runs_g, 0)
    out['gru1'] = runs_g[0]
    pp = ROOT / 'modeling' / 'greybox' / f'{system}_params.json'
    if pp.exists():
        core = importlib.import_module(f'{system}_core')
        out['gb'] = fitnp.forecast(core, json.loads(pp.read_text()), spec, test)
    return out


if __name__ == '__main__':
    system, f = sys.argv[1], sys.argv[2]
    test = json.loads(Path(f).read_text())
    spec = load_specs()[system]; obs = list(spec['observables'])
    train_files = [r['file'] for r in load_runs(system) if r['file'] != Path(f).name]
    M = members(system, test, train_files)
    Y = np.array([[o[k] for k in obs] for o in test['observations']])
    k = json.loads((ROOT / 'modeling' / 'sigma_scale.json').read_text()).get(system, 1.0)
    sig = np.array(list(proxy_sigma(system, obs).values()))
    sc = lambda P, kk: float((1 / (1 + np.abs(P - Y) / (sig * kk))).mean())
    print(f'{system} held-out {Path(f).name}: singles (calibrated k={k:.2f} | proxy):',
          {m: (round(sc(P, k), 3), round(sc(P, 1), 3)) for m, P in M.items()})
    names = [m for m in M if m != 'gru1']
    grid = np.arange(0, 1.0001, 0.125)
    res = []
    for w in itertools.product(grid, repeat=len(names)):
        if abs(sum(w) - 1) > 1e-9:
            continue
        P = sum(wi * M[n] for wi, n in zip(w, names))
        res.append((sc(P, k), dict(zip(names, w))))
    res.sort(key=lambda r: -r[0])
    for r in res[:5]:
        print(f'   {r[0]:.3f}  {r[1]}')
    json.dump({'singles': {m: sc(P, k) for m, P in M.items()}, 'top': res[:10]},
              open(ROOT / 'data' / system / 'holdout_005.json', 'w'), indent=1, default=float)
