"""M1: fading-memory regression. Leave-one-run-out CV and fitting.

  python modeling/fm.py cv [systems...]
"""
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT / 'modeling'))
from specs import SYSTEMS, load_specs  # noqa: E402
from score import load_runs, proxy_sigma, score  # noqa: E402
import fmcore  # noqa: E402


def prep(spec, run, center, scale):
    controls = list(spec['bounds'])
    obs = list(spec['observables'])
    u = fmcore.normalize_actions(run['actions'], controls, spec['bounds'])
    u_ref = fmcore.normalize_actions([spec['recovery']], controls, spec['bounds'])[0]
    y0n = (np.array([run['initial'][k] for k in obs]) - center) / scale
    X = fmcore.features(u, y0n, u_ref)
    Y = (np.array([[o[k] for k in obs] for o in run['observations']]) - center) / scale
    return X, Y


def make_model(kind):
    if kind == 'ridge':
        return lambda: Ridge(alpha=1.0)
    if kind == 'hgb':
        return lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                     min_samples_leaf=20, l2_regularization=1.0, loss='absolute_error')
    if kind == 'et':
        return lambda: ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, n_jobs=2, random_state=0)
    raise ValueError(kind)


def fit(spec, runs, kind, center, scale):
    XS, YS = zip(*[prep(spec, r, center, scale) for r in runs])
    X, Y = np.vstack(XS), np.vstack(YS)
    factory = make_model(kind)
    if kind == 'et':
        m = factory().fit(X, Y); return [m]
    return [factory().fit(X, Y[:, j]) for j in range(Y.shape[1])]


def predict_run(models, spec, run, center, scale):
    X, _ = prep(spec, run, center, scale)
    if len(models) == 1 and len(spec['observables']) > 1:
        Yn = models[0].predict(X)
    else:
        Yn = np.column_stack([m.predict(X) for m in models])
    return center + scale * Yn


def cv(system, kinds=('ridge', 'hgb', 'et')):
    spec = load_specs()[system]
    obs = list(spec['observables'])
    runs = load_runs(system)
    sigma = proxy_sigma(system, obs)
    allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
    center, scale = allv.mean(axis=0), np.maximum(allv.std(axis=0), 1e-9)
    res = {'persist': [], 'mean': []}
    for kind in kinds:
        res[kind] = []
    for i, test in enumerate(runs):
        train = [r for j, r in enumerate(runs) if j != i]
        truth = np.array([[o[k] for k in obs] for o in test['observations']])
        persist = np.repeat(np.array([[test['initial'][k] for k in obs]]), len(truth), axis=0)
        res['persist'].append(score(persist, truth, sigma)[0])
        tr = np.array([[o[k] for k in obs] for r in train for o in r['observations']])
        res['mean'].append(score(np.repeat(np.median(tr, axis=0)[None], len(truth), axis=0), truth, sigma)[0])
        oof = ROOT / 'data' / system / 'oof'; oof.mkdir(exist_ok=True)
        for kind in kinds:
            models = fit(spec, train, kind, center, scale)
            P = predict_run(models, spec, test, center, scale)
            np.save(oof / f'fm_{kind}_{test["file"].replace(".json", "")}.npy', P)
            res[kind].append(score(P, truth, sigma)[0])
    return {k: (float(np.mean(v)), [round(x, 3) for x in v]) for k, v in res.items()}


if __name__ == '__main__':
    systems = sys.argv[2:] or SYSTEMS
    for s in systems:
        r = cv(s)
        print(f'{s:17s} ' + '  '.join(f'{k}={v[0]:.3f}{v[1]}' for k, v in r.items()), flush=True)
