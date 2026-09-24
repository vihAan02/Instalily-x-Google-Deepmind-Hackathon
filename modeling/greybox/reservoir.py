"""Reservoir hybrid model: fit + leave-one-run-out CV + build submission.

  python modeling/greybox/reservoir.py cv
  python modeling/greybox/reservoir.py build
"""
import shutil, sys, warnings
from pathlib import Path
import numpy as np
import joblib
from scipy.optimize import curve_fit, least_squares
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
for p in ('tools', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma, score  # noqa
import fmcore  # noqa
import reservoir_core as core  # noqa
from fm import fit as fm_fit, predict_run as fm_predict  # noqa

SYSTEM = 'reservoir'
OBS = ['level', 'inflow', 'outflow', 'quality']


def arrays(r):
    A = {k: np.array([a[k] for a in r['actions']]) for k in r['actions'][0]}
    Y = {k: np.array([o[k] for o in r['observations']]) for k in OBS}
    return A, Y


def fit_inflow(runs):
    t = np.concatenate([np.arange(1, len(r['observations']) + 1) for r in runs]).astype(float)
    y = np.concatenate([arrays(r)[1]['inflow'] for r in runs])
    f = lambda t, a, b, P, ph: a + b * np.sin(2 * np.pi * t / P + ph)
    (a, b, P, ph), _ = curve_fit(f, t, y, p0=[11.4, 2.2, 67.7, 0.0])
    return {'a': a, 'b': b, 'P': P, 'ph': ph}


def eff_features(spec, r):
    controls = list(spec['bounds'])
    u = fmcore.normalize_actions(r['actions'], controls, spec['bounds'])
    u_ref = fmcore.normalize_actions([spec['recovery']], controls, spec['bounds'])[0]
    y0n = np.zeros(len(OBS))
    return fmcore.features(u, y0n, u_ref)


def fit_eff(spec, runs):
    X, y = [], []
    for r in runs:
        A, Y = arrays(r)
        req = A['release_rate'] + A['irrigation_allocation']
        lev_prev = np.concatenate([[r['initial']['level']], Y['level'][:-1]])
        m = (req > 0.5) & (lev_prev < 900)
        X.append(eff_features(spec, r)[m]); y.append(np.clip(Y['outflow'][m] / req[m], 0, 1.05))
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                         loss='absolute_error').fit(np.vstack(X), np.concatenate(y))


def fit_balance(spec, runs, pin, effm):
    def resid(theta):
        p = dict(pin, l0=theta[0], l1=theta[1], g=theta[2], cap=theta[3])
        out = []
        for r in runs:
            A, Y = arrays(r)
            req = A['release_rate'] + A['irrigation_allocation']
            eff = np.clip(effm.predict(eff_features(spec, r)), 0, 1.05)
            L, O = core.simulate(r['initial']['level'], req, A['irrigation_allocation'], eff, core.inflow(len(req), pin), p)
            out.append((L - Y['level']) / 50.0); out.append((O - Y['outflow']) / 2.0)
        return np.concatenate(out)
    sol = least_squares(resid, [0.45, 0.00126, 0.05, 940.0], loss='soft_l1', f_scale=0.5)
    return dict(pin, l0=sol.x[0], l1=sol.x[1], g=sol.x[2], cap=sol.x[3])


def train(spec, runs):
    pin = fit_inflow(runs)
    effm = fit_eff(spec, runs)
    p = fit_balance(spec, runs, pin, effm)
    obs_all = np.array([[o[k] for k in OBS] for r in runs for o in r['observations']])
    center, scale = obs_all.mean(0), np.maximum(obs_all.std(0), 1e-9)
    qm = fm_fit(spec, runs, 'hgb', center, scale)
    return {'p': p, 'effm': effm, 'qm': qm, 'center': center, 'scale': scale}


def forecast(spec, m, r):
    A, _ = arrays(r)
    req = A['release_rate'] + A['irrigation_allocation']
    T = len(req)
    eff = np.clip(m['effm'].predict(eff_features(spec, r)), 0, 1.05)
    inf = core.inflow(T, m['p'])
    L, O = core.simulate(r['initial']['level'], req, A['irrigation_allocation'], eff, inf, m['p'])
    Q = fm_predict(m['qm'], spec, r, m['center'], m['scale'])[:, OBS.index('quality')]
    return np.column_stack([L, inf, O, Q])


def cv():
    spec = load_specs()[SYSTEM]; runs = load_runs(SYSTEM); sigma = proxy_sigma(SYSTEM, OBS)
    scores = []
    for i, test in enumerate(runs):
        train_runs = [r for j, r in enumerate(runs) if j != i]
        m = train(spec, train_runs)
        P = forecast(spec, m, test)
        Y = np.array([[o[k] for k in OBS] for o in test['observations']])
        s, per = score(P, Y, sigma); scores.append(s)
        print(test['file'], round(s, 3), {k: round(v, 3) for k, v in per.items()}, {k: round(float(v), 4) for k, v in m['p'].items()})
    print('mean', round(float(np.mean(scores)), 3), '(v1 M1 local 0.705)')


if __name__ == '__main__':
    cv() if sys.argv[1] == 'cv' else None


def build():
    spec = load_specs()[SYSTEM]; runs = load_runs(SYSTEM)
    m = train(spec, runs)
    controls = list(spec['bounds'])
    payload = {'family': SYSTEM, 'observables': OBS, 'controls': controls, 'bounds': spec['bounds'],
               'u_ref': fmcore.normalize_actions([spec['recovery']], controls, spec['bounds'])[0].tolist(),
               'p': {k: float(v) for k, v in m['p'].items()}, 'effm': m['effm'], 'qm': m['qm'],
               'center': m['center'].tolist(), 'scale': m['scale'].tolist(), 'trained_on': [r['file'] for r in runs]}
    out = ROOT / 'submission' / SYSTEM
    for f in out.glob('*'):
        if f.is_file():
            f.unlink()
    joblib.dump(payload, out / 'model.joblib', compress=3)
    shutil.copy(ROOT / 'modeling' / 'fmcore.py', out / 'fmcore.py')
    shutil.copy(ROOT / 'modeling' / 'greybox' / 'reservoir_core.py', out / 'reservoir_core.py')
    shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_reservoir.py', out / 'predict.py')
    print('built', out, m['p'])


if __name__ == '__main__' and sys.argv[1] == 'build':
    build()
