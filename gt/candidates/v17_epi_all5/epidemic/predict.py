"""Weighted mixture forecaster: M1 fading-memory trees, GRU state model and/or a grey-box physical model.
Pure numerical (numpy/scipy/sklearn/joblib); no network, simulator or model calls."""
import importlib.util
from pathlib import Path
import numpy as np
import joblib

_HERE = Path(__file__).resolve().parent
_STATE = {}


def _mod(name):
    spec = importlib.util.spec_from_file_location('_gt_' + name, _HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load():
    if not _STATE:
        m = joblib.load(_HERE / 'model.joblib')
        _STATE['m'] = m
        _STATE['fm'] = _mod('fmcore')
        if any(mem['type'] == 'gru' for mem in m['members']):
            _STATE['gru'] = _mod('grucore')
        if any(mem['type'] == 'gb' for mem in m['members']):
            _STATE['xp'] = _mod('xp').NP
            _STATE['core'] = _mod(m['gb_core'])
    return _STATE


def _gb(st, P, y0, interventions, controls, n_obs):
    core, xp = st['core'], st['xp']
    x = core.init_state(y0, P, xp)
    out = np.empty((len(interventions), n_obs))
    for t, a in enumerate(interventions):
        x, y = core.step(x, np.array([float(a[c]) for c in controls]), P, xp)
        out[t] = y
    return out


def predict(initial, interventions, context):
    st = _load(); m = st['m']; fm = st['fm']
    if len(interventions) == 0:
        return []
    obs, controls = m['observables'], m['controls']
    center, scale = np.asarray(m['center']), np.asarray(m['scale'])
    y0 = np.array([float(initial.get(k, c)) for k, c in zip(obs, center)])
    y0n = (y0 - center) / scale
    u = fm.normalize_actions(interventions, controls, m['bounds'])
    X = None
    total = np.zeros((len(interventions), len(obs)))
    wsum = np.zeros(len(obs))
    for mem in m['members']:
        w = np.broadcast_to(np.asarray(mem['weight'], dtype=float), (len(obs),))   # scalar or per-observable
        if not np.any(w > 0):
            continue
        if mem['type'] == 'fm':
            if X is None:
                X = fm.features(u, y0n, np.asarray(m['u_ref']))
            models = mem['models']
            if len(models) == 1 and len(obs) > 1:
                Yn = np.asarray(models[0].predict(X)).reshape(len(X), -1)
            else:
                Yn = np.column_stack([mm.predict(X) for mm in models])
            Y = center + scale * Yn
        elif mem['type'] == 'gru':
            Y = center + scale * np.mean([st['gru'].run(sd, y0n, u) for sd in mem['sds']], axis=0)
        else:   # grey-box; a list of parameter sets = seed ensemble of fits, averaged
            plist = mem['params'] if isinstance(mem['params'], list) else [mem['params']]
            Y = np.mean([_gb(st, P, y0, interventions, controls, len(obs)) for P in plist], axis=0)
        Y = np.where(np.isfinite(Y), Y, center)
        total += w * Y; wsum += w
    Y = total / np.where(wsum > 0, wsum, 1.0)
    Y = np.clip(Y, np.asarray(m['lo']), np.asarray(m['hi']))
    return [dict(zip(obs, row)) for row in Y.tolist()]
