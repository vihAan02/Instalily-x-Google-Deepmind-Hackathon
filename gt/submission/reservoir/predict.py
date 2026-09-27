"""Reservoir: the v1.1 hybrid (seasonal inflow + mass balance + tree quality), with selected observables blended
with a GRU seed ensemble. Pure numerical (numpy/scipy/sklearn/joblib)."""
import importlib.util
from pathlib import Path
import numpy as np
import joblib

_HERE = Path(__file__).resolve().parent
_STATE = {}


def _mod(name):
    spec = importlib.util.spec_from_file_location('_gtr_' + name, _HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load():
    if not _STATE:
        _STATE['hyb'] = _mod('hybrid')
        _STATE['gru'] = _mod('grucore')
        _STATE['fm'] = _mod('fmcore')
        _STATE['g'] = joblib.load(_HERE / 'gru.joblib')
    return _STATE


def predict(initial, interventions, context):
    st = _load(); g = st['g']
    base = st['hyb'].predict(initial, interventions, context)
    if not base:
        return base
    obs = g['observables']
    H = np.array([[d[k] for k in obs] for d in base])
    center, scale = np.asarray(g['center']), np.asarray(g['scale'])
    y0 = np.array([float(initial.get(k, c)) for k, c in zip(obs, center)])
    u = st['fm'].normalize_actions(interventions, g['controls'], g['bounds'])
    G = center + scale * np.mean([st['gru'].run(sd, (y0 - center) / scale, u) for sd in g['sds']], axis=0)
    w = np.asarray(g['w_gru'])                      # per-observable GRU weight
    Y = (1 - w) * H + w * np.where(np.isfinite(G), G, H)
    Y = np.clip(Y, np.asarray(g['lo']), np.asarray(g['hi']))
    return [dict(zip(obs, row)) for row in Y.tolist()]
