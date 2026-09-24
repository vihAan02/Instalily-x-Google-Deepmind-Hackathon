"""Reservoir hybrid forecaster: seasonal inflow, learned screen-fouling efficiency, mass balance with spill."""
import importlib.util
from pathlib import Path
import numpy as np
import joblib

_HERE = Path(__file__).resolve().parent
_STATE = {}
OBS = ['level', 'inflow', 'outflow', 'quality']


def _mod(name):
    spec = importlib.util.spec_from_file_location('_gt_' + name, _HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load():
    if not _STATE:
        _STATE['fm'] = _mod('fmcore')
        _STATE['core'] = _mod('reservoir_core')
        _STATE['m'] = joblib.load(_HERE / 'model.joblib')
    return _STATE['fm'], _STATE['core'], _STATE['m']


def predict(initial, interventions, context):
    fm, core, m = _load()
    if len(interventions) == 0:
        return []
    controls, bounds = m['controls'], m['bounds']
    center, scale = np.asarray(m['center']), np.asarray(m['scale'])
    u = fm.normalize_actions(interventions, controls, bounds)
    u_ref = np.asarray(m['u_ref'])
    rel = np.array([float(a['release_rate']) for a in interventions])
    irr = np.array([float(a['irrigation_allocation']) for a in interventions])
    req = rel + irr
    T = len(req)
    eff = np.clip(m['effm'].predict(fm.features(u, np.zeros(len(OBS)), u_ref)), 0.0, 1.05)
    inf = core.inflow(T, m['p'])
    level0 = float(initial.get('level', center[0]))
    L, O = core.simulate(level0, req, irr, eff, inf, m['p'])
    y0 = np.array([float(initial.get(k, c)) for k, c in zip(OBS, center)])
    Xq = fm.features(u, (y0 - center) / scale, u_ref)
    Q = center[3] + scale[3] * m['qm'][3].predict(Xq)
    Y = np.column_stack([L, inf, O, np.clip(Q, 0.0, 1.0)])
    Y = np.where(np.isfinite(Y), Y, center)
    return [dict(zip(OBS, row)) for row in Y.tolist()]
