"""M1 fading-memory forecaster. Pure numerical: no network, simulator or model calls."""
import importlib.util
from pathlib import Path
import numpy as np
import joblib

_HERE = Path(__file__).resolve().parent
_STATE = {}


def _load():
    if not _STATE:
        spec = importlib.util.spec_from_file_location('_gt_fmcore', _HERE / 'fmcore.py')
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        _STATE['core'] = core
        _STATE['model'] = joblib.load(_HERE / 'model.joblib')
    return _STATE['core'], _STATE['model']


def predict(initial, interventions, context):
    core, m = _load()
    obs, controls = m['observables'], m['controls']
    center, scale = np.asarray(m['center']), np.asarray(m['scale'])
    if len(interventions) == 0:
        return []
    u = core.normalize_actions(interventions, controls, m['bounds'])
    y0 = np.array([float(initial.get(k, c)) for k, c in zip(obs, center)])
    y0n = (y0 - center) / scale
    X = core.features(u, y0n, np.asarray(m['u_ref']))
    preds = []
    for kind in m['kinds']:
        models = m['models'][kind]
        if len(models) == 1 and len(obs) > 1:
            preds.append(np.asarray(models[0].predict(X)).reshape(len(X), -1))
        else:
            preds.append(np.column_stack([mm.predict(X) for mm in models]))
    Y = center + scale * np.mean(preds, axis=0)
    Y = np.clip(Y, np.asarray(m['lo']), np.asarray(m['hi']))
    Y = np.where(np.isfinite(Y), Y, center)
    return [dict(zip(obs, row)) for row in Y.tolist()]
