"""Ensemble forecaster: average of member models (M1 fading-memory and/or M2 GRU)."""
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
        _STATE['fm'] = _mod('fmcore')
        _STATE['gru'] = _mod('grucore')
        _STATE['m'] = joblib.load(_HERE / 'model.joblib')
    return _STATE['fm'], _STATE['gru'], _STATE['m']


def predict(initial, interventions, context):
    fm, gru, m = _load()
    if len(interventions) == 0:
        return []
    obs, controls = m['observables'], m['controls']
    center, scale = np.asarray(m['center']), np.asarray(m['scale'])
    u = fm.normalize_actions(interventions, controls, m['bounds'])
    y0 = np.array([float(initial.get(k, c)) for k, c in zip(obs, center)])
    y0n = (y0 - center) / scale
    preds, weights = [], []
    if m.get('fm_kinds'):
        X = fm.features(u, y0n, np.asarray(m['u_ref']))
        fp = []
        for kind in m['fm_kinds']:
            models = m['fm_models'][kind]
            if len(models) == 1 and len(obs) > 1:
                fp.append(np.asarray(models[0].predict(X)).reshape(len(X), -1))
            else:
                fp.append(np.column_stack([mm.predict(X) for mm in models]))
        preds.append(np.mean(fp, axis=0)); weights.append(m['w_fm'])
    for sd in m.get('gru_sds', []):
        preds.append(gru.run(sd, y0n, u)); weights.append(m['w_gru'] / len(m['gru_sds']))
    w = np.asarray(weights) / np.sum(weights)
    Yn = np.tensordot(w, np.asarray(preds), axes=1)
    Y = center + scale * Yn
    Y = np.clip(Y, np.asarray(m['lo']), np.asarray(m['hi']))
    Y = np.where(np.isfinite(Y), Y, center)
    return [dict(zip(obs, row)) for row in Y.tolist()]
