"""Market forecaster: the live v4 GRU seed ensemble (runs 001-004) until the first rate-only step (interest rate on
while the transaction tax is ~off), then the same seeds after an anchored fine-tune on runs 001-006 (which contain the
rate-only regime). Before that step the forecast is exactly v4. Pure numpy/joblib; no network, simulator or model calls.
"""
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
        _STATE['m'] = joblib.load(_HERE / 'model.joblib')
        _STATE['fm'] = _mod('fmcore')
        _STATE['gru'] = _mod('grucore')
    return _STATE


def predict(initial, interventions, context):
    st = _load(); m = st['m']
    if len(interventions) == 0:
        return []
    obs, controls = m['observables'], m['controls']
    center, scale = np.asarray(m['center']), np.asarray(m['scale'])
    y0 = np.array([float(initial.get(k, c)) for k, c in zip(obs, center)])
    y0n = (y0 - center) / scale
    u = st['fm'].normalize_actions(interventions, controls, m['bounds'])

    def ens(sds):
        return center + scale * np.mean([st['gru'].run(sd, y0n, u) for sd in sds], axis=0)

    Y = ens(m['sds_base'])
    g = m['gate']
    hit = np.nonzero((u[:, g['on_idx']] > g['on']) & (u[:, g['off_idx']] < g['off']))[0]
    if len(hit):
        t0 = int(hit[0])
        Y[t0:] = ens(m['sds_after'])[t0:]
    Y = np.where(np.isfinite(Y), Y, center)
    Y = np.clip(Y, np.asarray(m['lo']), np.asarray(m['hi']))
    return [dict(zip(obs, row)) for row in Y.tolist()]
