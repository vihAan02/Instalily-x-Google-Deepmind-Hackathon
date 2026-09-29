"""Blend of complete forecasters: each subfolder holds its own predict.py (and files); outputs are averaged with
per-observable weights from blend.json: {"parts": [{"dir": "a", "w": 0.5 or {obs: w}}, ...]}.
Pure numerical (numpy/scipy/sklearn/joblib); no network, simulator or model calls."""
import importlib.util, json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_STATE = {}


def _load():
    if not _STATE:
        cfg = json.loads((_HERE / 'blend.json').read_text())
        parts = []
        for i, p in enumerate(cfg['parts']):
            spec = importlib.util.spec_from_file_location(f'_gt_blend_{i}', _HERE / p['dir'] / 'predict.py')
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            parts.append((mod, p['w']))
        _STATE['parts'] = parts
    return _STATE


def predict(initial, interventions, context):
    parts = _load()['parts']
    if len(interventions) == 0:
        return []
    obs = list(context['observables']) if context and 'observables' in context else list(initial)
    total = np.zeros((len(interventions), len(obs)))
    wsum = np.zeros(len(obs))
    for mod, w in parts:
        wv = np.array([float(w.get(k, 0.0)) if isinstance(w, dict) else float(w) for k in obs])
        if not np.any(wv > 0):
            continue
        out = mod.predict(dict(initial), [dict(a) for a in interventions], context)
        Y = np.array([[float(d[k]) for k in obs] for d in out])
        total += wv * Y; wsum += wv
    Y = total / np.where(wsum > 0, wsum, 1.0)
    return [dict(zip(obs, row)) for row in Y.tolist()]
