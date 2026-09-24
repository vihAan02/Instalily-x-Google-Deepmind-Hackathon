"""Grey-box forecaster: fitted physical-style state model rolled forward from the initial observation."""
import importlib.util
import json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_STATE = {}


def _mod(name):
    spec = importlib.util.spec_from_file_location('_gt_' + name, _HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load():
    if not _STATE:
        cfg = json.loads((_HERE / 'greybox.json').read_text())
        _STATE['cfg'] = cfg
        _STATE['xp'] = _mod('xp').NP
        _STATE['core'] = _mod(cfg['core'])
    return _STATE['cfg'], _STATE['xp'], _STATE['core']


def predict(initial, interventions, context):
    cfg, xp, core = _load()
    obs, controls, P = cfg['observables'], cfg['controls'], cfg['params']
    lo, hi, fallback = np.asarray(cfg['lo']), np.asarray(cfg['hi']), np.asarray(cfg['center'])
    y0 = np.array([float(initial.get(k, c)) for k, c in zip(obs, fallback)])
    x = core.init_state(y0, P, xp)
    out = np.empty((len(interventions), len(obs)))
    for t, a in enumerate(interventions):
        u = np.array([float(a[c]) for c in controls])
        x, y = core.step(x, u, P, xp)
        out[t] = y
    out = np.where(np.isfinite(out), out, fallback)
    out = np.clip(out, lo, hi)
    return [dict(zip(obs, row)) for row in out.tolist()]
