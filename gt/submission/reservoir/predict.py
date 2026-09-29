"""Reservoir forecaster: physical mass balance for level / inflow / outflow, GRU seed ensemble for quality.

Mass balance (one tick = one day), parameters in phys.json:
  inflow_t  = a + b*sin(2*pi*t/P + ph) + kL*(L_{t-1} - 600)/100          (seasonal river supply anchored at reset,
              [+ kd*EMA(depth) + kr*EMA(release/10) + ko*EMA(outflow/10)]   small level feedback, optional slow
                                                                          return terms with time constant itau)
  capacity  = c0 + c1*sqrt(L_{t-1})                                        (outlet capacity grows with head)
  outflow_t = min(release_t + irrigation_t, capacity)
  L_t       = L_{t-1} + inflow_t - outflow_t - (l0 + l1*L_{t-1}) + g*R_t  (losses; irrigation return R = EMA of
                                                                          irrigation with time constant rtau, if set)
  spill: L_t > cap -> the excess leaves as outflow and L_t = cap; L_t < 0 -> outflow reduced, L_t = 0.
If phys.json holds a list of parameter sets, level / inflow / outflow are the mean of their simulations.
Quality = mean of the GRU seeds (same bundle and clip range as the v13b peak model).
Pure numerical (numpy/joblib); no network, simulator or model calls."""
import importlib.util, json
from pathlib import Path
import numpy as np
import joblib

_HERE = Path(__file__).resolve().parent
_STATE = {}
OBS = ['level', 'inflow', 'outflow', 'quality']


def _mod(name):
    spec = importlib.util.spec_from_file_location('_gtp_' + name, _HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load():
    if not _STATE:
        _STATE['gru'] = _mod('grucore')
        _STATE['g'] = joblib.load(_HERE / 'gru.joblib')
        _STATE['p'] = json.loads((_HERE / 'phys.json').read_text())
    return _STATE


def _ema(x, a, init):
    out = np.empty(len(x)); e = init
    for k in range(len(x)):
        e = a * e + (1 - a) * x[k]; out[k] = e
    return out


def simulate(p, level0, A):
    """A: T x 4 raw actions (release_rate, irrigation_allocation, withdrawal_depth, aeration)."""
    T = len(A)
    t = np.arange(1, T + 1, dtype=float)
    seas = p['a'] + p['b'] * np.sin(2 * np.pi * t / p['P'] + p['ph'])
    if p.get('b2'):
        seas = seas + p['b2'] * np.sin(4 * np.pi * t / p['P'] + p['ph2'])
    rel, irr, aer = A[:, 0], A[:, 1], A[:, 3]
    req = rel + irr
    ai = np.exp(-1.0 / p.get('itau', 100.0))
    for key, col, init, sc in (('kd', 2, 0.0, 1.0), ('ki', 1, 0.0, 1.0), ('kr', 0, 2.0, 0.1)):
        if p.get(key):
            seas = seas + p[key] * _ema(A[:, col] * sc, ai, init * sc)
    kL = p.get('kL', 0.0)
    fouling = 'fmax' in p
    F = 0.0
    af = np.exp(-1.0 / p['ftau']) if fouling else 0.0
    ar = np.exp(-1.0 / p['rtau']) if p.get('rtau') else 0.0
    R = 0.0
    ko = p.get('ko', 0.0); Eo = 0.2
    L = np.empty(T); I = np.empty(T); O = np.empty(T)
    lev = float(level0)
    for k in range(T):
        inf = seas[k] + kL * (lev - 600.0) / 100.0 + ko * Eo
        capo = p['c0'] + p['c1'] * np.sqrt(max(lev, 0.0))
        if fouling:
            F = af * F + (1 - af) * p['fmax'] * (1.0 - p['fa'] * aer[k])
            capo *= (1.0 - F)
        out = min(req[k], max(capo, 0.0))
        R = ar * R + (1 - ar) * irr[k]
        lev = lev + inf - out - (p['l0'] + p['l1'] * lev) + p['g'] * R
        if lev > p['cap']:
            out += lev - p['cap']; lev = p['cap']
        if lev < 0.0:
            out += lev; lev = 0.0
        L[k] = lev; I[k] = inf; O[k] = out
        Eo = ai * Eo + (1 - ai) * out / 10.0
    return L, I, O


def predict(initial, interventions, context):
    st = _load(); g = st['g']; p = st['p']
    if len(interventions) == 0:
        return []
    controls, bounds = g['controls'], g['bounds']
    raw = np.array([[float(a[c]) for c in controls] for a in interventions], dtype=float)
    lo_b = np.array([bounds[c][0] for c in controls]); hi_b = np.array([bounds[c][1] for c in controls])
    raw = np.clip(np.where(np.isfinite(raw), raw, lo_b), lo_b, hi_b)
    center, scale = np.asarray(g['center']), np.asarray(g['scale'])
    y0 = np.array([float(initial.get(k, c)) for k, c in zip(OBS, center)])
    y0 = np.where(np.isfinite(y0), y0, center)
    capmax = max(q['cap'] for q in (p if isinstance(p, list) else [p]))
    level0 = float(np.clip(y0[0], 0.0, capmax))
    order = [controls.index(c) for c in ('release_rate', 'irrigation_allocation', 'withdrawal_depth', 'aeration')]
    sims = [simulate(q, level0, raw[:, order]) for q in (p if isinstance(p, list) else [p])]
    L, I, O = (np.mean([s_[j] for s_ in sims], axis=0) for j in range(3))
    u = (raw - lo_b) / np.where(hi_b > lo_b, hi_b - lo_b, 1.0)
    G = center + scale * np.mean([st['gru'].run(sd, (y0 - center) / scale, u) for sd in g['sds']], axis=0)
    lo, hi = np.asarray(g['lo']), np.asarray(g['hi'])
    Q = np.clip(np.where(np.isfinite(G[:, 3]), G[:, 3], center[3]), lo[3], hi[3])
    Y = np.column_stack([L, I, O, Q])
    Y = np.where(np.isfinite(Y), Y, center)
    Y[:, 0] = np.clip(Y[:, 0], 0.0, capmax); Y[:, 2] = np.maximum(Y[:, 2], 0.0)
    return [dict(zip(OBS, row)) for row in Y.tolist()]
