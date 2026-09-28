"""Fading-memory features shared by training and the submitted predict.py (numpy/scipy only)."""
import numpy as np
from scipy.signal import lfilter

CTRL_TAUS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0)
TIME_TAUS = (5.0, 20.0, 80.0, 300.0)


def normalize_actions(interventions, controls, bounds):
    lo = np.array([bounds[c][0] for c in controls], dtype=float)
    hi = np.array([bounds[c][1] for c in controls], dtype=float)
    u = np.array([[a[c] for c in controls] for a in interventions], dtype=float)
    return (u - lo) / np.where(hi > lo, hi - lo, 1.0)


def ema(u, tau, init):
    a = np.exp(-1.0 / tau)
    out = np.empty_like(u)
    for j in range(u.shape[1]):
        out[:, j], _ = lfilter([1.0 - a], [1.0, -a], u[:, j], zi=[a * init[j]])
    return out


def features(u, y0n, u_ref):
    """u: T x C normalized actions; y0n: O normalized initial obs; u_ref: C normalized reference action."""
    T = u.shape[0]
    t = np.arange(1, T + 1, dtype=float)[:, None]
    cols = [u]
    for tau in CTRL_TAUS:
        cols.append(ema(u, tau, u_ref))
    decay = np.hstack([np.exp(-t / tau) for tau in TIME_TAUS])
    cols.append(decay)
    cols.append(np.repeat(y0n[None, :], T, axis=0))
    for k in range(decay.shape[1]):
        cols.append(decay[:, k:k + 1] * y0n[None, :])
    return np.hstack(cols)
