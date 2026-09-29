"""Reservoir hybrid core (numpy only): seasonal inflow + fouling efficiency + mass balance with spill."""
import numpy as np


def inflow(T, p):
    t = np.arange(1, T + 1, dtype=float)
    return p['a'] + p['b'] * np.sin(2 * np.pi * t / p['P'] + p['ph'])


def simulate(level0, req, irr, eff, inf, p):
    T = len(req)
    L = np.empty(T); O = np.empty(T)
    lev = level0
    for t in range(T):
        out = req[t] * eff[t]
        lev = lev + inf[t] - out - (p['l0'] + p['l1'] * lev) + p['g'] * irr[t]
        if lev > p['cap']:
            out += lev - p['cap']
            lev = p['cap']
        if lev < 0.0:
            out += lev
            lev = 0.0
        L[t] = lev; O[t] = out
    return L, O
