"""Numpy inference for the M2 GRU (matches torch.nn.GRUCell + encoder + linear readout)."""
import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def run(sd, y0n, u):
    h = np.tanh(sd['enc.2.weight'] @ np.tanh(sd['enc.0.weight'] @ y0n + sd['enc.0.bias']) + sd['enc.2.bias'])
    Wih, Whh, bih, bhh = sd['cell.weight_ih'], sd['cell.weight_hh'], sd['cell.bias_ih'], sd['cell.bias_hh']
    H = h.shape[0]
    gi_all = u @ Wih.T + bih          # T x 3H, precomputed
    Wo, bo = sd['out.weight'], sd['out.bias']
    out = np.empty((u.shape[0], Wo.shape[0]))
    for t in range(u.shape[0]):
        gi = gi_all[t]
        gh = Whh @ h + bhh
        r = _sig(gi[:H] + gh[:H])
        z = _sig(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h = (1.0 - z) * n + z * h
        out[t] = Wo @ h + bo
    return out
