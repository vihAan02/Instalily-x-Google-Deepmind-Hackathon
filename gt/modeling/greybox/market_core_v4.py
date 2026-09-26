"""Market grey-box v4 (v3 + side-specific tax gating, long-only dealer inventory, risk capacity).

Customers are balanced at p* = p0 - pr*rate - pt*tax (rate, tax normalised to [0,1] by their bounds). Sell pressure
(price above p*) and buy pressure (price below p*) are gated separately by the tax. Net pressure passes a 2-stage
order pipeline (commitments survive a policy change) and moves the price at speed vs + vf*n, plus a trend term
gm*n*m. n in [0,1] = investor participation in trend strategies: starts neutral (0) at reset and moves toward
sigmoid(b0 - bt*tax + bm*|m|) (recently successful strategies attract exposure; the tax makes them unattractive).
Executed net selling that the price does not clear accumulates in long dealer inventory I >= 0 (hedged out slowly,
unwound by customer buying); inventory ties up funding and adverse moves on it erode risk capacity R. Depth relaxes
to dmax*R*exp(-ki*I)*(1-kr*rate)/(1+kt*tax). Volume = EMA of base trading (tax-reduced) + gross customer pressure."""

PARAMS = {
    'p0': (80.0, 110.0, 94.0), 'pr': (0.0, 60.0, 30.0), 'pt': (-20.0, 20.0, 0.0), 'w': (0.3, 60.0, 30.0),
    'rho': (0.03, 1.0, 0.25),
    'vs': (0.0, 1.0, 0.1), 'vf': (0.0, 3.0, 1.5),
    'b0': (-6.0, 10.0, 6.0), 'bt': (0.0, 30.0, 15.0), 'bm': (0.0, 40.0, 3.0), 'an': (0.002, 0.5, 0.012),
    'km': (0.002, 0.5, 0.02), 'gm': (0.0, 3.0, 0.8),
    'ts': (-1.0, 1.0, 0.0), 'tb': (-1.0, 1.0, 0.0),
    'kf': (0.0, 1.0, 0.02), 'hedge': (0.0, 0.2, 0.01),
    'dmax': (40.0, 140.0, 95.0), 'kt': (0.0, 5.0, 1.3), 'kr': (-0.5, 0.8, 0.0), 'ad': (0.01, 1.0, 0.12),
    'ki': (0.0, 5.0, 0.8), 'rl': (0.0, 5.0, 0.0), 'rr': (0.0, 0.2, 0.01),
    'v0': (0.5, 4.0, 1.9), 'kvt': (-0.5, 0.9, 0.15), 'kv': (0.0, 6.0, 1.6), 'av': (0.05, 0.9, 0.31),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['p0']
    # price, trend m, participation n, pipeline f1 f2, inventory I, risk R, depth, volume
    return [z + y0[0], z, z, z, z, z, z + 1.0, z + y0[2], z + y0[1]]


def step(x, u, P, xp):
    p, m, n, f1, f2, I, R, D, V = x
    rn, tn = u[0] / 0.1, u[1] / 0.05
    ps = P['p0'] - P['pr'] * rn - P['pt'] * tn
    c = xp.tanh((p - ps) / P['w'])
    c = xp.relu(c) * (1.0 - P['ts'] * tn) - xp.relu(-c) * (1.0 - P['tb'] * tn)
    f2 = f2 + P['rho'] * (f1 - f2)
    f1 = f1 + P['rho'] * (c - f1)
    dp = -(P['vs'] + P['vf'] * n) * f2 + P['gm'] * n * m
    p = p + dp
    m = m + P['km'] * (dp - m)
    n = n + P['an'] * (xp.sigmoid(P['b0'] - P['bt'] * tn + P['bm'] * xp.abs(m)) - n)
    I = xp.relu(I + P['kf'] * f2 - P['hedge'] * I)
    R = R + P['rr'] * (1.0 - R) - P['rl'] * xp.relu(-dp) * I * R
    R = xp.maximum(R, 0.0)
    dt = P['dmax'] * R / (1.0 + P['kt'] * tn) * (1.0 - P['kr'] * rn) * xp.exp(-P['ki'] * I)
    D = D + P['ad'] * (dt - D)
    V = V + P['av'] * (P['v0'] * (1.0 - P['kvt'] * tn) + P['kv'] * xp.abs(f2) - V)
    return [p, m, n, f1, f2, I, R, D, V], [p, V, D]
