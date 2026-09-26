"""Market grey-box v5 (v3 simplified: no tax shift of p*, no rate term in depth, no risk-capacity state): balance price + committed customer pressure + adaptive trend-investor participation.

Customers are balanced at p* = p0 - pr*rate - pt*tax (rate, tax normalised to [0,1] by their bounds). Their net
sell pressure c = tanh((p - p*)/w) passes a 2-stage order pipeline (preparation, execution; commitments are not
cancelled by a new policy) and moves the price at speed vs + vf*n, where n in [0,1] is investor participation in
trend strategies: it starts neutral (0) at reset and moves toward sigmoid(b0 - bt*tax + bm*|recent trend|), i.e.
investors join strategies that were recently successful and the transaction tax makes them unattractive.
Unabsorbed pressure accumulates in dealer inventory I (hedged out slowly), tying up funding: depth relaxes to
dmax*R/(1+kt*tax)*(1-kr*rate)/(1+ki*|I|), where risk capacity R is eroded by adverse moves on long inventory.
Volume is an EMA of base trading (reduced by tax) plus executed customer pressure."""

PARAMS = {
    'p0': (80.0, 110.0, 94.0), 'pr': (0.0, 60.0, 30.0), 'w': (0.3, 80.0, 30.0),
    'rho': (0.03, 1.0, 0.2),
    'vs': (0.0, 1.0, 0.1), 'vf': (0.0, 4.0, 1.7),
    'b0': (-6.0, 12.0, 6.0), 'bt': (0.0, 40.0, 15.0), 'bm': (0.0, 60.0, 3.0), 'an': (0.002, 0.5, 0.015),
    'km': (0.001, 0.5, 0.01), 'gm': (0.0, 5.0, 1.0),
    'kf': (0.0, 1.0, 0.02), 'hedge': (0.0, 0.2, 0.013),
    'dmax': (40.0, 140.0, 95.0), 'kt': (0.0, 5.0, 1.3), 'ad': (0.01, 1.0, 0.12),
    'ki': (0.0, 5.0, 0.8),
    'v0': (0.5, 4.0, 1.9), 'kvt': (-0.5, 0.9, 0.15), 'kv': (0.0, 6.0, 1.6), 'av': (0.05, 0.9, 0.31),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['p0']
    # price, trend m, participation n, pipeline f1 f2, inventory I, risk R, depth, volume
    return [z + y0[0], z, z, z, z, z, z + y0[2], z + y0[1]]


def step(x, u, P, xp):
    p, m, n, f1, f2, I, D, V = x
    rn, tn = u[0] / 0.1, u[1] / 0.05
    ps = P['p0'] - P['pr'] * rn
    c = xp.tanh((p - ps) / P['w'])
    f2 = f2 + P['rho'] * (f1 - f2)
    f1 = f1 + P['rho'] * (c - f1)
    dp = -(P['vs'] + P['vf'] * n) * f2 + P['gm'] * n * m
    p = p + dp
    m = m + P['km'] * (dp - m)
    n = n + P['an'] * (xp.sigmoid(P['b0'] - P['bt'] * tn + P['bm'] * xp.abs(m)) - n)
    I = I + P['kf'] * f2 - P['hedge'] * I
    dt = P['dmax'] / (1.0 + P['kt'] * tn) * xp.exp(-P['ki'] * xp.abs(I))
    D = D + P['ad'] * (dt - D)
    V = V + P['av'] * (P['v0'] * (1.0 - P['kvt'] * tn) + P['kv'] * xp.abs(f2) - V)
    return [p, m, n, f1, f2, I, D, V], [p, V, D]
