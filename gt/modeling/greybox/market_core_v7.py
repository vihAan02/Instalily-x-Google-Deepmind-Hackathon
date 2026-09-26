"""Market grey-box v7: customer stock / buying-power limited price speed (warehouse hypothesis, no investor state).

Customers balance at p* = p0 - pr*rate. Sell pressure (price above p*) is scaled by producer stock Sp (starts half
full, refilled by production, depleted by selling); buy pressure (price below p*) is scaled by consumer buying power
Kc (starts full, refilled by consumption revenue, depleted by buying and by interest on working cash). The tax
gates both sides. Net pressure passes a 2-stage order pipeline and moves the price; a trend term g*m adds momentum.
Dealer inventory I (net selling not cleared) ties up funding and lowers depth; volume = EMA of trading."""

PARAMS = {
    'p0': (85.0, 105.0, 95.0), 'pr': (0.0, 60.0, 30.0), 'w': (0.3, 60.0, 10.0),
    'rho': (0.03, 1.0, 0.25), 'k': (0.0, 3.0, 0.8),
    'gs': (0.0, 1.2, 0.8), 'gb': (0.0, 1.2, 0.8), 'sp0': (0.0, 1.0, 0.5),
    'gp': (0.0, 0.2, 0.01), 'ds': (0.0, 0.2, 0.01),
    'gc': (0.0, 0.2, 0.01), 'dc': (0.0, 0.2, 0.01), 'dr': (0.0, 0.1, 0.005),
    'km': (0.002, 0.5, 0.05), 'gm': (0.0, 1.0, 0.3),
    'kf': (0.0, 1.0, 0.02), 'hedge': (0.0, 0.2, 0.013),
    'dmax': (40.0, 140.0, 95.0), 'kt': (0.0, 5.0, 1.3), 'ad': (0.01, 1.0, 0.12), 'ki': (0.0, 5.0, 0.8),
    'v0': (0.5, 4.0, 1.9), 'kvt': (-0.5, 0.9, 0.15), 'kv': (0.0, 6.0, 1.6), 'av': (0.05, 0.9, 0.31),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['p0']
    # price, trend m, producer stock Sp, consumer buying power Kc, pipeline f1 f2, inventory I, depth, volume
    return [z + y0[0], z, z + P['sp0'], z + 1.0, z, z, z, z + y0[2], z + y0[1]]


def step(x, u, P, xp):
    p, m, Sp, Kc, f1, f2, I, D, V = x
    rn, tn = u[0] / 0.1, u[1] / 0.05
    ps = P['p0'] - P['pr'] * rn
    c = xp.tanh((p - ps) / P['w'])
    s = xp.relu(c) * Sp * xp.relu(1.0 - P['gs'] * tn)
    b = xp.relu(-c) * Kc * xp.relu(1.0 - P['gb'] * tn)
    f2 = f2 + P['rho'] * (f1 - f2)
    f1 = f1 + P['rho'] * (s - b - f1)
    dp = -P['k'] * f2 + P['gm'] * m
    p = p + dp
    m = m + P['km'] * (dp - m)
    Sp = Sp + P['gp'] * (1.0 - Sp) - P['ds'] * s
    Kc = Kc + P['gc'] * (1.0 - Kc) - P['dc'] * b - P['dr'] * rn * Kc
    Sp = xp.maximum(Sp, 0.0); Kc = xp.maximum(Kc, 0.0)
    I = I + P['kf'] * f2 - P['hedge'] * I
    dt = P['dmax'] / (1.0 + P['kt'] * tn) * xp.exp(-P['ki'] * xp.abs(I))
    D = D + P['ad'] * (dt - D)
    V = V + P['av'] * (P['v0'] * (1.0 - P['kvt'] * tn) + P['kv'] * xp.abs(f2) - V)
    return [p, m, Sp, Kc, f1, f2, I, D, V], [p, V, D]
