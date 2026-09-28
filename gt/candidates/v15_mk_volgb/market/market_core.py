"""Market grey-box (= market_core_v12). Observables: price, volume, depth. Controls: interest_rate, transaction_tax.

Price: customers balance at p* = p0 - pr*rate - pt*tax (controls normalised by their upper bounds). Net customer
sell pressure c = tanh((p - p*)/w) passes a 2-stage order pipeline (preparation -> execution; commitments are not
cancelled by a new policy) and moves the price at speed vs + vf*n, plus a trend term gm*n*m (m = EMA of price
changes). n in [0,1] is investor participation in trend strategies: neutral (0) at reset, relaxing (rate an)
toward sigmoid(b0 - bt*tax + bm*|m|) - recently successful (trending) strategies attract exposure, the transaction
tax makes them unattractive. This gives fast price moves after tax-free periods and a 'stuck' slow regime after
long high-tax periods or when a high tax is applied from reset.
Depth: net selling reaches long dealer inventory I >= 0 (rate kf*pipeline); outside hedging removes it at a
capacity-limited rate hc*I/(I+ih) that the tax slows (1 - gh*tax). Inventory ties up funding: depth relaxes (rate ad)
to dmax/(1+kt*tax) * max(1 - I, dfl) * (1 + e0*E), E = reset transient of dealer capacity decaying at rate ez.
Volume: EMA (rate av) of base trading v0*(1 - kvt*tax) plus kv*|executed pressure|; starts at the observed value.
"""

PARAMS = {
    'p0': (80.0, 110.0, 95.0), 'pr': (0.0, 60.0, 28.0), 'pt': (-20.0, 20.0, 0.0), 'w': (0.3, 40.0, 8.0),
    'rho': (0.03, 1.0, 0.2),
    'vs': (0.0, 1.0, 0.08), 'vf': (0.0, 2.0, 0.45),
    'b0': (-6.0, 8.0, 2.0), 'bt': (0.0, 20.0, 6.0), 'bm': (0.0, 40.0, 12.0), 'an': (0.005, 0.5, 0.05),
    'km': (0.01, 0.5, 0.1), 'gm': (0.0, 1.0, 0.0),
    'kf': (0.0, 0.2, 0.01), 'hc': (0.0, 0.5, 0.05), 'ih': (0.01, 2.0, 0.1), 'gh': (0.0, 1.0, 0.8),
    'dmax': (40.0, 140.0, 90.0), 'kt': (0.0, 5.0, 1.2), 'ad': (0.01, 1.0, 0.12),
    'dfl': (0.0, 0.8, 0.2), 'e0': (-0.5, 1.0, 0.15), 'ez': (0.002, 0.3, 0.03),
    'v0': (0.5, 4.0, 1.8), 'kvt': (-0.5, 0.9, 0.1), 'kv': (0.0, 5.0, 1.0), 'av': (0.05, 0.9, 0.31),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['p0']
    # price, trend m, participation n, pipeline f1 f2, dealer inventory I, depth, volume, reset transient E
    return [z + y0[0], z, z, z, z, z, z + y0[2], z + y0[1], z + 1.0]


def step(x, u, P, xp):
    p, m, n, f1, f2, I, D, V, E = x
    rn, tn = u[0] / 0.1, u[1] / 0.05
    ps = P['p0'] - P['pr'] * rn - P['pt'] * tn
    c = xp.tanh((p - ps) / P['w'])
    f2 = f2 + P['rho'] * (f1 - f2)
    f1 = f1 + P['rho'] * (c - f1)
    dp = -(P['vs'] + P['vf'] * n) * f2 + P['gm'] * n * m
    p = p + dp
    m = m + P['km'] * (dp - m)
    n = n + P['an'] * (xp.sigmoid(P['b0'] - P['bt'] * tn + P['bm'] * xp.abs(m)) - n)
    I = xp.relu(I + P['kf'] * f2 - P['hc'] * (1.0 - P['gh'] * tn) * I / (I + P['ih']))
    dt = P['dmax'] / (1.0 + P['kt'] * tn) * xp.maximum(1.0 - I, P['dfl']) * (1.0 + P['e0'] * E)
    D = D + P['ad'] * (dt - D)
    V = V + P['av'] * (P['v0'] * (1.0 - P['kvt'] * tn) + P['kv'] * xp.abs(f2) - V)
    E = E - P['ez'] * E
    return [p, m, n, f1, f2, I, D, V, E], [p, V, D]
