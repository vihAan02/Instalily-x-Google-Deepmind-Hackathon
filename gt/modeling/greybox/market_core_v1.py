"""Market grey-box v1: desired-stock customers + tax no-trade band + order pipeline + flow-imbalance price.

Producers hold stock Sp (fraction of storage, starts 0.5), refilled by production; consumers hold stock Sc (starts
0.5), depleted by consumption. Each group wants a desired stock that falls with price and with the interest rate
(carrying cost); orders to close the gap beyond a tax-proportional no-trade band pass a 2-stage pipeline
(preparation, execution) and cannot be cancelled. Price integrates executed buy - sell imbalance plus a momentum
(trend-following investor) flow. Dealer inventory I (neutral at 0) absorbs the imbalance and is hedged out; depth
relaxes to a capacity that falls with tax, rate, |inventory| and a risk-capacity state eroded by adverse moves.
Volume is an EMA of executed flow (starts at the observed initial volume)."""

PARAMS = {
    'ks': (0.001, 0.5, 0.05), 'kb': (0.001, 0.5, 0.05),          # order placement speeds (per unit gap)
    'gp': (0.0005, 0.2, 0.02), 'gc': (0.0005, 0.2, 0.02),        # production / consumption rates
    'ap0': (-4.0, 4.0, 1.5), 'ap1': (0.0, 5.0, 1.0), 'apr': (0.0, 6.0, 2.0),   # producer desired stock logit
    'ac0': (-4.0, 4.0, 1.5), 'ac1': (0.0, 5.0, 1.0), 'acr': (0.0, 6.0, 2.0),   # consumer desired stock logit
    'band': (0.0, 1.0, 0.2),                                      # no-trade band per unit tax/0.05
    'rho': (0.05, 1.0, 0.3),                                      # pipeline stage rate
    'kap': (1.0, 400.0, 40.0),                                    # price units per unit net flow
    'km': (0.01, 1.0, 0.1), 'gm': (0.0, 2.0, 0.2),               # momentum EMA rate and gain
    'dmax': (40.0, 140.0, 90.0), 'kt': (0.0, 5.0, 1.2), 'kr': (-0.5, 0.8, 0.1), 'ad': (0.01, 1.0, 0.1),
    'ki': (0.0, 20.0, 1.0), 'hedge': (0.0, 0.3, 0.02),
    'rl': (0.0, 5.0, 0.2), 'rr': (0.0, 0.2, 0.01),
    'vs': (1.0, 200.0, 30.0), 'av': (0.05, 0.9, 0.31),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['ks']
    # Sp, Sc, pipeline sell s1 s2, buy b1 b2, price, momentum, inventory, risk cap, depth, volume
    return [z + 0.5, z + 0.5, z, z, z, z, z + y0[0], z, z, z + 1.0, z + y0[2], z + y0[1]]


def step(x, u, P, xp):
    Sp, Sc, s1, s2, b1, b2, p, m, I, R, D, V = x
    rn, tn = u[0] / 0.1, u[1] / 0.05
    q = (p - 95.0) / 10.0
    spd = xp.sigmoid(P['ap0'] - P['ap1'] * q - P['apr'] * rn)
    scd = xp.sigmoid(P['ac0'] - P['ac1'] * q - P['acr'] * rn)
    band = P['band'] * tn
    sell = P['ks'] * xp.relu(Sp - s1 - s2 - spd - band)       # orders already committed count against the gap
    buy = P['kb'] * xp.relu(scd - Sc - b1 - b2 - band)
    xs = P['rho'] * s2; xb = P['rho'] * b2
    s2 = s2 + P['rho'] * s1 - xs; s1 = s1 + sell - P['rho'] * s1
    b2 = b2 + P['rho'] * b1 - xb; b1 = b1 + buy - P['rho'] * b1
    Sp = Sp + P['gp'] * (1.0 - Sp) - xs
    Sc = Sc + xb - P['gc'] * Sc
    mom = P['gm'] * xp.tanh(m)
    dp = P['kap'] * (xb - xs) + mom
    p = p + dp
    m = m + P['km'] * (dp - m)
    I = I + xs - xb - P['hedge'] * I
    R = R + P['rr'] * (1.0 - R) - P['rl'] * xp.relu(-dp) * xp.relu(I) * R
    R = xp.maximum(R, 0.0)
    dt = P['dmax'] * R / (1.0 + P['kt'] * tn) * (1.0 - P['kr'] * rn) / (1.0 + P['ki'] * xp.abs(I))
    D = D + P['ad'] * (dt - D)
    V = V + P['av'] * (P['vs'] * (xs + xb) - V)
    return [Sp, Sc, s1, s2, b1, b2, p, m, I, R, D, V], [p, V, D]
