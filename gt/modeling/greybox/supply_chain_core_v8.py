"""supply_chain grey-box v8 = v7 + long class-A transit (4-stage chain, primary line/treatment route) and receiving
drive service taken by a busy primary intake (backlog IA/(IA+kI)).
v7 = v6 + supplier space shared with the dispatch dock (cap = Smax - sq*order).
v6 = v4 + heat/wear state W on production capacity (builds with production load,
removed by maintenance), so pulses after a short recovery drain the supplier faster.
Supplier stock in two classes (A: primary line, share 1-mix; B: second intake, share mix), fed through a 2-step
conveyor by production = min(commitment, capacity). The commitment adapts to orders (adaptive production
commitments); capacity ~ production effort, minus maintenance time. Orders request q*(1-mix) of A and q*mix of B and
withdraw only available stock and only what fits in the class dispatch buffers (bounded -> when full, withdrawals
stall and the supplier refills). Buffers are processed by the primary line (~ effort, slowed by heat/wear that
maintenance removes) and the second line (cooling shared with maintenance), sharing forward transport; goods travel
2 stages to the final terminal (unbounded queue), received at a saturating function of receiving effort, with drive
service shared with maintenance and the primary line. Retail stock per class with constant class demand that
withdraws only available stock; a secondary-grade share of arrivals counts in shipments but not in retail stock."""

PARAMS = {
    'kp': (5.0, 120.0, 49.0), 'cM': (0.0, 0.95, 0.5),
    'c0': (0.0, 40.0, 12.0), 'c1': (0.0, 1.5, 0.7), 'ac': (0.002, 1.0, 0.1),
    'Smax': (250.0, 450.0, 362.0), 'sq': (0.0, 1.5, 0.4), 'fA': (0.05, 0.95, 0.4),
    'IAm': (5.0, 3000.0, 600.0), 'IBm': (5.0, 3000.0, 1250.0),
    'kA': (2.0, 60.0, 22.0), 'kB': (2.0, 80.0, 35.0), 'bM': (0.0, 0.95, 0.5), 'kF': (10.0, 120.0, 40.0),
    'kt': (0.2, 1.0, 0.8), 'ktA': (0.1, 1.0, 0.3), 'kI': (1.0, 500.0, 50.0),
    'ka': (5.0, 200.0, 79.0), 'rs': (0.3, 5.0, 1.2), 'aM': (0.0, 0.95, 0.3), 'aI': (0.0, 0.95, 0.4),
    'sec': (0.0, 0.5, 0.05), 'hu': (0.0, 0.2, 0.02), 'hd': (0.0, 0.5, 0.05), 'hw': (0.0, 3.0, 0.5),
    'dA': (2.0, 25.0, 11.0), 'dB': (2.0, 25.0, 16.5),
    'wu': (0.0, 0.1, 0.01), 'wd': (0.0, 0.5, 0.05), 'ww': (0.0, 3.0, 0.5),
}


def init_state(y0, P, xp):
    s0, r0 = y0[1], y0[2]
    z = s0 * 0.0 + P['kp'] * 0.0
    fR = P['dA'] / (P['dA'] + P['dB'])
    return [z + P['c0'], z, z, P['fA'] * s0 + z, (1 - P['fA']) * s0 + z,
            z, z, z, z, z, z, z, z, fR * r0 + z, (1 - fR) * r0 + z, z, z, z, z]


def step(x, u, P, xp):
    C, G1, G2, SA, SB, IA, IB, QA1, QB1, QA2, QB2, TA, TB, RA, RB, H, W, QA3, QA4 = x
    q, L, m, e, r, M = u[0], u[1], u[2], u[3], u[4], u[5]
    C = C + P['ac'] * (P['c0'] + P['c1'] * q - C)
    prod = xp.minimum(C, P['kp'] * e * (1.0 - P['cM'] * M) / (1.0 + P['ww'] * W))
    W = W + P['wu'] * prod / P['kp'] * (1.0 - M) - P['wd'] * M * W
    land = G2
    G2 = G1
    G1 = prod
    SA = SA + (1.0 - m) * land
    SB = SB + m * land
    wA = xp.minimum(xp.minimum(q * (1.0 - m), SA), xp.relu(P['IAm'] - IA))
    wB = xp.minimum(xp.minimum(q * m, SB), xp.relu(P['IBm'] - IB))
    SA = SA - wA; SB = SB - wB
    tot = SA + SB
    keep = xp.minimum(1.0, (P['Smax'] - P['sq'] * q) / (tot + 1e-6))
    SA = SA * keep; SB = SB * keep
    IA = IA + wA; IB = IB + wB
    fA = xp.minimum(IA, P['kA'] * e / (1.0 + P['hw'] * H))
    fB = xp.minimum(IB, P['kB'] * (1.0 - P['bM'] * M))
    sh = xp.minimum(1.0, P['kF'] / (fA + fB + 1e-6))
    fA = fA * sh; fB = fB * sh
    IA = IA - fA; IB = IB - fB
    H = H + P['hu'] * fA / P['kA'] * (1.0 - M) - P['hd'] * M * H
    mB2 = P['kt'] * QB2; mB1 = P['kt'] * QB1
    QB2 = QB2 - mB2 + mB1; QB1 = QB1 - mB1 + fB
    k = P['ktA']
    mA4 = k * QA4; mA3 = k * QA3; mA2 = k * QA2; mA1 = k * QA1
    QA4 = QA4 - mA4 + mA3; QA3 = QA3 - mA3 + mA2; QA2 = QA2 - mA2 + mA1; QA1 = QA1 - mA1 + fA
    TA = TA + mA4; TB = TB + mB2
    T = TA + TB + 1e-9
    acap = P['ka'] * r / (1.0 + r / P['rs']) * xp.relu(1.0 - P['aM'] * M - P['aI'] * IA / (IA + P['kI']))
    arr = xp.minimum(T, acap)
    aA = arr * TA / T; aB = arr * TB / T
    TA = TA - aA; TB = TB - aB
    RA = RA + (1.0 - P['sec']) * aA; RB = RB + (1.0 - P['sec']) * aB
    RA = RA - xp.minimum(RA, P['dA'])
    RB = RB - xp.minimum(RB, P['dB'])
    return [C, G1, G2, SA, SB, IA, IB, QA1, QB1, QA2, QB2, TA, TB, RA, RB, H, W, QA3, QA4], [arr, SA + SB, RA + RB]
