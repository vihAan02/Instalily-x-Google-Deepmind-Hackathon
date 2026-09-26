"""supply_chain grey-box v1: two-class supplier stock, adaptive production commitment, per-class dispatch
(orders withdraw only available stock), transit pipeline -> receiving terminal with capacity, two-class retail
stock with per-class customer demand. Controls: order_quantity, lead_time_buy, product_mix, production_effort,
receiving_effort, maintenance."""

PARAMS = {
    'kp': (5.0, 120.0, 50.0), 'cM': (0.0, 0.95, 0.5),            # production capacity per effort, maint. share
    'c0': (0.0, 40.0, 12.0), 'c1': (0.0, 1.5, 1.0), 'ac': (0.005, 1.0, 0.1),   # adaptive commitment
    'Smax': (250.0, 450.0, 362.0), 'fA': (0.05, 0.95, 0.4),
    'kpipe': (0.2, 1.0, 0.9),                                     # production conveyor rate (2 stages)
    'kt': (0.2, 1.0, 0.9),                                        # transit rate (2 stages)
    'ka': (5.0, 120.0, 55.0), 'ar': (0.0, 2.0, 1.0), 'aM': (0.0, 0.95, 0.3),   # receiving capacity
    'Tmax': (10.0, 3000.0, 500.0), 'lk': (0.0, 0.5, 0.05), 'ret': (0.0, 1.0, 0.3),   # terminal overflow
    'dA': (2.0, 25.0, 11.0), 'dB': (2.0, 25.0, 16.5),
}


def init_state(y0, P, xp):
    s0, r0 = y0[1], y0[2]
    z = s0 * 0.0 + P['kp'] * 0.0
    fR = P['dA'] / (P['dA'] + P['dB'])
    return [z + P['c0'], z, z, P['fA'] * s0 + z, (1 - P['fA']) * s0 + z,
            z, z, z, z, z, z, fR * r0 + z, (1 - fR) * r0 + z]


def step(x, u, P, xp):
    C, G1, G2, SA, SB, QA1, QB1, QA2, QB2, TA, TB, RA, RB = x
    q, L, m, e, r, M = u[0], u[1], u[2], u[3], u[4], u[5]
    # production: commitment adapts toward orders; capacity from effort, reduced by maintenance time
    C = C + P['ac'] * (P['c0'] + P['c1'] * q - C)
    cap = P['kp'] * e * (1.0 - P['cM'] * M)
    prod = xp.minimum(C, cap)
    # production conveyor (2 stages), lands in supplier stock split by product mix
    land = P['kpipe'] * G2
    G2 = G2 - land + P['kpipe'] * G1
    G1 = G1 - P['kpipe'] * G1 + prod
    SA = SA + (1.0 - m) * land
    SB = SB + m * land
    # dispatch: orders withdraw only available stock, per class
    wA = xp.minimum(q * (1.0 - m), SA)
    wB = xp.minimum(q * m, SB)
    SA = SA - wA
    SB = SB - wB
    tot = SA + SB
    keep = xp.minimum(1.0, P['Smax'] / (tot + 1e-6))
    SA = SA * keep
    SB = SB * keep
    # transit (2 stages) to the receiving terminal
    mA2 = P['kt'] * QA2; mB2 = P['kt'] * QB2
    mA1 = P['kt'] * QA1; mB1 = P['kt'] * QB1
    QA2 = QA2 - mA2 + mA1; QB2 = QB2 - mB2 + mB1
    QA1 = QA1 - mA1 + wA; QB1 = QB1 - mB1 + wB
    TA = TA + mA2; TB = TB + mB2
    T = TA + TB + 1e-9
    acap = P['ka'] * r ** P['ar'] * (1.0 - P['aM'] * M)
    arr = xp.minimum(T, acap)
    aA = arr * TA / T; aB = arr * TB / T
    TA = TA - aA; TB = TB - aB
    # terminal overflow: part returns to supplier stock (rework), the rest is lost
    ov = P['lk'] * xp.relu(T - arr - P['Tmax'])
    oA = ov * TA / T; oB = ov * TB / T
    TA = TA - oA; TB = TB - oB
    SA = SA + P['ret'] * oA; SB = SB + P['ret'] * oB
    # retail: per-class demand withdraws only available stock
    RA = RA + aA; RB = RB + aB
    RA = RA - xp.minimum(RA, P['dA'])
    RB = RB - xp.minimum(RB, P['dB'])
    return [C, G1, G2, SA, SB, QA1, QB1, QA2, QB2, TA, TB, RA, RB], [arr, SA + SB, RA + RB]
