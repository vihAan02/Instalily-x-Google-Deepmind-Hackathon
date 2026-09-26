"""supply_chain grey-box v2 (throughput-limited dispatch).
Supplier stock in two classes (A = primary line, B = second intake), fed by production whose commitment adapts to
orders (capacity from effort, reduced by maintenance time). Orders request q*(1-mix) of A and q*mix of B and
withdraw only available stock AND only what fits into the class intake buffers. The A intake is processed by the
primary line (capacity ~ production effort), the B intake by its own line (capacity reduced by maintenance, which
takes cooling); both share forward transport. Goods travel (2 stages) to the final terminal, whose receiving capacity
~ receiving effort and shares drive service with maintenance and the primary intake. Retail stock per class with a
per-class customer demand that withdraws only available stock."""

PARAMS = {
    'kp': (5.0, 120.0, 45.0), 'cM': (0.0, 0.95, 0.5),
    'c0': (0.0, 40.0, 12.0), 'c1': (0.0, 1.5, 0.8), 'ac': (0.002, 1.0, 0.05),
    'Smax': (250.0, 450.0, 360.0), 'fA': (0.05, 0.95, 0.4),
    'Imax': (5.0, 300.0, 40.0),
    'kA': (2.0, 60.0, 22.0), 'kB': (2.0, 80.0, 35.0), 'bM': (0.0, 0.95, 0.6), 'kF': (10.0, 120.0, 40.0),
    'kt': (0.2, 1.0, 0.8),
    'ka': (5.0, 120.0, 55.0), 'aM': (0.0, 0.95, 0.4), 'aI': (0.0, 2.0, 0.3),
    'dA': (2.0, 25.0, 11.0), 'dB': (2.0, 25.0, 16.5),
}


def init_state(y0, P, xp):
    s0, r0 = y0[1], y0[2]
    z = s0 * 0.0 + P['kp'] * 0.0
    fR = P['dA'] / (P['dA'] + P['dB'])
    return [z + P['c0'], z, z, P['fA'] * s0 + z, (1 - P['fA']) * s0 + z,
            z, z, z, z, z, z, z, z, fR * r0 + z, (1 - fR) * r0 + z]


def step(x, u, P, xp):
    C, G1, G2, SA, SB, IA, IB, QA1, QB1, QA2, QB2, TA, TB, RA, RB = x
    q, L, m, e, r, M = u[0], u[1], u[2], u[3], u[4], u[5]
    # production (adaptive commitment, capacity), 2-stage conveyor into supplier stock
    C = C + P['ac'] * (P['c0'] + P['c1'] * q - C)
    prod = xp.minimum(C, P['kp'] * e * (1.0 - P['cM'] * M))
    land = G2
    G2 = G1
    G1 = prod
    SA = SA + (1.0 - m) * land
    SB = SB + m * land
    # dispatch: withdraw only available stock and only what fits in the intake buffers
    wA = xp.minimum(xp.minimum(q * (1.0 - m), SA), xp.relu(P['Imax'] - IA))
    wB = xp.minimum(xp.minimum(q * m, SB), xp.relu(P['Imax'] - IB))
    SA = SA - wA; SB = SB - wB
    tot = SA + SB
    keep = xp.minimum(1.0, P['Smax'] / (tot + 1e-6))
    SA = SA * keep; SB = SB * keep
    IA = IA + wA; IB = IB + wB
    # intake lines: A by production effort, B limited by cooling (maintenance); shared forward transport
    fA = xp.minimum(IA, P['kA'] * e)
    fB = xp.minimum(IB, P['kB'] * (1.0 - P['bM'] * M))
    sh = xp.minimum(1.0, P['kF'] / (fA + fB + 1e-6))
    fA = fA * sh; fB = fB * sh
    IA = IA - fA; IB = IB - fB
    # transit (2 stages)
    mA2 = P['kt'] * QA2; mB2 = P['kt'] * QB2
    mA1 = P['kt'] * QA1; mB1 = P['kt'] * QB1
    QA2 = QA2 - mA2 + mA1; QB2 = QB2 - mB2 + mB1
    QA1 = QA1 - mA1 + fA; QB1 = QB1 - mB1 + fB
    TA = TA + mA2; TB = TB + mB2
    # receiving: drive service shared with maintenance and the primary intake
    T = TA + TB + 1e-9
    acap = P['ka'] * r * xp.relu(1.0 - P['aM'] * M - P['aI'] * fA / P['kA'])
    arr = xp.minimum(T, acap)
    aA = arr * TA / T; aB = arr * TB / T
    TA = TA - aA; TB = TB - aB
    # retail
    RA = RA + aA; RB = RB + aB
    RA = RA - xp.minimum(RA, P['dA'])
    RB = RB - xp.minimum(RB, P['dB'])
    return [C, G1, G2, SA, SB, IA, IB, QA1, QB1, QA2, QB2, TA, TB, RA, RB], [arr, SA + SB, RA + RB]
