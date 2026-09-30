"""hospital_queue grey-box v3 = v2h queueing structure with a PHYSICAL wait estimate.

Change vs v2h (the only one): v2h estimates the reported wait with a fitted power law of the total count,
    X = kw * EMA_wq_a((relu(Q - 2 LAM)/100)^wp) / (S/10)^beta,
which cannot reproduce the plateau table: at equal queue (~326) the observed wait is 94 steps at staffing 5.8 /
dg 0.59 but 121 at staffing 10.7 / dg 0.80, i.e. the wait tracks the *throughput* (which the diagnostic split
sets), not staffing. Over every long constant segment of runs 001-006 the observed wait equals
queue / gross-discharges to within 15% (10 segments, ratio 0.81-1.06 loaded, 1.3-1.9 while draining), and at
staffing 1.0 (run 003 t 692-735) wait 346 = queue 322 / (D 0.5 + 0.43). So v3 uses Little's law on the
model's own composition and its own throughput:

    X = kw * (R + wu*U + wa*A + wbk*Bk + wtq*Tq + wbd*B) / (Ds + q0),   Ds = EMA_{1/tau_d}(D)
    W = W + aw * (X - W)

R..B are the internal pools (waiting / urgent / assessment / blocked chair / treatment queue / beds), so the
draining-composition offset is a weight, not a power. Ds starts at the fresh steady state LAM. Everything else
(stages, chairs, beds, patience, deterioration, overflow cap, the three memory mechanisms) is v2h unchanged;
variants switch a mechanism off by leaving its parameters out of PARAMS.
"""
KB = 10
LAM = 11.49   # fresh steady state: discharges = net inflow = 11.49, queue = 2 x 11.49 (runs 001-003)

PARAMS = {
    'l0': (0.0, 0.15, 0.0721), 'capT': (300.0, 350.0, 327.0055), 'tau_p': (3.0, 9.5, 8.0429),
    'dh': (0.0, 0.3, 0.04), 'dht': (0.0, 0.3, 0.04),
    'Ca': (20.0, 200.0, 52.3676), 'Tqm': (0.0, 300.0, 40.6344), 'Cb': (10.0, 300.0, 154.8904),
    'ka': (0.1, 3.0, 0.915), 'kt': (0.2, 3.0, 2.0069),
    'h_b': (0.1, 2.0, 0.2), 'h_e': (0.1, 4.0, 0.5),
    'g_ot': (0.0, 2.0, 0.8377), 'f_eff': (0.0, 0.9, 0.5), 'f_gain': (0.0, 1.0, 0.5), 'tau_f': (2.0, 1000.0, 300.0),
    'o_eff': (0.0, 0.95, 0.7667), 'tau_o': (2.0, 200.0, 9.7313),
    'fu_cost': (0.0, 0.5, 0.129), 'r_frac': (0.0, 0.6, 0.05), 'r_tau': (2.0, 200.0, 30.0), 'h_r': (0.3, 4.0, 1.5),
    'fu_eff': (0.0, 1.0, 0.5),
    'pl': (0.0, 1.0, 0.6), 'h_d': (0.3, 4.0, 1.5), 'lU': (0.0, 0.25, 0.03),
    'kw': (0.3, 3.0, 1.0), 'q0': (0.05, 6.0, 0.45), 'tau_d': (1.0, 60.0, 12.0), 'aw': (0.02, 1.0, 0.25),
    'wu': (0.0, 3.0, 1.0), 'wa': (0.0, 3.0, 1.0), 'wbk': (0.0, 3.0, 1.0), 'wtq': (0.0, 3.0, 1.0),
    'wbd': (0.0, 3.0, 1.0),
}


def g(P, k, d=0.0):
    return P[k] if k in P else d


def init_state(y0, P, xp):
    z = y0[1] * 0.0 + P['capT'] * 0.0
    bins = [y0[1] + z] + [z] * (KB - 1)
    mbins = [(y0[1] + z) * P['h_b']] + [z] * (KB - 1)
    # U, HU, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st_prev, Rp, Ds, W
    return bins + mbins + [z, z, z, z, z, z, z, z, z, z, z, z, z + 20.0, z, z + LAM, y0[0] + z]


def step(x, u, P, xp):
    bins = list(x[:KB]); mb = list(x[KB:2 * KB])
    U, HU, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st_prev, Rp, Ds, W = x[2 * KB:]
    st, el, dg, ug, ot, fu = u[0], u[1], u[2], u[3], u[4], u[5]
    eps = 1e-6
    # staff
    F = F + (ot - F) / g(P, 'tau_f', 10.0)
    Oraw = Oraw * (1.0 - 1.0 / g(P, 'tau_o', 10.0)) + xp.relu(st - st_prev)
    Oraw = xp.minimum(Oraw, st)
    O = Oraw / st
    S = st * (1.0 + P['g_ot'] * ot * (1.0 - g(P, 'f_gain') * F)) * (1.0 - g(P, 'f_eff') * F) * (1.0 - g(P, 'o_eff') * O)
    Sc = S * (1.0 - g(P, 'fu_cost') * fu)
    ca = Sc * dg / P['ka']
    ct = Sc * (1.0 - dg) / P['kt']
    # 1. discharges
    hB = HB / (B + eps)
    D = xp.minimum(B, ct / (hB + eps))
    B = B - D; HB = HB - D * hB
    # returns
    if 'r_frac' in P:
        Rp = Rp + P['r_frac'] * D * (1.0 - P['fu_eff'] * fu)
        ret = Rp / P['r_tau']
        Rp = Rp - ret
        hr = P['h_r']
    else:
        ret = D * 0.0; hr = 1.0
    # 2. assessment completion -> blocked-in-chair pool
    hA = HA / (A + eps)
    c = xp.minimum(A, ca / (hA + eps))
    A = A - c; HA = HA - c * hA
    Bk = Bk + c; HBk = HBk + c * hA
    # 3. blocked -> treatment queue -> beds -> refill queue
    hBk = HBk / (Bk + eps)
    m = xp.minimum(Bk, xp.relu(P['Tqm'] - Tq))
    Bk = Bk - m; HBk = HBk - m * hBk
    Tq = Tq + m; HTq = HTq + m * hBk
    hTq = HTq / (Tq + eps)
    s = xp.minimum(Tq, xp.relu(P['Cb'] - B))
    Tq = Tq - s; HTq = HTq - s * hTq
    B = B + s; HB = HB + s * hTq
    m = xp.minimum(Bk, xp.relu(P['Tqm'] - Tq))
    Bk = Bk - m; HBk = HBk - m * hBk
    Tq = Tq + m; HTq = HTq + m * hBk
    # 4. arrivals with overflow referral
    R = bins[0]
    for j in range(1, KB):
        R = R + bins[j]
    Qn = R + U + A + Bk + Tq + B
    arr = LAM + ret + el
    adm = xp.minimum(1.0, xp.relu(P['capT'] - Qn) / (arr + eps))
    bins[0] = bins[0] + arr * adm
    mb[0] = mb[0] + (LAM * P['h_b'] + ret * hr + el * P['h_e']) * adm
    R = R + arr * adm
    # 5. admissions to chairs: urgent pool weight ug, FIFO bins weight 1-ug, leftover to whoever waits
    free = xp.relu(P['Ca'] - A - Bk)
    tw = ug * U + (1.0 - ug) * R + eps
    aU = U * xp.minimum(1.0, free * ug / tw)
    aR = R * xp.minimum(1.0, free * (1.0 - ug) / tw)
    left = xp.relu(free - aU - aR)
    rem = (U - aU) + (R - aR) + eps
    g2 = xp.minimum(1.0, left / rem)
    aU = aU + (U - aU) * g2; aR = aR + (R - aR) * g2
    hU = HU / (U + eps)
    U = U - aU; HU = HU - aU * hU
    need = aR; mass = aR * 0.0
    for j in range(KB - 1, -1, -1):
        take = xp.minimum(bins[j], need)
        need = need - take
        hj = mb[j] / (bins[j] + eps)
        mass = mass + take * hj
        bins[j] = bins[j] - take; mb[j] = mb[j] - take * hj
    A = A + aU + aR
    HA = HA + aU * hU + mass
    # 6. ageing and patience
    out_n = bins[KB - 1]; out_m = mb[KB - 1]
    nb = [bins[0] * 0.0]; nm = [mb[0] * 0.0]
    for j in range(KB - 1):
        lf = xp.minimum(xp.relu(j + 1.0 - P['tau_p']) + P['l0'], 1.0)
        go = bins[j] * lf; gm = mb[j] * lf
        out_n = out_n + go; out_m = out_m + gm
        nb.append(bins[j] - go); nm.append(mb[j] - gm)
    bins = nb; mb = nm
    det = out_n * (1.0 - g(P, 'pl', 1.0))
    U = U + det
    HU = HU + det * g(P, 'h_d', 1.0)
    # deteriorated patients also leave / are referred on (absent from PARAMS -> no leak, i.e. v3 unchanged)
    keep = 1.0 - g(P, 'lU', 0.0)
    U = U * keep; HU = HU * keep
    # deterioration while waiting (room: dh per step; assessed, waiting for a bed: dht per step)
    mb = [mb[j] + P['dh'] * bins[j] for j in range(KB)]
    HU = HU + P['dh'] * U
    HTq = HTq + P['dht'] * Tq
    HBk = HBk + P['dht'] * Bk
    # observables
    R = bins[0]
    for j in range(1, KB):
        R = R + bins[j]
    Q = R + U + A + Bk + Tq + B
    # wait estimate: patients ahead (weighted by stage) / realised throughput
    Ds = Ds + (D - Ds) / P['tau_d']
    ahead = (R + g(P, 'wu', 1.0) * U + g(P, 'wa', 1.0) * A + g(P, 'wbk', 1.0) * Bk
             + g(P, 'wtq', 1.0) * Tq + g(P, 'wbd', 1.0) * B)
    X = P['kw'] * ahead / (xp.relu(Ds) + P['q0'])
    W = W + P['aw'] * (X - W)
    xn = bins + mb + [U, HU, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st + 0.0 * F, Rp, Ds, W]
    return xn, [W, Q, D]
