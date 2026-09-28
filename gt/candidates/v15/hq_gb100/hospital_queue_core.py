"""hospital_queue grey-box v2h (v2g + deterioration while waiting: heaviness of waiting patients grows by dh per step,
of assessed patients waiting for a bed by dht per step; patience expiry = leave (no urgent pool by default)).
v2g = v2f with a 4-parameter wait estimate: X = kw * EMA_wq_a((relu(Q - 2*LAM)/100)^wp) / (S/10)^beta);
v2f = v2e + slowly smoothed queue term in the wait estimate (rate wq_a), optional
fatigue acting on the overtime gain only (f_gain)); v2e = v2d + arrivals fixed at the measured fresh steady state LAM = 11.49/step, early leaving
rate l0 for waiting patients; chairs / beds enter the wait estimate only above the fresh steady-state load): all three memory mechanisms available; a mechanism is switched off
by leaving its parameters out of PARAMS (variants import this module and redefine PARAMS).

Structure (per step, fluid):
  staff   S = staffing * (1 + g_ot*overtime) * (1 - f_eff*F) * (1 - o_eff*O) * (1 - fu_cost*followup)
          F = fatigue (EMA of overtime, tau_f); O = unoriented share of staff (new staff, decays with tau_o)
  stages  assessment capacity S*dg/ka, treatment capacity S*(1-dg)/kt (heaviness-1 patients / step);
          finite chairs Ca, treatment queue Tqm, beds Cb; completed assessments hold their chair when the treatment
          queue is full; each patient needs >= 1 step per stage (queue = 2 x arrivals at the fresh steady state)
  waiting FIFO age bins; after patience tau_p a fraction pl leaves, the rest deteriorates into an urgent pool
          (heaviness h_d) admitted with weight urgent_priority; electives join the bins with heaviness h_e
  cap     total patients capT (overflow referred elsewhere)
  returns (optional) a share r_frac of discharges returns after ~r_tau steps with heaviness h_r unless the
          follow-up program (efficiency fu_eff * followup_capacity) prevents it
  wait    W = EMA_0.113( kw * (waiting + wb*(blocked+treatment queue) + wa*chairs + wbd*beds) / (S/10)^beta )
"""
KB = 10
LAM = 11.49   # fresh steady state: discharges = net inflow = 11.49, queue = 2 x 11.49 (runs 001-003)

PARAMS = {
    'l0': (0.0, 0.15, 0.0721), 'capT': (300.0, 350.0, 327.0055), 'tau_p': (3.0, 9.5, 8.0429), 'dh': (0.0, 0.3, 0.04), 'dht': (0.0, 0.3, 0.04),
    'Ca': (20.0, 200.0, 52.3676), 'Tqm': (0.0, 300.0, 40.6344), 'Cb': (10.0, 300.0, 154.8904),
    'ka': (0.1, 3.0, 0.915), 'kt': (0.2, 3.0, 2.0069),
    'h_b': (0.1, 2.0, 0.2), 'h_e': (0.1, 4.0, 0.5),
    'g_ot': (0.0, 2.0, 0.8377), 'f_eff': (0.0, 0.9, 0.5), 'f_gain': (0.0, 1.0, 0.5), 'tau_f': (2.0, 1000.0, 300.0),
    'o_eff': (0.0, 0.95, 0.7667), 'tau_o': (2.0, 200.0, 9.7313),
    'fu_cost': (0.0, 0.5, 0.129), 'r_frac': (0.0, 0.6, 0.05), 'r_tau': (2.0, 200.0, 30.0), 'h_r': (0.3, 4.0, 1.5),
    'fu_eff': (0.0, 1.0, 0.5),
    'kw': (1.0, 100.0, 7.5657), 'beta': (0.2, 1.5, 0.6607), 'wp': (0.5, 3.0, 2.3196), 'wq_a': (0.01, 1.0, 0.0602),
}


def g(P, k, d=0.0):
    return P[k] if k in P else d


def init_state(y0, P, xp):
    z = y0[1] * 0.0 + P['capT'] * 0.0
    bins = [y0[1] + z] + [z] * (KB - 1)
    mbins = [(y0[1] + z) * P['h_b']] + [z] * (KB - 1)
    # U, HU, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st_prev, Rp, Qs, W
    return bins + mbins + [z, z, z, z, z, z, z, z, z, z, z, z, z + 20.0, z, z, y0[0] + z]


def step(x, u, P, xp):
    bins = list(x[:KB]); mb = list(x[KB:2 * KB])
    U, HU, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st_prev, Rp, Qs, W = x[2 * KB:]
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
    wq = (xp.relu(Q - 2.0 * LAM) * 0.01 + 1e-9) ** P['wp']
    Qs = Qs + P['wq_a'] * (wq - Qs)
    X = P['kw'] * Qs / (xp.relu(S) * 0.1 + 0.02) ** P['beta']
    W = W + 0.113 * (X - W)
    xn = bins + mb + [U, HU, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st + 0.0 * F, Rp, Qs, W]
    return xn, [W, Q, D]
