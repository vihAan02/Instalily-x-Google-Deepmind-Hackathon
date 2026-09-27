"""hospital_queue grey-box v2b (exploratory; v2a + every waiting class in the FIFO age bins, flexible wait estimate): fluid tandem queue with finite chairs / treatment queue / beds,
work-limited stages, patience-based leaving (age bins), deterioration into an urgent pool, electives that do not
leave, total capacity with overflow referral, fatigue, orientation (handover), returns after discharge.
Controls u = (staffing, elective_scheduling, diagnostic_allocation, urgent_priority, overtime, followup_capacity).
Observables (wait_time, queue, discharges).
"""
KB = 10   # routine waiting age bins

PARAMS = {
    'lam': (10.5, 12.5, 11.5), 'capT': (300.0, 350.0, 326.0), 'tau_p': (3.0, 9.5, 6.5), 'pl': (0.0, 1.0, 0.8),
    'Ca': (10.0, 200.0, 60.0), 'Tqm': (0.0, 300.0, 100.0), 'Cb': (10.0, 300.0, 100.0),
    'ka': (0.1, 3.0, 0.6), 'kt': (0.3, 3.0, 1.0),
    'u_sh': (0.0, 0.6, 0.2), 'h_u': (0.3, 4.0, 1.2), 'h_d': (0.3, 4.0, 1.5), 'h_e': (0.3, 4.0, 1.2), 'h_0': (0.1, 2.0, 0.6),
    'g_ot': (0.0, 2.0, 0.7), 'f_eff': (0.0, 0.9, 0.2), 'tau_f': (2.0, 300.0, 40.0),
    'o_eff': (0.0, 0.95, 0.3), 'tau_o': (2.0, 200.0, 30.0), 'o_team': (0.0, 2.0, 0.0),
    'fu_cost': (0.0, 0.5, 0.05), 'r_frac': (0.0, 0.6, 0.1), 'r_tau': (2.0, 200.0, 30.0), 'h_r': (0.3, 4.0, 1.5),
    'fu_eff': (0.0, 1.0, 0.8), 'kw': (0.05, 5.0, 1.0), 'wb': (0.0, 2.0, 0.5),
    'wa': (0.0, 2.0, 0.2), 'wbd': (0.0, 2.0, 0.2), 'xr': (0.0, 1.0, 0.8),
}


def init_state(y0, P, xp):
    z = y0[1] * 0.0 + P['lam'] * 0.0
    bins = [y0[1] + z] + [z] * (KB - 1)
    mbins = [(y0[1] + z) * P['h_0']] + [z] * (KB - 1)
    # U, HU, E, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st_prev, dg_prev, Rp, W
    return bins + mbins + [z, z, z, z, z, z, z, z, z, z, z, z, z, z + 20.0, z + 0.4, z, y0[0] + z]


def _smin(a, b, xp):
    return xp.minimum(a, b)


def step(x, u, P, xp):
    bins = x[:KB]; mb = x[KB:2 * KB]
    U, HU, E, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st_prev, dg_prev, Rp, W = x[2 * KB:]
    st, el, dg, ug, ot, fu = u[0], u[1], u[2], u[3], u[4], u[5]
    eps = 1e-6
    # staff effectiveness
    F = F + (ot - F) / P['tau_f']
    Oraw = Oraw * (1.0 - 1.0 / P['tau_o']) + xp.relu(st - st_prev) + P['o_team'] * xp.abs(dg - dg_prev) * st
    O = xp.minimum(Oraw / st, 1.0)
    S = st * (1.0 + P['g_ot'] * ot) * (1.0 - P['f_eff'] * F) * (1.0 - P['o_eff'] * O) * (1.0 - P['fu_cost'] * fu)
    ca = S * dg / P['ka']            # assessment capacity, heaviness-1 patients / step
    ct = S * (1.0 - dg) / P['kt']    # treatment capacity
    # 1. discharges
    hB = HB / (B + eps)
    D = _smin(B, ct / (hB + eps), xp)
    B = B - D; HB = HB - D * hB
    # returns pipeline
    Rp = Rp + P['r_frac'] * D * (1.0 - P['fu_eff'] * fu)
    ret = Rp / P['r_tau']
    Rp = Rp - ret
    # 2. assessment completion (blocked first)
    hA = HA / (A + eps)
    c = _smin(A, ca / (hA + eps), xp)
    A = A - c; HA = HA - c * hA
    Bk = Bk + c; HBk = HBk + c * hA
    # 3. into treatment queue then beds
    hBk = HBk / (Bk + eps)
    room = xp.relu(P['Tqm'] - Tq)
    m = xp.minimum(Bk, room)
    Bk = Bk - m; HBk = HBk - m * hBk
    Tq = Tq + m; HTq = HTq + m * hBk
    hTq = HTq / (Tq + eps)
    s = xp.minimum(Tq, xp.relu(P['Cb'] - B))
    Tq = Tq - s; HTq = HTq - s * hTq
    B = B + s; HB = HB + s * hTq
    # refill the treatment queue from blocked chairs after starts
    room = xp.relu(P['Tqm'] - Tq)
    m = xp.minimum(Bk, room)
    Bk = Bk - m; HBk = HBk - m * hBk
    Tq = Tq + m; HTq = HTq + m * hBk
    # 4. arrivals with overflow referral
    R = bins[0] * 0.0
    for j in range(KB):
        R = R + bins[j]
    Qn = R + U + E + A + Bk + Tq + B
    arr_tot = P['lam'] + ret + el
    adm = xp.minimum(1.0, xp.relu(P['capT'] - Qn) / (arr_tot + eps))
    bins = [bins[0] + arr_tot * adm] + list(bins[1:])
    mb = [mb[0] + (P['lam'] * (1.0 + P['u_sh'] * (P['h_u'] - 1.0)) + ret * P['h_r'] + el * P['h_e']) * adm] + list(mb[1:])
    R = R + arr_tot * adm
    # 5. admissions to chairs (urgent pool weight ug, routine + electives weight 1-ug)
    free = xp.relu(P['Ca'] - A - Bk)
    wu = ug * U; wr = (1.0 - ug) * R; we = (1.0 - ug) * E
    tw = wu + wr + we + eps
    fu_ = xp.minimum(1.0, free * ug / tw)
    fr_ = xp.minimum(1.0, free * (1.0 - ug) / tw)
    aU = U * fu_; aE = E * fr_; aR = R * fr_
    # leftover chairs go to whoever still waits
    left = xp.relu(free - aU - aE - aR)
    remU = U - aU; remE = E - aE; remR = R - aR
    rem = remU + remE + remR + eps
    g2 = xp.minimum(1.0, left / rem)
    aU = aU + remU * g2; aE = aE + remE * g2; aR = aR + remR * g2
    hU = HU / (U + eps)
    U = U - aU; HU = HU - aU * hU
    E = E - aE
    # routine admissions FIFO (oldest bins first)
    need = aR
    newb = []; newm = []; mass = aR * 0.0
    for j in range(KB - 1, -1, -1):
        take = xp.minimum(bins[j], need)
        need = need - take
        hj = mb[j] / (bins[j] + eps)
        mass = mass + take * hj
        newb.append(bins[j] - take); newm.append(mb[j] - take * hj)
    bins = newb[::-1]; mb = newm[::-1]
    A = A + aU + aE + aR
    HA = HA + aU * hU + aE * P['h_e'] + mass
    # 6. ageing, patience: leave (pl) or deteriorate into the urgent pool
    out_n = bins[0] * 0.0
    out_m = out_n
    nb = [bins[0] * 0.0]; nm = [mb[0] * 0.0]
    for j in range(KB):
        age = j + 1.0
        lf = xp.minimum(xp.relu(age - P['tau_p']), 1.0) if j < KB - 1 else 1.0 + 0.0 * P['tau_p']
        go = bins[j] * lf
        gm = mb[j] * lf
        out_n = out_n + go; out_m = out_m + gm
        if j < KB - 1:
            nb.append(bins[j] - go); nm.append(mb[j] - gm)
    bins = nb; mb = nm
    det = out_n * (1.0 - P['pl'])
    U = U + det
    HU = HU + det * P['h_d']
    # observables
    R = bins[0] * 0.0
    for j in range(KB):
        R = R + bins[j]
    Q = R + U + E + A + Bk + Tq + B
    wait = R + U + E + P['wb'] * (Bk + Tq) + P['wa'] * A + P['wbd'] * B
    rate = xp.minimum(ca / (HA / (A + eps) + eps), ct / (HB / (B + eps) + eps))
    rate = P['xr'] * rate + (1.0 - P['xr']) * S + 0.05
    X = P['kw'] * wait / rate
    W = W + 0.113 * (X - W)
    xn = bins + mb + [U, HU, E, A, HA, Bk, HBk, Tq, HTq, B, HB, F, Oraw, st + 0.0 * F, dg + 0.0 * F, Rp, W]
    return xn, [W, Q, D]
