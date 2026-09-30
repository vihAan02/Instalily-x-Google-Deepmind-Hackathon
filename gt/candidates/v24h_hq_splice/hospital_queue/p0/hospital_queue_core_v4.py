"""hospital_queue grey-box v4 = v3 with SEPARATE assessment work and treatment work per case class.

Why. The brief's first mechanism sentence is "Routine, urgent and elective cases need different assessment and
treatment work", but v2h/v3 carry a single mass per patient: assessment costs h*ka and treatment costs h*kt, so
the two are proportional for every class. An elective that is cheap to triage and expensive to treat cannot be
expressed. The held-out folds show exactly that signature - the model's throughput is too *flat* in staffing:

  run 004 (staffing 5.56, dg 0.35, elective 19.06): model D 4.1 vs truth ~3.2, queue ends +30 too high
  run 006 (staffing 20,   dg 0.40, elective 14.44): model D 8.5-12 vs truth 12-13.8, so the queue drains far too
                                                    slowly and the error reaches +106 (2.8 sigma)

v4 therefore tracks two work pools per stage: H = assessment work remaining, G = treatment work remaining, each
assigned at arrival by class (routine h_b/1.0, elective h_e/g_e, returning h_r/g_r, deteriorated h_d/g_d; the
routine treatment work is fixed at 1.0, its scale being kt). Assessment completes at ca/hbar patients per step
and treatment (= gross discharges) at ct/gbar, so the class mix now moves assessment and treatment throughput
independently. Deterioration while waiting adds dh to assessment work; waiting for a bed adds dht to treatment
work. Everything else - finite chairs/beds, blocked chairs, FIFO patience bins, overflow referral, the wait
estimate (v3's Little's law, which is worth +0.015 LORO over v2h's power law), the three memory mechanisms - is
v3 unchanged, so a v4-vs-v3 comparison isolates the dual-work change.
"""
KB = 10
LAM = 11.49

PARAMS = {
    'l0': (0.0, 0.15, 0.0721), 'capT': (300.0, 350.0, 324.67), 'tau_p': (3.0, 9.5, 9.0),
    'dh': (0.0, 0.3, 0.02), 'dht': (0.0, 0.3, 0.02),
    'Ca': (20.0, 200.0, 62.9), 'Tqm': (0.0, 300.0, 21.0), 'Cb': (10.0, 300.0, 164.5),
    'ka': (0.1, 3.0, 0.786), 'kt': (0.2, 3.0, 1.72),
    'h_b': (0.1, 2.0, 0.5), 'h_e': (0.1, 4.0, 0.54),
    'g_e': (0.1, 4.0, 1.0), 'g_d': (0.1, 4.0, 1.0), 'g_r': (0.1, 4.0, 1.0),
    'g_ot': (0.0, 2.0, 0.636), 'f_eff': (0.0, 0.9, 0.5), 'f_gain': (0.0, 1.0, 0.5), 'tau_f': (2.0, 1000.0, 300.0),
    'o_eff': (0.0, 0.95, 0.833), 'tau_o': (2.0, 200.0, 14.5),
    'fu_cost': (0.0, 0.5, 0.028), 'r_frac': (0.0, 0.6, 0.05), 'r_tau': (2.0, 200.0, 30.0), 'h_r': (0.3, 4.0, 1.5),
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
    mb = [(y0[1] + z) * P['h_b']] + [z] * (KB - 1)          # assessment work
    gb = [(y0[1] + z) * 1.0] + [z] * (KB - 1)               # treatment work
    # U,HU,GU, A,HA,GA, Bk,HBk,GBk, Tq,HTq,GTq, B,HB,GB, F,Oraw,st_prev,Rp,Ds,W
    return bins + mb + gb + [z] * 15 + [z, z, z + 20.0, z, z + LAM, y0[0] + z]


def step(x, u, P, xp):
    bins = list(x[:KB]); mb = list(x[KB:2 * KB]); gb = list(x[2 * KB:3 * KB])
    (U, HU, GU, A, HA, GA, Bk, HBk, GBk, Tq, HTq, GTq, B, HB, GB,
     F, Oraw, st_prev, Rp, Ds, W) = x[3 * KB:]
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
    # 1. discharges: treatment work sets the rate
    gB = GB / (B + eps)
    D = xp.minimum(B, ct / (gB + eps))
    B = B - D; GB = GB - D * gB
    HB = HB * (1.0 - D / (B + D + eps))
    # returns
    if 'r_frac' in P:
        Rp = Rp + P['r_frac'] * D * (1.0 - P['fu_eff'] * fu)
        ret = Rp / P['r_tau']
        Rp = Rp - ret
        hr, gr = P['h_r'], P['g_r']
    else:
        ret = D * 0.0; hr, gr = 1.0, 1.0
    # 2. assessment completion -> blocked-in-chair pool (carries its treatment work along)
    hA = HA / (A + eps); gA = GA / (A + eps)
    c = xp.minimum(A, ca / (hA + eps))
    A = A - c; HA = HA - c * hA; GA = GA - c * gA
    Bk = Bk + c; HBk = HBk + c * hA; GBk = GBk + c * gA
    # 3. blocked -> treatment queue -> beds -> refill queue
    hBk = HBk / (Bk + eps); gBk = GBk / (Bk + eps)
    m = xp.minimum(Bk, xp.relu(P['Tqm'] - Tq))
    Bk = Bk - m; HBk = HBk - m * hBk; GBk = GBk - m * gBk
    Tq = Tq + m; HTq = HTq + m * hBk; GTq = GTq + m * gBk
    hTq = HTq / (Tq + eps); gTq = GTq / (Tq + eps)
    s = xp.minimum(Tq, xp.relu(P['Cb'] - B))
    Tq = Tq - s; HTq = HTq - s * hTq; GTq = GTq - s * gTq
    B = B + s; HB = HB + s * hTq; GB = GB + s * gTq
    m = xp.minimum(Bk, xp.relu(P['Tqm'] - Tq))
    Bk = Bk - m; HBk = HBk - m * hBk; GBk = GBk - m * gBk
    Tq = Tq + m; HTq = HTq + m * hBk; GTq = GTq + m * gBk
    # 4. arrivals with overflow referral
    R = bins[0]
    for j in range(1, KB):
        R = R + bins[j]
    Qn = R + U + A + Bk + Tq + B
    arr = LAM + ret + el
    adm = xp.minimum(1.0, xp.relu(P['capT'] - Qn) / (arr + eps))
    bins[0] = bins[0] + arr * adm
    mb[0] = mb[0] + (LAM * P['h_b'] + ret * hr + el * P['h_e']) * adm
    gb[0] = gb[0] + (LAM * 1.0 + ret * gr + el * P['g_e']) * adm
    R = R + arr * adm
    # 5. admissions to chairs: urgent pool weight ug, FIFO bins weight 1-ug
    free = xp.relu(P['Ca'] - A - Bk)
    tw = ug * U + (1.0 - ug) * R + eps
    aU = U * xp.minimum(1.0, free * ug / tw)
    aR = R * xp.minimum(1.0, free * (1.0 - ug) / tw)
    left = xp.relu(free - aU - aR)
    rem = (U - aU) + (R - aR) + eps
    g2 = xp.minimum(1.0, left / rem)
    aU = aU + (U - aU) * g2; aR = aR + (R - aR) * g2
    hU = HU / (U + eps); gU = GU / (U + eps)
    U = U - aU; HU = HU - aU * hU; GU = GU - aU * gU
    need = aR; massh = aR * 0.0; massg = aR * 0.0
    for j in range(KB - 1, -1, -1):
        take = xp.minimum(bins[j], need)
        need = need - take
        hj = mb[j] / (bins[j] + eps); gj = gb[j] / (bins[j] + eps)
        massh = massh + take * hj; massg = massg + take * gj
        bins[j] = bins[j] - take; mb[j] = mb[j] - take * hj; gb[j] = gb[j] - take * gj
    A = A + aU + aR
    HA = HA + aU * hU + massh
    GA = GA + aU * gU + massg
    # 6. ageing and patience
    out_n = bins[KB - 1]; out_m = mb[KB - 1]
    nb = [bins[0] * 0.0]; nm = [mb[0] * 0.0]; ng = [gb[0] * 0.0]
    for j in range(KB - 1):
        lf = xp.minimum(xp.relu(j + 1.0 - P['tau_p']) + P['l0'], 1.0)
        go = bins[j] * lf
        out_n = out_n + go; out_m = out_m + mb[j] * lf
        nb.append(bins[j] - go); nm.append(mb[j] * (1.0 - lf)); ng.append(gb[j] * (1.0 - lf))
    bins = nb; mb = nm; gb = ng
    det = out_n * (1.0 - g(P, 'pl', 1.0))
    U = U + det
    HU = HU + det * g(P, 'h_d', 1.0)
    GU = GU + det * g(P, 'g_d', 1.0)
    keep = 1.0 - g(P, 'lU', 0.0)
    U = U * keep; HU = HU * keep; GU = GU * keep
    # deterioration: waiting room adds assessment work, waiting for a bed adds treatment work
    mb = [mb[j] + P['dh'] * bins[j] for j in range(KB)]
    HU = HU + P['dh'] * U
    GTq = GTq + P['dht'] * Tq
    GBk = GBk + P['dht'] * Bk
    # observables
    R = bins[0]
    for j in range(1, KB):
        R = R + bins[j]
    Q = R + U + A + Bk + Tq + B
    Ds = Ds + (D - Ds) / P['tau_d']
    ahead = (R + g(P, 'wu', 1.0) * U + g(P, 'wa', 1.0) * A + g(P, 'wbk', 1.0) * Bk
             + g(P, 'wtq', 1.0) * Tq + g(P, 'wbd', 1.0) * B)
    X = P['kw'] * ahead / (xp.relu(Ds) + P['q0'])
    W = W + P['aw'] * (X - W)
    xn = bins + mb + gb + [U, HU, GU, A, HA, GA, Bk, HBk, GBk, Tq, HTq, GTq, B, HB, GB,
                           F, Oraw, st + 0.0 * F, Rp, Ds, W]
    return xn, [W, Q, D]
