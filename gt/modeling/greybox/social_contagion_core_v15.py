"""Social contagion grey-box v15 = v8 with a saturating outreach response and a free bridge trade-off.

Why: fitting each run ALONE reaches 0.86-0.95 while one joint parameter set reaches 0.726, and the
parameter that conflicts most across those per-run fits is seed_eff (x4: run 006 0.0090, run 001 0.0083,
run 005 0.0056, run 002 0.0047, run 003 0.0034, run 004 0.0023) - i.e. recruitment per unit of funded
outreach is NOT constant. Two candidate causes, both one parameter:

  shalf : diminishing returns on outreach spend, reach = seeding / (1 + seeding / shalf).
          Run 004 (seeding 9, the largest) wants the smallest seed_eff; run 006 (7.65) the largest.
  bl    : how much bridge_outreach really costs local recruitment. v8 assumes local = seeding*(1-bridge).
          Matched early ramps say otherwise: over t=5..25 from reset, adopters_a grows 5.23/step at
          seeding 9 / bridge 0.30 (004), 4.73 at 7.77 / 0.10 (005) and 4.88 at 7.65 / 0.00 (006) -
          ~0.58-0.64 per unit of TOTAL seeding, nearly flat in bridge, not per unit of LOCAL seeding.

Everything else is v8 (Erlang-NST onboarding with promised cohorts, shared workforce, disappointed pool).
"""

NST = 3

PARAMS = {
    'Na': (150.0, 3000.0, 650.0), 'Nb': (150.0, 3000.0, 500.0),
    'fi_a': (0.0, 0.9, 0.15), 'fi_b': (0.0, 0.9, 0.1), 'i_lo': (0.0, 1.8, 1.0), 'i_w': (0.05, 2.0, 1.0),
    'seed_eff': (0.0, 0.02, 0.0016), 'shalf': (1.0, 400.0, 200.0), 'bl': (0.0, 1.5, 1.0), 'split_a': (0.3, 1.0, 0.76), 'eb': (0.0, 0.2, 0.01), 'split_ba': (0.0, 1.0, 0.5),
    'wom_a': (0.0, 0.3, 0.035), 'wom_b': (0.0, 0.3, 0.035), 'p0': (0.0, 0.01, 0.0007),
    'rel_gain': (0.0, 0.1, 0.003), 'rel_tau': (20.0, 3000.0, 150.0), 'cross': (0.0, 0.2, 0.008),
    'ia': (0.0, 5.0, 0.45), 'ip': (0.3, 4.0, 1.0),
    'W': (2.0, 80.0, 20.0), 'load': (0.0, 0.1, 0.018), 'cs': (0.0, 0.5, 0.05), 'onb': (0.02, 1.0, 0.4), 'stg': (0.05, 1.0, 0.4),
    'cb': (0.0, 0.1, 0.032), 'kg': (0.0, 0.3, 0.034), 'gp': (0.4, 2.0, 0.85),
    'rec': (0.002, 0.3, 0.055), 'dfrac': (0.0, 1.0, 1.0), 'f0': (0.0, 0.7, 0.35), 'k0': (0.02, 0.5, 0.1),
    'cr_hit': (0.0, 50.0, 5.0), 'cr_tau': (5.0, 1000.0, 100.0), 'cr_pow': (0.2, 4.0, 1.0),
    'ex_tau': (5.0, 1000.0, 80.0), 'ex_a': (0.0, 5.0, 0.3), 'e0': (0.0, 2.0, 0.0),
}
IREF = 1.0

PRIORS = {
    'f0': (0.4, 0.35, 'log'), 'k0': (0.09, 0.5, 'log'), 'rec': (0.035, 0.6, 'log'),
    'Na': (650.0, 0.4, 'log'), 'Nb': (500.0, 0.4, 'log'),
    'ip': (1.3, 0.4, 'log'), 'p0': (0.0009, 0.7, 'log'),
    'wom_a': (0.035, 0.7, 'log'), 'wom_b': (0.035, 0.7, 'log'), 'bl': (1.0, 0.5, 'lin'),
}

# state layout: per community c in (a, b): M0, MP, PM, X, D, then per stage: Q0, QP, PQ ; then Rel, Cr, E
_C = 5 + 3 * NST


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['Na']
    f0 = P['f0']
    x = []
    for c in range(2):
        x += [y0[c] * (1 - f0), z, z, y0[c] * f0, z] + [z] * (3 * NST)
    return x + [z, z + 1.0, z + P['e0']]


def step(x, u, P, xp):
    seeding, inc, bridge = u[0], u[1], u[2]
    Rel, Cr, E = x[2 * _C], x[2 * _C + 1], x[2 * _C + 2]
    N = (P['Na'], P['Nb'])
    fi = (P['fi_a'], P['fi_b'])
    wom = (P['wom_a'], P['wom_b'])
    share = (P['split_a'], 1.0 - P['split_a'])
    bshare = (P['split_ba'], 1.0 - P['split_ba'])
    comm = [x[c * _C:(c + 1) * _C] for c in range(2)]
    M = [s[0] + s[1] + s[3] for s in comm]
    Qtot = [sum(s[5 + 3 * k] + s[6 + 3 * k] for k in range(NST)) for s in comm]
    will = xp.minimum(xp.relu(inc - P['i_lo']) / P['i_w'], 1.0)
    reach = seeding / (1.0 + seeding / P['shalf'])     # diminishing returns on outreach spend
    local = reach * xp.relu(1.0 - P['bl'] * bridge)    # bl = how much bridge steals from local
    att = xp.maximum(1.0 + P['ia'] * (inc * 0.5) ** P['ip'] + P['ex_a'] * (inc - E), 0.02)
    crf = Cr ** P['cr_pow']
    w = xp.minimum(inc / IREF, 1.0)
    kg, gp, cb, r = P['kg'], P['gp'], P['cb'], P['rec']
    # workforce: capacity for the last stage, shared pro rata over both communities
    dem = P['onb'] * sum(s[5 + 3 * (NST - 1)] + s[6 + 3 * (NST - 1)] for s in comm)
    need = dem + P['load'] * (M[0] + M[1])
    phi = xp.minimum(P['W'] / (need + 1e-9), 1.0)       # share of every workforce claim that is served
    frac = phi * P['onb']
    cbx = cb + P['cs'] * (1.0 - phi)                     # unsupported members churn faster
    new, broken = [], 0.0
    for c in range(2):
        M0, MP, PM, X, D = comm[c][:5]
        Pc = xp.relu(N[c] * (1.0 - fi[c] * (1.0 - will)) - M[c] - Qtot[c] - D)
        o = 1 - c
        aw = (P['seed_eff'] * local * share[c] + wom[c] * M[c] / N[c] + P['p0']
              + (P['cross'] * Rel + P['eb'] * reach * bridge * bshare[c]) * M[o] / N[o])
        interest = xp.minimum(aw * att * crf, 1.0) * Pc
        pm = PM / (MP + 1e-9)
        rm = xp.minimum(kg * xp.relu(pm - inc) ** gp, 0.9)
        dP = rm * MP
        cP = xp.minimum(cbx + rm, 0.9) * MP
        c0 = cbx * M0
        cX = P['k0'] * X
        inflow0, inflowP, inflowPQ = interest * (1 - w), interest * w, interest * w * inc
        qloss = 0.0
        stages = []
        for k in range(NST):
            Q0, QP, PQ = comm[c][5 + 3 * k:8 + 3 * k]
            pq = PQ / (QP + 1e-9)
            ql = xp.minimum(kg * xp.relu(pq - inc) ** gp, 0.9) * QP
            rate = frac if k == NST - 1 else P['stg']
            o0, oP = Q0 * rate, QP * rate
            stages += [Q0 + inflow0 - o0, QP + inflowP - oP - ql, PQ + inflowPQ - (oP + ql) * pq]
            inflow0, inflowP, inflowPQ = o0, oP, oP * pq
            qloss = qloss + ql
        broken = broken + dP + qloss
        cbase = c0 + (cP - dP)                          # ordinary churn (promised members' base share)
        new.append([M0 + inflow0 - c0, MP + inflowP - cP, PM + inflowPQ - cP * pm, X - cX,
                    D + P['dfrac'] * cbase + dP + cX + qloss - r * D] + stages)
    bfrac = broken / (M[0] + M[1] + 1.0)
    Cr2 = xp.minimum(xp.maximum(Cr + (1.0 - Cr) / P['cr_tau'] - P['cr_hit'] * bfrac * Cr, 1e-3), 1.0)
    xn = new[0] + new[1] + [Rel + P['rel_gain'] * seeding * bridge - Rel / P['rel_tau'], Cr2,
                            E + (inc - E) / P['ex_tau']]
    return xn, [new[0][0] + new[0][1] + new[0][3], new[1][0] + new[1][1] + new[1][3]]
