"""Social contagion grey-box v17 = v14 (three audiences) + diminishing returns on outreach spend.

reach = seeding / (1 + seeding / shalf) replaces raw seeding everywhere outreach is funded. Motivation: the
per-run fits of v8 disagree on seed_eff by x4 and the run with the largest seeding (004, seeding 9) wants the
smallest value; a saturating outreach response (v15) was the single best core on the two folds v14 loses
(003 0.619, 004 0.602). bl is kept at 1 because the brief states bridge_outreach *allocates* effort between
local recruitment and cross-community introductions, i.e. local effort is seeding * (1 - bridge) by definition.

v14 = v8's machinery with the brief's THREE audiences made explicit
("Relationship-led, incentive-led and deliberative audiences mix differently"), the way ad_auction's
seg3 core splits the audience into nested segments with their own fatigue and commitment pools.

Each community's potential population is split into three segments that are recruited by different
channels, onboard at different speeds and churn at different rates, and each keeps its OWN
potential / queue / member / disappointed accounting (so one segment can be exhausted while another
is still delivering). Everything else is v8: Erlang-NST onboarding, promises per waiting cohort,
shared workforce (onboarding vs member support), disappointed pool with slow reconsideration,
relationship and expectation memories.

  R  relationship-led : recruited mainly by word of mouth / cross-community relationships,
                        barely moved by the incentive, sticky (low churn).
  I  incentive-led    : recruited by funded outreach scaled by the offer, takes promises,
                        churns fastest and breaks hardest when the offer drops.
  D  deliberative     : slow to decide (own, slower onboarding stages), insensitive to the offer,
                        low churn - the pool that keeps delivering after R and I are depleted
                        (ad_auction's "unprepared" audience primed by exposure).

Why: the v8/v19c ensemble under-predicts adopters_a by 15-19 on exactly the two fresh-start sustained
seeding runs (004, 006): the truth keeps growing with tau ~25 up to 241 while a single pool saturates
by t~60 at 207. A slow third segment extends the climb and raises the plateau without inflating the
fast response that runs 001/002/005 pin down.

state per (community c, segment g): M0, MP, PM, D, Q0,QP,PQ * NST    (7 + 3*(NST-1) ... see _S)
per community: X (fragile initial members)
global: Rel, Cr, E
"""

NST = 3
_S = 4 + 3 * NST          # M0, MP, PM, D + stages
_C = 3 * _S + 1           # three segments + X

PARAMS = {
    'Na': (150.0, 3000.0, 650.0), 'Nb': (150.0, 3000.0, 500.0),
    'sR_a': (0.05, 1.0, 0.33), 'sI_a': (0.05, 1.0, 0.34), 'sD_a': (0.05, 1.0, 0.33),
    'sR_b': (0.05, 1.0, 0.33), 'sI_b': (0.05, 1.0, 0.34), 'sD_b': (0.05, 1.0, 0.33),
    'fi_a': (0.0, 0.9, 0.15), 'fi_b': (0.0, 0.9, 0.1), 'i_lo': (0.0, 1.8, 1.0), 'i_w': (0.05, 2.0, 1.0),
    'seed_eff': (0.0, 0.06, 0.004), 'shalf': (1.0, 400.0, 200.0), 'bl': (0.0, 1.5, 1.0), 'rR': (0.0, 2.0, 0.3), 'rD': (0.0, 2.0, 0.6),
    'split_a': (0.3, 1.0, 0.76), 'eb': (0.0, 0.2, 0.01), 'split_ba': (0.0, 1.0, 0.5),
    'wom_a': (0.0, 0.4, 0.05), 'wom_b': (0.0, 0.4, 0.05), 'wI': (0.0, 2.0, 0.3), 'wD': (0.0, 2.0, 0.5),
    'p0': (0.0, 0.01, 0.0007),
    'rel_gain': (0.0, 0.1, 0.003), 'rel_tau': (20.0, 3000.0, 150.0), 'cross': (0.0, 0.2, 0.008),
    'ia': (0.0, 5.0, 0.45), 'ip': (0.3, 4.0, 1.0), 'iaR': (0.0, 1.0, 0.05),
    'W': (2.0, 120.0, 25.0), 'load': (0.0, 0.2, 0.018), 'cs': (0.0, 0.5, 0.05),
    'onb': (0.02, 1.0, 0.4), 'stg': (0.05, 1.0, 0.4), 'sdslow': (0.05, 1.0, 0.35),
    'cb': (0.0, 0.1, 0.02), 'cI': (0.5, 6.0, 1.6), 'cD': (0.0, 1.5, 0.6),
    'kg': (0.0, 0.3, 0.034), 'gp': (0.4, 2.0, 0.85),
    'rec': (0.002, 0.3, 0.055), 'dfrac': (0.0, 1.0, 0.0), 'f0': (0.0, 0.7, 0.35), 'k0': (0.02, 0.5, 0.1),
    'cr_hit': (0.0, 50.0, 0.0), 'cr_tau': (5.0, 1000.0, 150.0), 'cr_pow': (0.2, 4.0, 1.0),
    'ex_tau': (5.0, 1000.0, 80.0), 'ex_a': (0.0, 5.0, 0.3), 'e0': (0.0, 2.0, 0.0),
}
IREF = 1.0

PRIORS = {
    'f0': (0.4, 0.35, 'log'), 'k0': (0.09, 0.5, 'log'), 'rec': (0.035, 0.6, 'log'),
    'ip': (1.3, 0.4, 'log'), 'p0': (0.0009, 0.7, 'log'),
    'wom_a': (0.05, 0.7, 'log'), 'wom_b': (0.05, 0.7, 'log'),
    'cI': (1.6, 0.5, 'log'), 'cD': (0.6, 0.6, 'log'),
    'rR': (0.3, 0.8, 'log'), 'rD': (0.6, 0.8, 'log'), 'wI': (0.3, 0.8, 'log'), 'wD': (0.5, 0.8, 'log'),
}


def _shares(P, c):
    """(R, I, D) shares of the community's potential population (normalised to sum to 1)."""
    k = 'a' if c == 0 else 'b'
    sR, sI, sD = P['sR_' + k], P['sI_' + k], P['sD_' + k]
    t = sR + sI + sD
    return sR / t, sI / t, sD / t


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['Na']
    f0 = P['f0']
    x = []
    for c in range(2):
        sh = _shares(P, c)
        tot = sh[0] + sh[1] + sh[2] + 1e-9
        for g in range(3):
            # initial members split over the segments in proportion to the segment mix, no promises
            x += [y0[c] * (1 - f0) * sh[g] / tot, z, z, z] + [z] * (3 * NST)
        x += [y0[c] * f0]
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
    seg = [[comm[c][g * _S:(g + 1) * _S] for g in range(3)] for c in range(2)]
    X = [comm[c][3 * _S] for c in range(2)]
    # members / queues, per community (summed over segments) and per segment
    Mg = [[s[0] + s[1] for s in seg[c]] for c in range(2)]
    M = [Mg[c][0] + Mg[c][1] + Mg[c][2] + X[c] for c in range(2)]
    Qg = [[sum(s[4 + 3 * k] + s[5 + 3 * k] for k in range(NST)) for s in seg[c]] for c in range(2)]
    will = xp.minimum(xp.relu(inc - P['i_lo']) / P['i_w'], 1.0)
    reach = seeding / (1.0 + seeding / P['shalf'])
    local = reach * xp.relu(1.0 - P['bl'] * bridge)
    crf = Cr ** P['cr_pow']
    w = xp.minimum(inc / IREF, 1.0)
    kg, gp, cb, r = P['kg'], P['gp'], P['cb'], P['rec']
    # attractiveness of the offer, per segment
    off = (inc * 0.5) ** P['ip']
    attR = xp.maximum(1.0 + P['iaR'] * off, 0.02)
    attI = xp.maximum(1.0 + P['ia'] * off + P['ex_a'] * (inc - E), 0.02)
    attD = 1.0 + 0.0 * off
    att = (attR, attI, attD)
    se = (P['seed_eff'] * P['rR'], P['seed_eff'], P['seed_eff'] * P['rD'])
    wmul = (1.0, P['wI'], P['wD'])
    churn = (P['cb'], P['cb'] * P['cI'], P['cb'] * P['cD'])
    # shared workforce: onboarding (last stage, every community & segment) vs support for existing members
    dem = P['onb'] * sum(seg[c][g][4 + 3 * (NST - 1)] + seg[c][g][5 + 3 * (NST - 1)]
                         for c in range(2) for g in range(3))
    need = dem + P['load'] * (M[0] + M[1])
    phi = xp.minimum(P['W'] / (need + 1e-9), 1.0)
    frac = phi * P['onb']
    sup = P['cs'] * (1.0 - phi)
    new, broken = [], 0.0
    for c in range(2):
        sh = _shares(P, c)
        o = 1 - c
        gate = 1.0 - fi[c] * (1.0 - will)          # the offer-gated share of the population
        out_c = []
        for g in range(3):
            M0, MP, PM, D = seg[c][g][:4]
            Pc = xp.relu(N[c] * sh[g] * gate - Mg[c][g] - Qg[c][g] - D)
            aw = (se[g] * local * share[c] + wom[c] * wmul[g] * M[c] / N[c] + P['p0']
                  + (P['cross'] * Rel + P['eb'] * reach * bridge * bshare[c]) * M[o] / N[o])
            interest = xp.minimum(aw * att[g] * crf, 1.0) * Pc
            cbx = churn[g] + sup
            pm = PM / (MP + 1e-9)
            rm = xp.minimum(kg * xp.relu(pm - inc) ** gp, 0.9)
            dP = rm * MP
            cP = xp.minimum(cbx + rm, 0.9) * MP
            c0 = cbx * M0
            inflow0, inflowP, inflowPQ = interest * (1 - w), interest * w, interest * w * inc
            qloss = 0.0
            stages = []
            srate = P['stg'] * (P['sdslow'] if g == 2 else 1.0)
            lrate = frac * (P['sdslow'] if g == 2 else 1.0)
            for k in range(NST):
                Q0, QP, PQ = seg[c][g][4 + 3 * k:7 + 3 * k]
                pq = PQ / (QP + 1e-9)
                ql = xp.minimum(kg * xp.relu(pq - inc) ** gp, 0.9) * QP
                rate = lrate if k == NST - 1 else srate
                o0, oP = Q0 * rate, QP * rate
                stages += [Q0 + inflow0 - o0, QP + inflowP - oP - ql, PQ + inflowPQ - (oP + ql) * pq]
                inflow0, inflowP, inflowPQ = o0, oP, oP * pq
                qloss = qloss + ql
            broken = broken + dP + qloss
            cbase = c0 + (cP - dP)
            out_c += [M0 + inflow0 - c0, MP + inflowP - cP, PM + inflowPQ - cP * pm,
                      D + P['dfrac'] * cbase + dP + qloss - r * D] + stages
        cX = P['k0'] * X[c]
        for g in range(3):                       # fragile initial leavers join their segment's pool
            out_c[g * _S + 3] = out_c[g * _S + 3] + cX * sh[g]
        out_c += [X[c] - cX]
        new.append(out_c)
    bfrac = broken / (M[0] + M[1] + 1.0)
    Cr2 = xp.minimum(xp.maximum(Cr + (1.0 - Cr) / P['cr_tau'] - P['cr_hit'] * bfrac * Cr, 1e-3), 1.0)
    xn = new[0] + new[1] + [Rel + P['rel_gain'] * seeding * bridge - Rel / P['rel_tau'], Cr2,
                            E + (inc - E) / P['ex_tau']]
    y = [sum(new[c][g * _S] + new[c][g * _S + 1] for g in range(3)) + new[c][3 * _S] for c in range(2)]
    return xn, y
