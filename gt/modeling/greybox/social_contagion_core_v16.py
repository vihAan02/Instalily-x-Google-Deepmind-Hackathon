"""Social contagion grey-box v16 = v9 with TWO ways of leaving and (optionally) outreach-only credibility.

Targets the recovery-spacing signature, which is 10 of the 40 scored episodes and which v19c gets wrong:
run 002's three identical 35-step pulses peak at 158.6 (fresh), 138.3 (15 zero steps after the previous pulse)
and 150.4 (60 steps after); the v19c ensemble gives 155.9 / 148.5 / 154.5 - i.e. almost no penalty for a short
gap. v19c has dfrac = 0, so an ordinary churner is available again the very next step and nothing but the
(small) broken-promise pool remembers a pulse.

  lapsed pool L : ordinary churners wait in L and reconsider at rate rec2 (fast-ish), instead of returning
                  instantly (dfrac 0, v19c) or joining the slow disappointed pool (dfrac 1, which starved
                  steady-state recruitment in v8). rec2 -> large reproduces v19c exactly.
  disappointed D: broken-promise leavers, queue losses and fragile initial members, slow rate rec.
  credibility   : Cr scales OUTREACH only (seeding + bridge introductions + the offer's extra pull), never
                  word of mouth or relationships - after an incentive crash organic regrowth at zero controls
                  is unchanged while recruitment per unit of seeding stays 0.3-0.5x for ~100 steps (run 003).
                  v10 did this unbounded and stalled under sustained max seeding (LORO fold 004 0.16-0.21);
                  here Cr is floored at crmin, so the stall is impossible. crmin = 1 switches it off.

v9 = v8 + promised members' own base churn cb * (1 + cpx); v8 = Erlang-NST onboarding with promised cohorts,
shared workforce (onboarding vs member support), disappointed pool.
state per community: M0, MP, PM, X, D, L, then per stage Q0, QP, PQ; then Rel, Cr, E
"""

NST = 3

PARAMS = {
    'Na': (150.0, 3000.0, 650.0), 'Nb': (150.0, 3000.0, 500.0),
    'fi_a': (0.0, 0.9, 0.15), 'fi_b': (0.0, 0.9, 0.1), 'i_lo': (0.0, 1.8, 1.0), 'i_w': (0.05, 2.0, 1.0),
    'seed_eff': (0.0, 0.02, 0.0016), 'split_a': (0.3, 1.0, 0.76), 'eb': (0.0, 0.2, 0.01), 'split_ba': (0.0, 1.0, 0.5),
    'wom_a': (0.0, 0.3, 0.035), 'wom_b': (0.0, 0.3, 0.035), 'p0': (0.0, 0.01, 0.0007),
    'rel_gain': (0.0, 0.1, 0.003), 'rel_tau': (20.0, 3000.0, 150.0), 'cross': (0.0, 0.2, 0.008),
    'ia': (0.0, 5.0, 0.45), 'ip': (0.3, 4.0, 1.0),
    'W': (2.0, 80.0, 20.0), 'load': (0.0, 0.1, 0.018), 'cs': (0.0, 0.5, 0.05), 'onb': (0.02, 1.0, 0.4), 'stg': (0.05, 1.0, 0.4),
    'cb': (0.0, 0.1, 0.032), 'cpx': (-0.9, 3.0, 0.0), 'kg': (0.0, 0.3, 0.034), 'gp': (0.4, 2.0, 0.85),
    'rec': (0.002, 0.3, 0.055), 'rec2': (0.01, 1.0, 0.25), 'dfrac': (0.0, 1.0, 1.0),
    'f0': (0.0, 0.7, 0.35), 'k0': (0.02, 0.5, 0.1),
    'cr_hit': (0.0, 50.0, 5.0), 'cr_tau': (5.0, 1000.0, 150.0), 'cr_pow': (0.2, 4.0, 1.0), 'crmin': (0.1, 1.0, 0.4),
    'ex_tau': (5.0, 1000.0, 80.0), 'ex_a': (0.0, 5.0, 0.3), 'e0': (0.0, 2.0, 0.0),
}
IREF = 1.0

PRIORS = {
    'f0': (0.4, 0.35, 'log'), 'k0': (0.09, 0.5, 'log'), 'rec': (0.035, 0.6, 'log'), 'rec2': (0.25, 0.8, 'log'),
    'Na': (650.0, 0.4, 'log'), 'Nb': (500.0, 0.4, 'log'),
    'ip': (1.3, 0.4, 'log'), 'p0': (0.0009, 0.7, 'log'),
    'wom_a': (0.035, 0.7, 'log'), 'wom_b': (0.035, 0.7, 'log'),
}

# state layout: per community c: M0, MP, PM, X, D, L, then per stage: Q0, QP, PQ ; then Rel, Cr, E
_C = 6 + 3 * NST


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['Na']
    f0 = P['f0']
    x = []
    for c in range(2):
        x += [y0[c] * (1 - f0), z, z, y0[c] * f0, z, z] + [z] * (3 * NST)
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
    Qtot = [sum(s[6 + 3 * k] + s[7 + 3 * k] for k in range(NST)) for s in comm]
    will = xp.minimum(xp.relu(inc - P['i_lo']) / P['i_w'], 1.0)
    local = seeding * (1.0 - bridge)
    att = xp.maximum(1.0 + P['ia'] * (inc * 0.5) ** P['ip'] + P['ex_a'] * (inc - E), 0.02)
    crf = Cr ** P['cr_pow']
    w = xp.minimum(inc / IREF, 1.0)
    kg, gp, cb, r, r2 = P['kg'], P['gp'], P['cb'], P['rec'], P['rec2']
    dem = P['onb'] * sum(s[6 + 3 * (NST - 1)] + s[7 + 3 * (NST - 1)] for s in comm)
    need = dem + P['load'] * (M[0] + M[1])
    phi = xp.minimum(P['W'] / (need + 1e-9), 1.0)
    frac = phi * P['onb']
    cbx = cb + P['cs'] * (1.0 - phi)
    new, broken = [], 0.0
    for c in range(2):
        M0, MP, PM, X, D, L = comm[c][:6]
        Pc = xp.relu(N[c] * (1.0 - fi[c] * (1.0 - will)) - M[c] - Qtot[c] - D - L)
        o = 1 - c
        push = (P['seed_eff'] * local * share[c] + P['eb'] * seeding * bridge * bshare[c] * M[o] / N[o]) * crf
        aw = push + wom[c] * M[c] / N[c] + P['p0'] + P['cross'] * Rel * M[o] / N[o]
        interest = xp.minimum(aw * (1.0 + (att - 1.0) * crf), 1.0) * Pc
        pm = PM / (MP + 1e-9)
        rm = xp.minimum(kg * xp.relu(pm - inc) ** gp, 0.9)
        dP = rm * MP
        cP = xp.minimum(cbx * (1.0 + P['cpx']) + rm, 0.9) * MP
        c0 = cbx * M0
        cX = P['k0'] * X
        inflow0, inflowP, inflowPQ = interest * (1 - w), interest * w, interest * w * inc
        qloss = 0.0
        stages = []
        for k in range(NST):
            Q0, QP, PQ = comm[c][6 + 3 * k:9 + 3 * k]
            pq = PQ / (QP + 1e-9)
            ql = xp.minimum(kg * xp.relu(pq - inc) ** gp, 0.9) * QP
            rate = frac if k == NST - 1 else P['stg']
            o0, oP = Q0 * rate, QP * rate
            stages += [Q0 + inflow0 - o0, QP + inflowP - oP - ql, PQ + inflowPQ - (oP + ql) * pq]
            inflow0, inflowP, inflowPQ = o0, oP, oP * pq
            qloss = qloss + ql
        broken = broken + dP + qloss
        cbase = c0 + (cP - dP)                          # ordinary churn -> lapsed pool
        new.append([M0 + inflow0 - c0, MP + inflowP - cP, PM + inflowPQ - cP * pm, X - cX,
                    D + dP + cX + qloss + (1.0 - P['dfrac']) * cbase - r * D,
                    L + P['dfrac'] * cbase - r2 * L] + stages)
    bfrac = broken / (M[0] + M[1] + 1.0)
    Cr2 = xp.minimum(xp.maximum(Cr + (1.0 - Cr) / P['cr_tau'] - P['cr_hit'] * bfrac * Cr, P['crmin']), 1.0)
    xn = new[0] + new[1] + [Rel + P['rel_gain'] * seeding * bridge - Rel / P['rel_tau'], Cr2,
                            E + (inc - E) / P['ex_tau']]
    return xn, [new[0][0] + new[0][1] + new[0][3], new[1][0] + new[1][1] + new[1][3]]
