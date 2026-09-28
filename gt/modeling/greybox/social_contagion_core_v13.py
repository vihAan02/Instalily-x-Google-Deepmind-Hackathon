"""Social contagion grey-box v13 = v8 with the onboarding pipeline replaced by a FIFO queue of waiting cohorts with
patience (the hospital_queue pattern that transferred: FIFO age bins, oldest served first by a shared workforce,
waiting cohorts give up after a patience time).

Why: the backlog after seeding stops lasts ~12 steps both after 30 steps of seeding (run 006: +32 adopters) and after
200 steps (run 004: flat 12 steps, then decline). With FIFO + patience the queue never holds more than ~tau_p steps
of arrivals, so the backlog length is bounded by patience whatever the campaign length; an exponential queue's
backlog grows with the campaign.

Per community: interest -> consideration stage (rate stg, uncapped; gives the ~3-step dead time) -> FIFO bins
0..KB-1 (one bin per step of waiting; each bin keeps non-promised / promised counts and promise mass). Bins
j >= 1 ask for onboarding at rate onb; the workforce serves share phi = W / (demand + load * members) of all
claims (v6 rule), and each community's served amount goes to its oldest bins first. After service, cohorts older
than the patience tau_p leave (fraction relu(j + 1 - tau_p) + l0 per step, all at the last bin): promised leavers
become disappointed (broken promise), non-promised ones return to the potential pool. Promised cohorts whose promise
exceeds the current offer leave any stage at the broken-promise rate (as v8).
Everything else as v8 (members, fragile initial members, disappointed pool, relationships, expectations, credibility).
Controls u = (seeding, incentive, bridge_outreach). Observables: adopters_a, adopters_b.
"""

KB = 16

PARAMS = {
    'Na': (150.0, 3000.0, 650.0), 'Nb': (150.0, 3000.0, 500.0),
    'fi_a': (0.0, 0.9, 0.15), 'fi_b': (0.0, 0.9, 0.1), 'i_lo': (0.0, 1.8, 1.0), 'i_w': (0.05, 2.0, 1.0),
    'seed_eff': (0.0, 0.02, 0.0016), 'split_a': (0.3, 1.0, 0.76), 'eb': (0.0, 0.2, 0.01), 'split_ba': (0.0, 1.0, 0.5),
    'wom_a': (0.0, 0.3, 0.035), 'wom_b': (0.0, 0.3, 0.035), 'p0': (0.0, 0.01, 0.0007),
    'rel_gain': (0.0, 0.1, 0.003), 'rel_tau': (20.0, 3000.0, 150.0), 'cross': (0.0, 0.2, 0.008),
    'ia': (0.0, 5.0, 0.45), 'ip': (0.3, 4.0, 1.0),
    'W': (2.0, 80.0, 20.0), 'load': (0.0, 0.1, 0.018), 'cs': (0.0, 0.5, 0.05), 'onb': (0.02, 1.0, 0.4),
    'stg': (0.05, 1.0, 0.4), 'tau_p': (2.0, 15.0, 10.0), 'l0': (0.0, 0.2, 0.01),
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
    'wom_a': (0.035, 0.7, 'log'), 'wom_b': (0.035, 0.7, 'log'),
}

# state per community: M0, MP, PM, X, D, C0, CP, CQ (consideration), then per bin: Q0, QP, PQ ; then Rel, Cr, E
_C = 8 + 3 * KB


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['Na']
    f0 = P['f0']
    x = []
    for c in range(2):
        x += [y0[c] * (1 - f0), z, z, y0[c] * f0, z, z, z, z] + [z] * (3 * KB)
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
    Qtot = [s[5] + s[6] + sum(s[8 + 3 * j] + s[9 + 3 * j] for j in range(KB)) for s in comm]
    will = xp.minimum(xp.relu(inc - P['i_lo']) / P['i_w'], 1.0)
    local = seeding * (1.0 - bridge)
    att = xp.maximum(1.0 + P['ia'] * (inc * 0.5) ** P['ip'] + P['ex_a'] * (inc - E), 0.02)
    crf = Cr ** P['cr_pow']
    w = xp.minimum(inc / IREF, 1.0)
    kg, gp, cb, r, onb = P['kg'], P['gp'], P['cb'], P['rec'], P['onb']
    # workforce: onboarding claims of eligible bins (age >= 1) and member support, served pro rata
    dem_c = [onb * sum(s[8 + 3 * j] + s[9 + 3 * j] for j in range(1, KB)) for s in comm]
    need = dem_c[0] + dem_c[1] + P['load'] * (M[0] + M[1])
    phi = xp.minimum(P['W'] / (need + 1e-9), 1.0)
    cbx = cb + P['cs'] * (1.0 - phi)
    new, broken = [], 0.0
    for c in range(2):
        s = comm[c]
        M0, MP, PM, X, D, C0, CP, CQ = s[:8]
        Pc = xp.relu(N[c] * (1.0 - fi[c] * (1.0 - will)) - M[c] - Qtot[c] - D)
        o = 1 - c
        aw = (P['seed_eff'] * local * share[c] + wom[c] * M[c] / N[c] + P['p0']
              + (P['cross'] * Rel + P['eb'] * seeding * bridge * bshare[c]) * M[o] / N[o])
        interest = xp.minimum(aw * att * crf, 1.0) * Pc
        # members
        pm = PM / (MP + 1e-9)
        rm = xp.minimum(kg * xp.relu(pm - inc) ** gp, 0.9)
        dP = rm * MP
        cP = xp.minimum(cbx + rm, 0.9) * MP
        c0 = cbx * M0
        cX = P['k0'] * X
        # consideration stage (uncapped), with broken-promise losses
        cq = CQ / (CP + 1e-9)
        clP = xp.minimum(kg * xp.relu(cq - inc) ** gp, 0.9) * CP
        g0, gP = C0 * P['stg'], CP * P['stg']
        gQ = gP * cq
        C0n = C0 + interest * (1 - w) - g0
        CPn = CP + interest * w - gP - clP
        CQn = CQ + interest * w * inc - (gP + clP) * cq
        qloss = clP
        # FIFO bins: service to the oldest first, up to phi * this community's demand
        rem = phi * dem_c[c]
        bins = [[s[8 + 3 * j], s[9 + 3 * j], s[10 + 3 * j]] for j in range(KB)]
        on0, onP, onQ = 0.0, 0.0, 0.0
        for j in range(KB - 1, 0, -1):
            b0, bP, bQ = bins[j]
            tot = b0 + bP + 1e-9
            take = xp.minimum(onb * (b0 + bP), rem)
            rem = rem - take
            f = take / tot
            t0, tP = b0 * f, bP * f
            tQ = bQ * f
            on0, onP, onQ = on0 + t0, onP + tP, onQ + tQ
            bins[j] = [b0 - t0, bP - tP, bQ - tQ]
        # broken promises while waiting, patience, ageing
        pat_d = 0.0
        nb = [[g0, gP, gQ]]                       # this step's graduates from consideration enter bin 0
        for j in range(KB):
            b0, bP, bQ = bins[j]
            q = bQ / (bP + 1e-9)
            bl = xp.minimum(kg * xp.relu(q - inc) ** gp, 0.9) * bP
            lf = 1.0 if j == KB - 1 else xp.minimum(xp.relu(j + 1.0 - P['tau_p']) + P['l0'], 1.0)
            l0_, lP = b0 * lf, (bP - bl) * lf
            qloss = qloss + bl
            pat_d = pat_d + lP
            if j < KB - 1:
                keepP = bP - bl - lP
                nb.append([b0 - l0_, keepP, bQ - (bl + lP) * q])
        broken = broken + dP + qloss + pat_d
        cbase = c0 + (cP - dP)
        stages = [C0n, CPn, CQn]
        for j in range(KB):
            stages += nb[j]
        new.append([M0 + on0 - c0, MP + onP - cP, PM + onQ - cP * pm, X - cX,
                    D + P['dfrac'] * cbase + dP + cX + qloss + pat_d - r * D] + stages)
    bfrac = broken / (M[0] + M[1] + 1.0)
    Cr2 = xp.minimum(xp.maximum(Cr + (1.0 - Cr) / P['cr_tau'] - P['cr_hit'] * bfrac * Cr, 1e-3), 1.0)
    xn = new[0] + new[1] + [Rel + P['rel_gain'] * seeding * bridge - Rel / P['rel_tau'], Cr2,
                            E + (inc - E) / P['ex_tau']]
    return xn, [new[0][0] + new[0][1] + new[0][3], new[1][0] + new[1][1] + new[1][3]]
