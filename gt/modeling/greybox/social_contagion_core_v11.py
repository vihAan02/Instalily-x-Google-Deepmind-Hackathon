"""Social contagion grey-box v11 = v8 with separate incentive responses for outreach-driven recruitment
(incentive-led audience: push * (1 + ias * (inc/2) ** ips)) and organic recruitment (relationship-led: word of
mouth, relationships, baseline * the v8 attractiveness 1 + ia * (inc/2) ** ip). Data: a's plateau under seeding
rises steeply with the offer (run 004 inc 2.0 -> 240, run 005 inc 1.34 with more seeding -> ~207, run 001 -> 177) while
the zero-seeding equilibrium moves only ~100 -> ~140 between incentive 0 and 2.

v8 = v7 where only a share dfrac of ordinary churners (and all broken-promise
leavers and fragile initial members) enter the disappointed pool; the rest return to the potential pool at once.
Lets reconsideration be slow ("disappointed former members need time") without starving steady-state recruitment.

v7 = v6 + direct bridge introductions: the bridge share of seeding recruits too
(introductions across communities: people in c are introduced by members of the other community,
interest += eb * seeding * bridge * M_other / N_other * share_b_c). Data: early rise per unit of TOTAL seeding is
similar with bridge 0 (run 006) and 0.5 (runs 001/002), and the b/a split of new members stays 0.30-0.38.

v6 = v5 with a shared-workforce allocation: onboarding demand and member support
are served pro rata when the workforce is short (phi = W / (onb*Q_last + load*M)); onboarding gets phi of its
demand and the unsupported share (1 - phi) of members churns at extra rate cs. Heavy seeding therefore squeezes
support and raises churn (run 003 t 715-745: seeding x3 at constant incentive -> both communities decline).

Based on v5 = v4 (v2 + credibility, expectations, free relationships) with a multi-stage
onboarding pipeline (like ad_auction's 3-stage purchase pipeline).

Why: in every run the rise after seeding starts has a ~3-step dead time and then an S-shaped onset (run 006:
gross onboarding reaches 1%, 13%, 35%, 59%, 77%, 81% of its plateau at t = 2, 4, 6, 8, 10, 12 = the Erlang-3 CDF
with stage rate ~0.4), and after seeding stops, members keep arriving for ~10 steps (run 006 +32 after the stop,
run 004 flat for 12 steps). One exponential queue (v2) can only give an immediate, gradual response.

Pipeline per community: interest -> stage 1 -> ... -> stage NST (onboarding) -> members. Each cohort keeps the
promise it was made (promised / non-promised counts + promise mass per stage). Stages 1..NST-1 advance at rate
stg; the last stage is served at rate onb, capped pro rata by the shared workforce relu(W - load * members).
Promised cohorts whose promise exceeds the current offer leave any stage (-> disappointed) at the same broken-promise
rate as promised members.
Controls u = (seeding, incentive, bridge_outreach). Observables: adopters_a, adopters_b.
"""

NST = 3

PARAMS = {
    'Na': (150.0, 3000.0, 650.0), 'Nb': (150.0, 3000.0, 500.0),
    'fi_a': (0.0, 0.9, 0.15), 'fi_b': (0.0, 0.9, 0.1), 'i_lo': (0.0, 1.8, 1.0), 'i_w': (0.05, 2.0, 1.0),
    'seed_eff': (0.0, 0.02, 0.0016), 'split_a': (0.3, 1.0, 0.76), 'eb': (0.0, 0.2, 0.01), 'split_ba': (0.0, 1.0, 0.5),
    'wom_a': (0.0, 0.3, 0.035), 'wom_b': (0.0, 0.3, 0.035), 'p0': (0.0, 0.01, 0.0007),
    'rel_gain': (0.0, 0.1, 0.003), 'rel_tau': (20.0, 3000.0, 150.0), 'cross': (0.0, 0.2, 0.008),
    'ia': (0.0, 5.0, 0.45), 'ip': (0.3, 4.0, 1.0), 'ias': (0.0, 5.0, 0.5), 'ips': (0.3, 4.0, 1.0),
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
    'wom_a': (0.035, 0.7, 'log'), 'wom_b': (0.035, 0.7, 'log'),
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
    local = seeding * (1.0 - bridge)
    att = xp.maximum(1.0 + P['ia'] * (inc * 0.5) ** P['ip'] + P['ex_a'] * (inc - E), 0.02)
    att_s = xp.maximum(1.0 + P['ias'] * (inc * 0.5) ** P['ips'] + P['ex_a'] * (inc - E), 0.02)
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
        push = P['seed_eff'] * local * share[c] + P['eb'] * seeding * bridge * bshare[c] * M[o] / N[o]
        organic = wom[c] * M[c] / N[c] + P['p0'] + P['cross'] * Rel * M[o] / N[o]
        interest = xp.minimum((push * att_s + organic * att) * crf, 1.0) * Pc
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
