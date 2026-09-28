"""Social contagion grey-box v4 = v2 core + the brief's history mechanisms as switchable states.

v2 (see social_contagion_core_v2.py): potential pool, onboarding queue split into non-promised / promised cohorts
(promise mass carried), members split the same way, fragile initial members, disappointed pool that reconsiders
at rate rec, workforce-capped onboarding, cross-community relationship stock Rel.

New in v4 (each can be switched off by fixing its gain to 0 with --fix):
  * Credibility Cr (starts at 1): every disappointed departure (promised member or queued cohort whose promise
    exceeds the current offer) costs credibility in proportion to its share of current members; credibility
    recovers toward 1 with time constant cr_tau. All recruitment is multiplied by Cr ** cr_pow.
    Data: after an incentive cut, recruitment per unit of local seeding stays at 0.3-0.5x the fresh-run rate for
    100+ steps (runs 003, 005) and is back to ~0.8x after a 60-step rest (run 002, third pulse).
  * Incentive expectation E (starts at e0): EMA of the incentive with time constant ex_tau. The offer's
    attractiveness gains ex_a * (inc - E) (a raise above expectations attracts more, a cut below them less).
  * Relationships: rel_tau is free again (v2 fixed it at 150 after the free fit ran to ~970).
Controls u = (seeding, incentive, bridge_outreach). Observables: adopters_a, adopters_b.
"""

PARAMS = {
    'Na': (150.0, 3000.0, 650.0), 'Nb': (150.0, 3000.0, 500.0),
    'fi_a': (0.0, 0.9, 0.15), 'fi_b': (0.0, 0.9, 0.1), 'i_lo': (0.0, 1.8, 1.0), 'i_w': (0.05, 2.0, 1.0),
    'seed_eff': (0.0, 0.02, 0.0016), 'split_a': (0.3, 1.0, 0.76),
    'wom_a': (0.0, 0.3, 0.035), 'wom_b': (0.0, 0.3, 0.035), 'p0': (0.0, 0.01, 0.0007),
    'rel_gain': (0.0, 0.1, 0.003), 'rel_tau': (20.0, 3000.0, 150.0), 'cross': (0.0, 0.2, 0.008),
    'ia': (0.0, 5.0, 0.45), 'ip': (0.3, 4.0, 1.0),
    'W': (2.0, 80.0, 20.0), 'load': (0.0, 0.1, 0.018), 'onb': (0.02, 1.0, 0.18),
    'cb': (0.0, 0.1, 0.032), 'kg': (0.0, 0.3, 0.034), 'gp': (0.4, 2.0, 0.85),
    'rec': (0.005, 0.3, 0.055), 'f0': (0.0, 0.7, 0.35), 'k0': (0.02, 0.5, 0.1),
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


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['Na']
    f0 = P['f0']
    # M0a M0b | MPa MPb | Xa Xb | Q0a Q0b | QPa QPb | PQa PQb | PMa PMb | Da Db | Rel | Cr | E
    return [y0[0] * (1 - f0), y0[1] * (1 - f0), z, z, y0[0] * f0, y0[1] * f0,
            z, z, z, z, z, z, z, z, z, z, z, z + 1.0, z + P['e0']]


def step(x, u, P, xp):
    (M0a, M0b, MPa, MPb, Xa, Xb, Q0a, Q0b, QPa, QPb, PQa, PQb, PMa, PMb, Da, Db, Rel, Cr, E) = x
    seeding, inc, bridge = u[0], u[1], u[2]
    Na, Nb = P['Na'], P['Nb']
    Ma = M0a + MPa + Xa
    Mb = M0b + MPb + Xb
    will = xp.minimum(xp.relu(inc - P['i_lo']) / P['i_w'], 1.0)
    Pa = xp.relu(Na * (1.0 - P['fi_a'] * (1.0 - will)) - Ma - Q0a - QPa - Da)
    Pb = xp.relu(Nb * (1.0 - P['fi_b'] * (1.0 - will)) - Mb - Q0b - QPb - Db)
    local = seeding * (1.0 - bridge)
    aw_a = P['seed_eff'] * local * P['split_a'] + P['wom_a'] * Ma / Na + P['p0'] + P['cross'] * Rel * Mb / Nb
    aw_b = P['seed_eff'] * local * (1.0 - P['split_a']) + P['wom_b'] * Mb / Nb + P['p0'] + P['cross'] * Rel * Ma / Na
    att = xp.maximum(1.0 + P['ia'] * (inc * 0.5) ** P['ip'] + P['ex_a'] * (inc - E), 0.02)
    crf = Cr ** P['cr_pow']
    ia_ = xp.minimum(aw_a * att * crf, 1.0) * Pa
    ib_ = xp.minimum(aw_b * att * crf, 1.0) * Pb
    w = xp.minimum(inc / IREF, 1.0)
    cap = xp.relu(P['W'] - P['load'] * (Ma + Mb))
    dem = P['onb'] * (Q0a + Q0b + QPa + QPb) + 1e-9
    frac = xp.minimum(cap / dem, 1.0) * P['onb']
    o0a, o0b, oPa, oPb = Q0a * frac, Q0b * frac, QPa * frac, QPb * frac
    pqa, pqb = PQa / (QPa + 1e-9), PQb / (QPb + 1e-9)
    pma, pmb = PMa / (MPa + 1e-9), PMb / (MPb + 1e-9)
    kg, gp, cb = P['kg'], P['gp'], P['cb']
    ra = xp.minimum(kg * xp.relu(pma - inc) ** gp, 0.9)
    rb = xp.minimum(kg * xp.relu(pmb - inc) ** gp, 0.9)
    qga = xp.minimum(kg * xp.relu(pqa - inc) ** gp, 0.9)
    qgb = xp.minimum(kg * xp.relu(pqb - inc) ** gp, 0.9)
    c0a, c0b = cb * M0a, cb * M0b
    dPa, dPb = ra * MPa, rb * MPb                    # disappointed (broken-promise) departures
    cPa, cPb = xp.minimum(cb + ra, 0.9) * MPa, xp.minimum(cb + rb, 0.9) * MPb
    cXa, cXb = P['k0'] * Xa, P['k0'] * Xb
    qla, qlb = qga * QPa, qgb * QPb
    r = P['rec']
    broken = (dPa + dPb + qla + qlb) / (Ma + Mb + 1.0)
    Cr2 = Cr + (1.0 - Cr) / P['cr_tau'] - P['cr_hit'] * broken * Cr
    Cr2 = xp.minimum(xp.maximum(Cr2, 1e-3), 1.0)
    x = [M0a + o0a - c0a, M0b + o0b - c0b, MPa + oPa - cPa, MPb + oPb - cPb, Xa - cXa, Xb - cXb,
         Q0a + ia_ * (1 - w) - o0a, Q0b + ib_ * (1 - w) - o0b,
         QPa + ia_ * w - oPa - qla, QPb + ib_ * w - oPb - qlb,
         PQa + ia_ * w * inc - (oPa + qla) * pqa, PQb + ib_ * w * inc - (oPb + qlb) * pqb,
         PMa + oPa * pqa - cPa * pma, PMb + oPb * pqb - cPb * pmb,
         Da + c0a + cPa + cXa + qla - r * Da, Db + c0b + cPb + cXb + qlb - r * Db,
         Rel + P['rel_gain'] * seeding * bridge - Rel / P['rel_tau'],
         Cr2, E + (inc - E) / P['ex_tau']]
    return x, [x[0] + x[2] + x[4], x[1] + x[3] + x[5]]
