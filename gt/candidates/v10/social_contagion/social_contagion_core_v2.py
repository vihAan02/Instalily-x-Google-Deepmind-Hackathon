"""Social contagion grey-box v2: two communities a, b.

Mechanisms (from the brief, checked against runs 001-005):
  * Recruitment: interest per potential person = outreach awareness x offer attractiveness.
    awareness_c = seed_eff * seeding * (1 - bridge) * share_c        (local recruitment; share_a = split_a)
                + wom_c * M_c / N_c + p0                               (relationship-led word of mouth, deliberative)
                + cross * Rel * M_other / N_other                      (cross-community relationships)
    attractiveness = 1 + ia * (inc / 2) ** ip                          (incentive changes the offer)
  * Audience mix: an incentive-led share fi_c of community c is reachable only while the offer is high enough
    (willingness ramps from incentive i_lo to i_lo + i_w); the rest is reachable at any offer.
  * Promises accompany waiting cohorts: people who queue while an offer is on carry that promise (promise mass
    tracked in the queue and among members). Promised members/queuers leave (-> disappointed) at
    kg * relu(promise - incentive) ** gp on top of base churn cb: an incentive cut sends back roughly everybody
    recruited under the offer, while members recruited without an offer are untouched.
  * Onboarding through a workforce also needed by existing members: capacity relu(W - load * members), queue
    served at rate onb (pro rata when capacity binds).
  * Disappointed former members reconsider (return to the potential pool) at rate rec.
  * Initial members: fixed mix, no paid promises; a fraction f0 of them (the incentive-led part) leaves at rate
    k0 regardless of the offer (the ~25% dip in the first ~20 steps of every run). Other queues start empty.
  * Cross-community relationships Rel grow with bridge outreach effort (seeding * bridge) and decay with rel_tau.
Controls u = (seeding, incentive, bridge_outreach). Observables: adopters_a, adopters_b (members incl. fragile).
"""

PARAMS = {
    'Na': (150.0, 3000.0, 650.0), 'Nb': (150.0, 3000.0, 500.0),
    'fi_a': (0.0, 0.9, 0.15), 'fi_b': (0.0, 0.9, 0.1), 'i_lo': (0.0, 1.8, 1.0), 'i_w': (0.05, 2.0, 1.0),
    'seed_eff': (0.0, 0.02, 0.0016), 'split_a': (0.3, 1.0, 0.76),
    'wom_a': (0.0, 0.3, 0.035), 'wom_b': (0.0, 0.3, 0.035), 'p0': (0.0, 0.01, 0.0007),
    'rel_gain': (0.0, 0.1, 0.003), 'rel_tau': (20.0, 3000.0, 450.0), 'cross': (0.0, 0.2, 0.008),
    'ia': (0.0, 5.0, 0.45), 'ip': (0.3, 4.0, 1.0),
    'W': (2.0, 80.0, 20.0), 'load': (0.0, 0.1, 0.018), 'onb': (0.02, 1.0, 0.18),
    'cb': (0.0, 0.1, 0.032), 'kg': (0.0, 0.3, 0.034), 'gp': (0.4, 2.0, 0.85),
    'rec': (0.005, 0.3, 0.055), 'f0': (0.0, 0.7, 0.35), 'k0': (0.02, 0.5, 0.1),
}
IREF = 1.0      # offers >= IREF attach a full promise to the queueing cohort (eval offers are 0 or >= 1.4)

# Soft log-normal priors (centre, log-width) that keep fits out of degenerate corners; used by
# experiments/soc_gb_eval.py (penalty residual = log(v / centre) / width, times --prior_w).
#  f0, k0: the initial dip (~25-35% of initial members gone within ~20 steps in every run, any controls);
#  rec: "disappointed former members need time" -> tens of steps; N: sizes a few x the largest adopter counts seen;
#  ip, p0, wom: keep the offer curve and organic growth in the range every well-behaved fit lands in.
PRIORS = {
    'f0': (0.4, 0.35, 'log'), 'k0': (0.09, 0.5, 'log'), 'rec': (0.035, 0.6, 'log'),
    'Na': (650.0, 0.4, 'log'), 'Nb': (500.0, 0.4, 'log'),
    'ip': (1.3, 0.4, 'log'), 'p0': (0.0009, 0.7, 'log'),
    'wom_a': (0.035, 0.7, 'log'), 'wom_b': (0.035, 0.7, 'log'),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['Na']
    f0 = P['f0']
    # M0a M0b | MPa MPb | Xa Xb | Q0a Q0b | QPa QPb | PQa PQb | PMa PMb | Da Db | Rel
    return [y0[0] * (1 - f0), y0[1] * (1 - f0), z, z, y0[0] * f0, y0[1] * f0,
            z, z, z, z, z, z, z, z, z, z, z]


def step(x, u, P, xp):
    (M0a, M0b, MPa, MPb, Xa, Xb, Q0a, Q0b, QPa, QPb, PQa, PQb, PMa, PMb, Da, Db, Rel) = x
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
    att = 1.0 + P['ia'] * (inc * 0.5) ** P['ip']
    ia_ = xp.minimum(aw_a * att, 1.0) * Pa
    ib_ = xp.minimum(aw_b * att, 1.0) * Pb
    w = xp.minimum(inc / IREF, 1.0)                       # promised share of the new cohort
    cap = xp.relu(P['W'] - P['load'] * (Ma + Mb))
    dem = P['onb'] * (Q0a + Q0b + QPa + QPb) + 1e-9
    frac = xp.minimum(cap / dem, 1.0) * P['onb']
    o0a, o0b, oPa, oPb = Q0a * frac, Q0b * frac, QPa * frac, QPb * frac
    pqa, pqb = PQa / (QPa + 1e-9), PQb / (QPb + 1e-9)     # mean promise of waiting cohorts
    pma, pmb = PMa / (MPa + 1e-9), PMb / (MPb + 1e-9)     # mean promise of promised members
    kg, gp, cb = P['kg'], P['gp'], P['cb']
    ga = xp.minimum(cb + kg * xp.relu(pma - inc) ** gp, 0.9)
    gb = xp.minimum(cb + kg * xp.relu(pmb - inc) ** gp, 0.9)
    qga = xp.minimum(kg * xp.relu(pqa - inc) ** gp, 0.9)
    qgb = xp.minimum(kg * xp.relu(pqb - inc) ** gp, 0.9)
    c0a, c0b = cb * M0a, cb * M0b
    cPa, cPb = ga * MPa, gb * MPb
    cXa, cXb = P['k0'] * Xa, P['k0'] * Xb
    qla, qlb = qga * QPa, qgb * QPb
    r = P['rec']
    x = [M0a + o0a - c0a, M0b + o0b - c0b, MPa + oPa - cPa, MPb + oPb - cPb, Xa - cXa, Xb - cXb,
         Q0a + ia_ * (1 - w) - o0a, Q0b + ib_ * (1 - w) - o0b,
         QPa + ia_ * w - oPa - qla, QPb + ib_ * w - oPb - qlb,
         PQa + ia_ * w * inc - (oPa + qla) * pqa, PQb + ib_ * w * inc - (oPb + qlb) * pqb,
         PMa + oPa * pqa - cPa * pma, PMb + oPb * pqb - cPb * pmb,
         Da + c0a + cPa + cXa + qla - r * Da, Db + c0b + cPb + cXb + qlb - r * Db,
         Rel + P['rel_gain'] * seeding * bridge - Rel / P['rel_tau']]
    return x, [x[0] + x[2] + x[4], x[1] + x[3] + x[5]]
