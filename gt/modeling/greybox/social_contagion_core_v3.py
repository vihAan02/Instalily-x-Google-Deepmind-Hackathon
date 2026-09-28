"""Social contagion grey-box v3 (Sun 27th): the ad_auction design applied to social.

Why: the ad_auction core transfers (public 0.868) because every hidden state relaxes to a level set by the current
controls with a finite time constant, the model starts from the fixed reference state, and nothing drifts over 4,000
steps. The old social core grows members by word of mouth out of a finite potential pool, so its zero-control level
depends on community sizes our <=800-step runs cannot identify (fits put it anywhere from 73 to 115 adopters).

Structure per community c in {a, b} (facts from runs 001-006 in brackets):
  O_c  organic (relationship-led / deliberative) members; relax to a fitted level L_c at rate r_o
       [zero-control tails: a -> ~90, b -> ~77, tau ~100]; start at the non-fragile initial members.
  X_c  fragile initial members (share f0), leave at k0 whatever the controls [25-35% dip in the first ~20 steps].
  Q_c  onboarding queue fed by seeding: local seeding (1 - bridge) split by split_a, bridge seeding introduces
       people through the OTHER community's members [bridge alone does nothing: run 006]; offer attractiveness
       1 + ia (inc/2)^ip; interest scales with the still-reachable audience relu(K_c - members - queue - D_c)/K_c.
       Onboarding capacity relu(W - load * all members) is shared by both queues [saturation ~240/150 at full pulse;
       members keep arriving ~15 steps after seeding stops: run 006]; queuers abandon at qa.
  S_c  seeded members without a paid promise: churn cs_c [slow decay after seeding stops: run 004, 006].
  P_c  promised members (onboarded while an offer >= IREF was on), mean promise PM_c / P_c: extra churn
       kg * relu(promise - inc)^gp [incentive cut crashes them within ~20 steps even under max seeding: run 005].
  D_c  disappointed former members; reconsider (become reachable again) at rate rec [slow regrowth after crashes].
Observables: adopters_c = O_c + X_c + S_c + P_c.
"""

PARAMS = {
    'La': (40.0, 200.0, 90.0), 'Lb': (30.0, 200.0, 77.0), 'r_o': (0.001, 0.1, 0.01),
    'f0': (0.0, 0.7, 0.3), 'k0': (0.02, 0.5, 0.1),
    'seed_eff': (0.0, 0.3, 0.04), 'split_a': (0.3, 1.0, 0.7), 'g_br': (0.0, 3.0, 0.5),
    'ia': (0.0, 5.0, 0.5), 'ip': (0.3, 4.0, 1.0),
    'Ka': (150.0, 3000.0, 600.0), 'Kb': (150.0, 3000.0, 400.0),
    'W': (2.0, 80.0, 20.0), 'load': (0.0, 0.1, 0.02), 'onb': (0.02, 1.0, 0.2), 'qa': (0.0, 0.2, 0.01),
    'phi': (0.0, 1.0, 0.6),
    'cs_a': (0.0, 0.1, 0.01), 'cs_b': (0.0, 0.1, 0.005), 'kg': (0.0, 0.5, 0.05), 'gp': (0.4, 2.0, 1.0),
    'rec': (0.002, 0.3, 0.03),
}
IREF = 1.0


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['La']
    f0 = P['f0']
    # Oa Ob | Xa Xb | Q0a Q0b (unpromised queue) | QPa QPb (promised queue) | PQa PQb (their promise mass)
    # | Sa Sb | Pa Pb | PMa PMb (promise mass of promised members) | Da Db
    return [y0[0] * (1 - f0), y0[1] * (1 - f0), y0[0] * f0, y0[1] * f0] + [z] * 14


def step(x, u, P, xp):
    Oa, Ob, Xa, Xb, Q0a, Q0b, QPa, QPb, PQa, PQb, Sa, Sb, Pa, Pb, PMa, PMb, Da, Db = x
    seeding, inc, bridge = u[0], u[1], u[2]
    Ma = Oa + Xa + Sa + Pa
    Mb = Ob + Xb + Sb + Pb
    Qa, Qb = Q0a + QPa, Q0b + QPb
    att = 1.0 + P['ia'] * (inc * 0.5) ** P['ip']
    local = seeding * (1.0 - bridge)
    cross = seeding * bridge
    reach_a = xp.relu(P['Ka'] - Ma - Qa - Da) * 0.01
    reach_b = xp.relu(P['Kb'] - Mb - Qb - Db) * 0.01
    ia_ = P['seed_eff'] * att * (local * P['split_a'] + P['g_br'] * cross * Mb * 0.01) * reach_a
    ib_ = P['seed_eff'] * att * (local * (1.0 - P['split_a']) + P['g_br'] * cross * Ma * 0.01) * reach_b
    w = P['phi'] * xp.minimum(inc / IREF, 1.0)                 # promised share of new interest
    # onboarding through the shared workforce (pro rata over all queuers)
    cap = xp.relu(P['W'] - P['load'] * (Ma + Mb))
    dem = P['onb'] * (Qa + Qb) + 1e-9
    frac = xp.minimum(cap / dem, 1.0) * P['onb']
    kg, gp = P['kg'], P['gp']
    pqa, pqb = PQa / (QPa + 1e-9), PQb / (QPb + 1e-9)          # mean promise of waiting promised cohorts
    pma, pmb = PMa / (Pa + 1e-9), PMb / (Pb + 1e-9)            # mean promise of promised members
    gqa = xp.minimum(kg * xp.relu(pqa - inc) ** gp, 0.9)
    gqb = xp.minimum(kg * xp.relu(pqb - inc) ** gp, 0.9)
    gpa = xp.minimum(P['cs_a'] + kg * xp.relu(pma - inc) ** gp, 0.9)
    gpb = xp.minimum(P['cs_b'] + kg * xp.relu(pmb - inc) ** gp, 0.9)
    o0a, o0b, oPa, oPb = Q0a * frac, Q0b * frac, QPa * frac, QPb * frac
    qa = P['qa']
    lPa = xp.minimum(gqa + qa, 0.95) * QPa                     # promised queuers giving up
    lPb = xp.minimum(gqb + qa, 0.95) * QPb
    l0a, l0b = qa * Q0a, qa * Q0b
    csa, csb = P['cs_a'] * Sa, P['cs_b'] * Sb
    cpa, cpb = gpa * Pa, gpb * Pb
    cxa, cxb = P['k0'] * Xa, P['k0'] * Xb
    r = P['rec']
    xn = [Oa + P['r_o'] * (P['La'] - Oa), Ob + P['r_o'] * (P['Lb'] - Ob),
          Xa - cxa, Xb - cxb,
          Q0a + ia_ * (1.0 - w) - o0a - l0a, Q0b + ib_ * (1.0 - w) - o0b - l0b,
          QPa + ia_ * w - oPa - lPa, QPb + ib_ * w - oPb - lPb,
          xp.relu(PQa + ia_ * w * inc - (oPa + lPa) * pqa), xp.relu(PQb + ib_ * w * inc - (oPb + lPb) * pqb),
          Sa + o0a - csa, Sb + o0b - csb,
          Pa + oPa - cpa, Pb + oPb - cpb,
          xp.relu(PMa + oPa * pqa - cpa * pma), xp.relu(PMb + oPb * pqb - cpb * pmb),
          Da + csa + cpa + cxa + lPa + l0a - r * Da, Db + csb + cpb + cxb + lPb + l0b - r * Db]
    return xn, [xn[0] + xn[2] + xn[10] + xn[12], xn[1] + xn[3] + xn[11] + xn[13]]
