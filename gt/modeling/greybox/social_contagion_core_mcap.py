"""Social contagion grey-box: two communities, potential -> onboarding queue -> adopters -> disappointed -> potential.
Interest from seeding (split local/bridge), word of mouth, cross-community introductions; incentive attracts;
onboarding limited by a shared workforce also loaded by existing members; churn rises when incentive falls below
an adaptive expectation; disappointed wait before reconsidering. Controls: seeding, incentive, bridge_outreach."""

PARAMS = {
    'Na': (100.0, 2000.0, 400.0), 'Nb': (100.0, 2000.0, 300.0),
    'seed_eff': (0.0, 0.2, 0.02), 'split_a': (0.0, 1.0, 0.6),
    'wom_a': (0.0, 1.0, 0.1), 'wom_b': (0.0, 1.0, 0.1), 'bridge_eff': (0.0, 2.0, 0.3),
    'inc_attr': (0.0, 3.0, 0.5), 'cap': (0.5, 50.0, 8.0), 'load': (0.0, 0.1, 0.01), 'onb': (0.01, 1.0, 0.2),
    'churn0': (0.0, 0.1, 0.01), 'churn_gap': (0.0, 0.5, 0.05), 'tau_e': (1.0, 300.0, 30.0),
    'inc_ret': (0.0, 2.0, 0.2), 'reconsider': (0.001, 0.2, 0.02), 'gap_pow': (0.5, 3.0, 1.0),
    'mcap': (150.0, 1000.0, 390.0), 'mcap_k': (0.05, 5.0, 1.0),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0
    return [y0[0], y0[1], z, z, z, z, z]   # Aa, Ab, Qa, Qb, Da, Db, expectation


def step(x, u, P, xp):
    Aa, Ab, Qa, Qb, Da, Db, E = x
    seeding, inc, bridge = u[0], u[1], u[2]
    Pa = xp.relu(P['Na'] - Aa - Qa - Da)
    Pb = xp.relu(P['Nb'] - Ab - Qb - Db)
    attract = 1.0 + P['inc_attr'] * inc
    local = seeding * (1.0 - bridge)
    int_a = (P['seed_eff'] * local * P['split_a'] + P['wom_a'] * Aa / P['Na']
             + P['bridge_eff'] * bridge * (seeding * P['seed_eff'] + Ab / P['Nb']) * 0.5) * attract * Pa
    int_b = (P['seed_eff'] * local * (1.0 - P['split_a']) + P['wom_b'] * Ab / P['Nb']
             + P['bridge_eff'] * bridge * (seeding * P['seed_eff'] + Aa / P['Na']) * 0.5) * attract * Pb
    int_a = xp.minimum(int_a, Pa)
    int_b = xp.minimum(int_b, Pb)
    capacity = xp.relu(P['cap'] - P['load'] * (Aa + Ab))
    gap_e = E - inc
    churn_now = xp.minimum(P['churn0'] / (1.0 + P['inc_ret'] * inc) + P['churn_gap'] * xp.relu(gap_e) ** P['gap_pow'], 0.9)
    room = xp.relu(P['mcap'] - (Aa + Ab) * (1.0 - churn_now))      # member capacity (hard plateau)
    capacity = xp.smin(capacity, room, P['mcap_k'])
    demand = P['onb'] * (Qa + Qb) + 1e-9
    frac = xp.minimum(capacity / demand, 1.0)
    on_a = P['onb'] * Qa * frac
    on_b = P['onb'] * Qb * frac
    gap = xp.relu(E - inc)
    churn = P['churn0'] / (1.0 + P['inc_ret'] * inc) + P['churn_gap'] * gap ** P['gap_pow']
    churn = xp.minimum(churn, 0.9)
    ch_a = churn * Aa
    ch_b = churn * Ab
    back_a = P['reconsider'] * Da
    back_b = P['reconsider'] * Db
    Aa = Aa + on_a - ch_a
    Ab = Ab + on_b - ch_b
    Qa = Qa + int_a - on_a
    Qb = Qb + int_b - on_b
    Da = Da + ch_a - back_a
    Db = Db + ch_b - back_b
    E = E + (inc - E) / P['tau_e']
    return [Aa, Ab, Qa, Qb, Da, Db, E], [Aa, Ab]
