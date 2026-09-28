"""Epidemic grey-box (numpy/torch agnostic). One well-mixed population, SEIRS + referral delay +
waiting list + capped beds, masks/school scale transmission through a behavioral lag, vaccination
limited by clinic capacity that hospital pressure reduces. Units: persons, ticks = days."""

# name -> (lo, hi, init) in physical units; fitted in logit space between lo and hi
PARAMS = {
    'beta': (0.05, 3.0, 0.6), 'sigma': (0.05, 1.0, 0.4), 'gamma': (0.02, 1.0, 0.2), 'omega': (1e-4, 0.05, 0.005),
    'N': (5e3, 2e5, 3e4), 'r0': (0.0, 0.95, 0.3), 'e_ratio': (0.1, 10.0, 1.5), 'i_ratio': (0.5, 20.0, 3.0),
    'a_mask': (0.0, 0.95, 0.4), 'a_school': (0.0, 0.95, 0.3), 'a_joint': (-0.5, 0.5, 0.0), 'tau_b': (1.0, 60.0, 5.0),
    'h_frac': (0.001, 0.5, 0.1), 'delta': (0.02, 1.0, 0.2), 'los': (2.0, 60.0, 10.0), 'beds': (100.0, 200.0, 155.0),
    'leave': (0.0, 0.5, 0.05), 'v_eff': (0.0, 5.0, 1.0), 'k_clinic': (0.0, 1.0, 0.5), 'd_ratio': (0.0, 5.0, 0.5),
    'fatigue': (0.0, 0.05, 0.0), 'tau_f': (5.0, 500.0, 100.0),
}
STATE = ['S', 'E', 'I', 'R', 'D', 'W', 'H', 'm', 's', 'f']


def init_state(y0, P, xp):
    cases, hosp = y0[0], y0[1]
    N = P['N']
    I = cases * P['i_ratio']
    E = cases * P['e_ratio']
    R = P['r0'] * N
    S = xp.relu(N - I - E - R - hosp)
    D = cases * P['d_ratio']
    zero = cases * 0.0
    return [S, E, I, R, D, zero, hosp, zero, zero, zero]


def step(x, u, P, xp):
    S, E, I, R, D, W, H, m, s, f = x
    school, mask, vacc = u[0], u[1], u[2]
    lag = 1.0 / P['tau_b']
    m = m + lag * (mask - m)
    s = s + lag * (school - s)
    stress = mask + school
    f = f + (stress - f) / P['tau_f']
    trans = (1.0 - P['a_mask'] * m) * (1.0 - P['a_school'] * s) * (1.0 + P['a_joint'] * m * s) * (1.0 + P['fatigue'] * P['tau_f'] * f * 0.0 + P['fatigue'] * f)
    N = P['N']
    new_inf = xp.minimum(P['beta'] * trans * S * I / N, S)
    onset = P['sigma'] * E
    recov = P['gamma'] * I
    clinic = xp.relu(1.0 - P['k_clinic'] * H / P['beds'])
    vac = xp.minimum(vacc * P['v_eff'] * clinic * S, S - new_inf)
    wane = P['omega'] * R
    S = S - new_inf - vac + wane
    E = E + new_inf - onset
    I = I + onset - recov
    R = R + recov + vac - wane
    ref_in = P['h_frac'] * onset
    ref_out = P['delta'] * D
    D = D + ref_in - ref_out
    W = W + ref_out
    disch = H / P['los']
    free = xp.relu(P['beds'] - H + disch)
    adm = xp.smin(W, free, 1.0)
    W = xp.relu(W - adm) * (1.0 - P['leave'])
    H = H - disch + adm
    return [S, E, I, R, D, W, H, m, s, f], [onset, H]
