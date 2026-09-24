"""Hospital queue grey-box: arrivals (base + electives + returning patients) join a capped system
(overflow referred elsewhere); assessment then treatment, each a 2-stage pipeline limited by work capacity split by
diagnostic_allocation; staff work = staffing * (1 + overtime gain) reduced by fatigue (built by overtime),
orientation (after staffing increases) and follow-up diversion; follow-up prevents delayed returns; wait_time is a
lagged estimate of waiting / throughput. Controls: staffing, elective_scheduling, diagnostic_allocation,
urgent_priority, overtime, followup_capacity."""

PARAMS = {
    'lam0': (2.0, 30.0, 11.5), 'lam_e': (0.0, 3.0, 1.0), 'cap': (200.0, 450.0, 327.0),
    'ka': (0.1, 10.0, 2.0), 'kt': (0.1, 10.0, 1.5), 'ot_gain': (0.0, 2.0, 0.5),
    'rate_a': (0.1, 1.0, 0.5), 'rate_t': (0.02, 1.0, 0.3),
    'fat_eff': (0.0, 0.9, 0.3), 'tau_f': (2.0, 400.0, 50.0),
    'ori_eff': (0.0, 0.9, 0.2), 'tau_o': (2.0, 200.0, 20.0),
    'fu_cost': (0.0, 0.5, 0.1), 'ret_frac': (0.0, 0.5, 0.1), 'fu_eff': (0.0, 1.0, 0.8), 'ret_rate': (0.005, 0.3, 0.05),
    'tau_w': (1.0, 200.0, 30.0), 'w_scale': (0.1, 5.0, 1.0), 'urg_eff': (-1.0, 1.0, 0.0),
    'q0_wait': (0.0, 1.0, 0.5), 'leave': (0.0, 0.1, 0.0),
}


def init_state(y0, P, xp):
    wait, q = y0[0], y0[1]
    z = q * 0.0
    Wq = P['q0_wait'] * q
    A1 = (1.0 - P['q0_wait']) * q
    return [Wq, A1, z, z, z, z, z, z, z, z + 20.0, wait]   # Wq, A1, A2, Tq, T1, T2, F, O, Ret, staff_ema, W


def step(x, u, P, xp):
    Wq, A1, A2, Tq, T1, T2, F, O, Ret, sema, W = x
    staffing, elect, diag, urg, ot, fu = u[0], u[1], u[2], u[3], u[4], u[5]
    F = F + (ot - F) / P['tau_f']
    O = O + (xp.relu(staffing - sema) / 20.0 - O / P['tau_o'])
    sema = sema + (staffing - sema) / P['tau_o']
    work = staffing * (1.0 + P['ot_gain'] * ot) * (1.0 - P['fat_eff'] * F) * (1.0 - P['ori_eff'] * xp.minimum(O, 1.0)) \
        * (1.0 - P['fu_cost'] * fu)
    work = xp.relu(work)
    returns = P['ret_rate'] * Ret
    arrivals = P['lam0'] + P['lam_e'] * elect + returns
    total = Wq + A1 + A2 + Tq + T1 + T2
    admitted = xp.smin(arrivals, xp.relu(P['cap'] - total), 1.0)
    Wq = Wq + admitted - P['leave'] * Wq
    # assessment
    a_cap = work * diag * P['ka'] * (1.0 + P['urg_eff'] * (urg - 0.6))
    start_a = xp.smin(Wq, xp.relu(a_cap - A1 - A2) + 1e-6, 1.0)
    fa1 = P['rate_a'] * A1; fa2 = P['rate_a'] * A2
    Wq = Wq - start_a
    A1 = A1 + start_a - fa1
    A2 = A2 + fa1 - fa2
    Tq = Tq + fa2
    # treatment
    t_cap = work * (1.0 - diag) * P['kt']
    start_t = xp.smin(Tq, xp.relu(t_cap - T1 - T2) + 1e-6, 1.0)
    ft1 = P['rate_t'] * T1; disch = P['rate_t'] * T2
    Tq = Tq - start_t
    T1 = T1 + start_t - ft1
    T2 = T2 + ft1 - disch
    Ret = Ret + P['ret_frac'] * disch * (1.0 - P['fu_eff'] * fu) - returns
    q = Wq + A1 + A2 + Tq + T1 + T2
    W = W + (P['w_scale'] * (Wq + Tq) / (disch + 1.0) - W) / P['tau_w']
    return [Wq, A1, A2, Tq, T1, T2, F, O, Ret, sema, W], [W, q, disch]
