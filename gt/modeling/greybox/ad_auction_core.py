"""Ad auction grey-box. Reachable audience R (fraction, starts at 1) is depleted by exposure/conversions and recovers.
Win probability is logistic in log(bid) (breadth shifts competition); budget pacing scales participation when the
desired spend exceeds budget_cap. Wins start purchases that pass a 3-stage pipeline limited by fulfillment capacity
(work per purchase grows with breadth). Controls: bid, budget_cap, targeting_breadth."""

PARAMS = {
    'opp': (1.0, 500.0, 60.0), 'opp_pow': (0.0, 2.0, 1.0),
    'w_a': (-5.0, 5.0, 0.0), 'w_b': (0.1, 10.0, 1.5), 'w_br': (-5.0, 5.0, 0.0), 'wmax': (0.2, 1.0, 0.6),
    'price': (0.05, 3.0, 0.8), 'price_pow': (0.0, 2.0, 1.0),
    'expo': (0.0, 0.05, 0.005), 'recov': (0.0, 0.2, 0.02), 'r_floor': (0.0, 0.9, 0.2),
    'conv': (0.0, 1.0, 0.2), 'conv_br': (-2.0, 2.0, 0.0), 'stage': (0.05, 1.0, 0.4),
    'fcap': (0.5, 20.0, 5.0), 'work_br': (0.0, 5.0, 1.0), 'sat': (0.0, 0.1, 0.01),
    'rival': (0.0, 2.0, 0.0), 'tau_r': (2.0, 300.0, 30.0),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0
    return [z + 1.0, z, z, z, z]   # R, pipeline stages P1, P2, P3, rival pressure


def step(x, u, P, xp):
    R, P1, P2, P3, rv = x
    bid, budget, breadth = u[0], u[1], u[2]
    lb = xp.log(bid + 1e-3)
    wprob = P['wmax'] * xp.sigmoid(P['w_b'] * (lb - P['w_a']) + P['w_br'] * breadth - P['rival'] * rv)
    opp = P['opp'] * breadth ** P['opp_pow'] * (P['r_floor'] + (1.0 - P['r_floor']) * R)
    price = P['price'] * bid ** P['price_pow']
    desired = opp * wprob * price
    spend = xp.maximum(xp.smin(desired, budget, 1.0), 0.0)   # soft-min goes negative when bid == 0 -> NaN state
    part = spend / (desired + 1e-6)
    wr = part * wprob
    wins = wr * opp
    starts = P['conv'] * (1.0 + P['conv_br'] * (breadth - 0.55)) * wins * R
    work = 1.0 + P['work_br'] * breadth
    out1 = P['stage'] * P1
    out2 = P['stage'] * P2
    done = xp.smin(P['stage'] * P3, P['fcap'] / work, 1.0)
    P1 = P1 + starts - out1
    P2 = P2 + out1 - out2
    P3 = P3 + out2 - done
    R = R + P['recov'] * (1.0 - R) - P['expo'] * wins * R - P['sat'] * done
    R = xp.maximum(R, 0.0)
    rv = rv + (wprob - rv) / P['tau_r']
    return [R, P1, P2, P3, rv], [wr, spend, done]
