"""Ad auction grey-box v2c: nested audience segments, two removal pools and PREPARATION (priming) per segment.

Q_i = prepared share of segment i (starts at 0: "people are available and unprepared"); won exposure prepares people
(rate prep), preparation fades at rate qdec; starts per won exposure scale with q0 + (1 - q0) Q_i, so a freshly reached
audience converts slowly until introduced ("broad introduction may change the effect of later follow-up").


Segments as in ad_core_seg (nested along targeting breadth, sizes ~ b^opp_pow, per-segment win logit shift w_seg).
Per segment i: F_i = fatigued share (repeated won exposure removes people temporarily, recovers at rate recov),
C_i = committed/cooling share (people who started a purchase stay unavailable until they come back at rate crec;
brief: "converted customers take time to become available again"). Available share R_i = max(1 - F_i - C_i, 0).
Budget pacing, 3-stage fulfillment pipeline and the rival EMA as in ad_auction_core. Every state relaxes to a
control-set level with a finite time constant.
"""
import numpy as np

EDGES = np.concatenate([[0.0], np.linspace(0.1, 1.0, 19)])
LO, HI = EDGES[:-1], EDGES[1:]
MID = 0.5 * (LO + HI)
N = len(LO)

PARAMS = {
    'opp': (1.0, 2000.0, 150.0), 'opp_pow': (0.2, 4.0, 1.8),
    'w_a': (-5.0, 5.0, 1.2), 'w_b': (0.1, 10.0, 1.1), 'w_br': (-5.0, 5.0, -0.3), 'w_seg': (-8.0, 8.0, 0.0),
    'wmax': (0.2, 1.0, 0.99),
    'price': (0.05, 5.0, 1.0), 'price_pow': (0.0, 2.0, 0.05),
    'expo': (0.0, 2.0, 0.1), 'recov': (0.0, 0.3, 0.03), 'epow': (0.0, 2.0, 1.0),
    'sat': (0.0, 5.0, 0.2), 'crec': (0.002, 0.5, 0.03),
    'conv': (0.0, 2.0, 0.5), 'conv_br': (-2.0, 2.0, -0.5), 'stage': (0.05, 1.0, 0.18),
    'fcap': (0.5, 20.0, 6.4), 'work_br': (0.0, 5.0, 0.0),
    'rival': (0.0, 2.0, 0.0), 'tau_r': (2.0, 300.0, 30.0),
    'prep': (0.0, 5.0, 0.3), 'qdec': (0.0, 0.2, 0.01), 'q0': (0.0, 1.0, 0.3),
}


def _col(v, like):
    return v.reshape((N,) + (1,) * np.ndim(like))


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + P['opp'] * 0.0
    zz = np.zeros((N,) + np.shape(z))
    return [zz, zz.copy(), zz.copy(), z, z, z, z]   # F_i, C_i, Q_i, pipeline P1, P2, P3, rival pressure


def step(x, u, P, xp):
    F, C, Q, P1, P2, P3, rv = x
    bid, budget, breadth = u[0], u[1], u[2]
    z = P['opp'] * 0.0
    p = P['opp_pow']
    size = _col(HI, z) ** p - _col(LO, z) ** p
    cov = _col(np.clip((breadth - LO) / (HI - LO), 0.0, 1.0), z)
    R = np.maximum(1.0 - F - C, 0.0)
    avail = size * cov * R
    lb = np.log(bid + 1e-3)
    logit = P['w_b'] * (lb - P['w_a']) + P['w_br'] * breadth - P['rival'] * rv
    wp_i = P['wmax'] * xp.sigmoid(logit + P['w_seg'] * (_col(MID, z) - 0.55))
    A = avail.sum(0)
    W = (avail * wp_i).sum(0)
    price = P['price'] * bid ** P['price_pow']
    desired = P['opp'] * W * price
    spend = np.maximum(xp.smin(desired, budget, 1.0), 0.0)
    part = spend / (desired + 1e-6)
    wr = part * W / (A + 1e-9)
    expo_pc = part * cov * wp_i * R                        # per-capita won exposure in each segment (share of segment)
    starts_pc = P['conv'] * (1.0 + P['conv_br'] * (breadth - 0.55)) * expo_pc * R * (P['q0'] + (1.0 - P['q0']) * Q)
    starts = P['opp'] * (size * starts_pc).sum(0)
    work = 1.0 + P['work_br'] * breadth
    out1 = P['stage'] * P1
    out2 = P['stage'] * P2
    done = xp.smin(P['stage'] * P3, P['fcap'] / work, 1.0)
    P1 = P1 + starts - out1
    P2 = P2 + out1 - out2
    P3 = P3 + out2 - done
    F = F + P['expo'] * expo_pc * R ** P['epow'] - P['recov'] * F
    C = C + P['sat'] * starts_pc - P['crec'] * C
    Q = Q + P['prep'] * part * cov * wp_i * (1.0 - Q) - P['qdec'] * Q
    F = np.clip(F, 0.0, 1.0); C = np.clip(C, 0.0, 1.0); Q = np.clip(Q, 0.0, 1.0)
    rv = rv + (W / (A + 1e-9) - rv) / P['tau_r']
    return [F, C, Q, P1, P2, P3, rv], [wr, spend, done]
