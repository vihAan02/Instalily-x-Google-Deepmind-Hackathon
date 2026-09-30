"""Ad auction grey-box v2: NESTED AUDIENCE SEGMENTS.

Same mechanisms as ad_auction_core (budget pacing, audience depletion, 3-stage fulfillment pipeline), but the
reachable audience is split into nested segments along targeting breadth (brief: "broader targeting contains narrower
audiences"). Segment i covers breadth (lo_i, hi_i]; a targeting breadth b reaches segment i with coverage
clip((b - lo_i)/(hi_i - lo_i), 0, 1). Each segment has its own availability R_i (starts at 1, depleted by won exposure,
recovers at rate recov whether targeted or not), and its own win probability (w_seg shifts the logit with the segment's
position: outer audiences can be harder or easier to win). So after a long recovery at breadth 0.55 the outer segments
are fresh -> a broad pulse sees a spend spike and an opportunity mix dominated by outer segments.

Every state relaxes to a control-set level with a finite time constant (R_i -> 1 at rate recov, pipeline drains).
"""
import numpy as np

EDGES = np.concatenate([[0.0], np.linspace(0.1, 1.0, 19)])   # base segment (0, 0.1] + 18 bins of 0.05
LO, HI = EDGES[:-1], EDGES[1:]
MID = 0.5 * (LO + HI)
N = len(LO)

PARAMS = {
    'opp': (1.0, 2000.0, 150.0), 'opp_pow': (0.2, 4.0, 1.5),
    'w_a': (-5.0, 5.0, 1.0), 'w_b': (0.1, 10.0, 1.2), 'w_br': (-5.0, 5.0, 0.0), 'w_seg': (-8.0, 8.0, 0.0),
    'wmax': (0.2, 1.0, 0.9),
    'price': (0.05, 5.0, 1.5), 'price_pow': (0.0, 2.0, 0.1),
    'expo': (0.0, 2.0, 0.2), 'recov': (0.0, 0.2, 0.02),
    'conv': (0.0, 2.0, 0.3), 'conv_br': (-2.0, 2.0, 0.0), 'stage': (0.05, 1.0, 0.2),
    'fcap': (0.5, 20.0, 6.0), 'work_br': (0.0, 5.0, 0.0),
    'rival': (0.0, 2.0, 0.0), 'tau_r': (2.0, 300.0, 30.0),
}


def _col(v, like):
    """Broadcast a per-segment vector (N,) against a parameter-shaped array (scalar or (K,))."""
    return v.reshape((N,) + (1,) * np.ndim(like))


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + P['opp'] * 0.0
    R = np.ones((N,) + np.shape(z))
    return [R, z, z, z, z]   # R_i, pipeline stages P1, P2, P3, rival pressure


def step(x, u, P, xp):
    R, P1, P2, P3, rv = x
    bid, budget, breadth = u[0], u[1], u[2]
    z = P['opp'] * 0.0
    p = P['opp_pow']
    size = _col(HI, z) ** p - _col(LO, z) ** p                         # segment sizes, total 1 at breadth 1
    cov = _col(np.clip((breadth - LO) / (HI - LO), 0.0, 1.0), z)
    avail = size * cov * R                                              # reachable opportunity share per segment
    lb = np.log(bid + 1e-3)
    logit = P['w_b'] * (lb - P['w_a']) + P['w_br'] * breadth - P['rival'] * rv
    wp_i = P['wmax'] * xp.sigmoid(logit + P['w_seg'] * (_col(MID, z) - 0.55))
    A = avail.sum(0)
    W = (avail * wp_i).sum(0)                                           # opp-weighted win probability mass
    price = P['price'] * bid ** P['price_pow']
    desired = P['opp'] * W * price
    spend = np.maximum(xp.smin(desired, budget, 1.0), 0.0)
    part = spend / (desired + 1e-6)
    wr = part * W / (A + 1e-9)
    wins_i = P['opp'] * part * avail * wp_i                             # won impressions per segment
    starts = P['conv'] * (1.0 + P['conv_br'] * (breadth - 0.55)) * (wins_i * R).sum(0)
    work = 1.0 + P['work_br'] * breadth
    out1 = P['stage'] * P1
    out2 = P['stage'] * P2
    done = xp.smin(P['stage'] * P3, P['fcap'] / work, 1.0)
    P1 = P1 + starts - out1
    P2 = P2 + out1 - out2
    P3 = P3 + out2 - done
    expo_pc = part * cov * wp_i * R                                     # per-capita won exposure in each segment
    R = R + P['recov'] * (1.0 - R) - P['expo'] * expo_pc * R
    R = np.clip(R, 0.0, 1.0)
    rv = rv + (W / (A + 1e-9) - rv) / P['tau_r']
    return [R, P1, P2, P3, rv], [wr, spend, done]
