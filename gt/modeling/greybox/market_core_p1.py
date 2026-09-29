"""Market grey-box p1. Observables: price, volume, depth. Controls: interest_rate, transaction_tax.

Built from what the six runs show directly (see docs/market/opt_tue.md):

* **Lagged commitments.** Price keeps moving for ~10-20 steps after a policy changes (run 002: price still falls
  into the recovery after t=115 and still rises after the pulse starts at t=180). Desired customer flow therefore
  passes a two-stage preparation -> execution pipeline; a new policy does not cancel what is already committed.
* **Finite, replenishing trading capacity.** The first pulse after a reset moves price 24-27 units; later pulses in
  the same run move it 4-6 (002/005/006). Trading consumes customers' working cash K (production consumes cash,
  final consumption returns revenue), so the cumulative price response to a pulse is bounded and recovers slowly.
  This replaces v12's permanent rate-driven equilibrium shift, which sent the long-run rate-only price to 58 -- a
  level the public board says is wrong (v3 at +3.1 and v21 at -3.2 both lost, so v4's level is near the optimum).
* **A taxed opening burst costs capacity.** Run 004 applies the pulse at t=0, so the reset volume burst is taxed
  and financed: its 200-step pulse moves price only -14 (-0.07/step) and strands dealer inventory (depth -> 10),
  while 002's otherwise identical pulse 30 steps later moves price -12.6 in 35 steps (-0.36/step, depth 41).
* **Tax-gated trend following.** After a rate-only pulse price does not recover (006: flat 78-80 for 40 steps, then
  falls again); after a pulse that included tax it recovers at +0.25/step (001). Investors shift exposure toward
  recently successful strategies and the transaction tax makes those unattractive, so participation n (high when
  |momentum| is large and tax low) both feeds the trend and suppresses reversion.
* **Depth is dealer capacity net of tied-up inventory.** Executed flow and the absorbed burst build dealer
  inventory I; outside hedging clears it at a capacity-limited rate that the tax slows. Depth in turn limits
  execution, which is what freezes price in run 004.
"""

PARAMS = {
    # fundamental and reversion (kru: price above the fundamental reverts at kr*kru)
    'pf': (80.0, 108.0, 95.0), 'pr': (0.0, 6.0, 1.0), 'kr': (0.0, 0.04, 0.009), 'kru': (0.0, 1.5, 0.45),
    # desired sell pressure: financing cost of the interest rate, damped by tax friction
    'ar': (0.0, 4.0, 1.0), 'at': (0.0, 1.0, 0.3), 'rho': (0.02, 0.8, 0.12),
    # execution and price impact
    'kp': (0.0, 4.0, 0.65), 'dh': (1.0, 60.0, 15.0),
    # trading capacity (working cash): drained by executed flow, dearer under tax, slowly replenished
    'kc': (0.0, 0.4, 0.03), 'ct': (0.0, 5.0, 1.0), 'kk': (0.0, 0.05, 0.008),
    # momentum and trend-follower participation
    'km': (0.01, 0.6, 0.1), 'gm': (0.0, 3.0, 0.4),
    'b0': (-8.0, 4.0, -1.0), 'bt': (0.0, 16.0, 5.0), 'bm': (0.0, 60.0, 15.0), 'an': (0.005, 0.4, 0.05),
    # dealer inventory and depth
    'kf': (0.0, 1.0, 0.15), 'hc': (0.0, 0.5, 0.06), 'ih': (0.01, 3.0, 0.3), 'gh': (0.0, 1.0, 0.8),
    'dmax': (60.0, 130.0, 90.0), 'kt': (0.0, 4.0, 1.0), 'ki': (0.0, 4.0, 1.0), 'ad': (0.01, 0.8, 0.15),
    # opening burst: two-sided trading as the market initialises (volume and dealer inventory, no net price impact)
    'eb': (0.02, 0.9, 0.25), 'kb': (0.0, 200.0, 70.0), 'kb2': (0.0, 0.6, 0.05), 'cbt': (0.0, 0.2, 0.01),
    # volume
    'v0': (0.5, 4.0, 1.8), 'kvt': (-0.5, 0.9, 0.1), 'kv': (0.0, 8.0, 2.0), 'av': (0.05, 0.95, 0.3),
}
DFL = 0.05   # depth floor as a fraction of dmax (not fitted)


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['pf']
    # price, momentum m, participation n, pipeline q1 q2, capacity K, dealer inventory I, depth, volume, burst B
    return [z + y0[0], z, z, z, z, z + 1.0, z, z + y0[2], z + y0[1], z + 1.0]


def step(x, u, P, xp):
    p, m, n, q1, q2, K, I, D, V, B = x
    rn, tn = u[0] / 0.1, u[1] / 0.05
    # desired customer net sell pressure: financing cost of the rate, damped by transaction-tax friction
    pf = P['pf'] - P['pr'] * rn
    s = P['ar'] * rn * (1.0 - P['at'] * tn)
    # preparation -> execution pipeline (commitments survive a policy change)
    q2 = q2 + P['rho'] * (q1 - q2)
    q1 = q1 + P['rho'] * (s - q1)
    # executed flow, limited by remaining capacity and by liquidity; b = two-sided opening burst
    liq = D / (D + P['dh'])
    f = q2 * K * liq
    b = P['kb'] * B * liq
    # price: impact of executed flow, trend following, reversion suppressed while trend followers are in
    gap = pf - p
    dp = -P['kp'] * f + P['gm'] * n * m + P['kr'] * (1.0 - n) * xp.maximum(gap, P['kru'] * gap)
    p = p + dp
    m = m + P['km'] * (dp - m)
    n = n + P['an'] * (xp.sigmoid(P['b0'] - P['bt'] * tn + P['bm'] * xp.abs(m)) - n)
    # working cash: consumed by executed trading (dearer under tax), the tax also leaks cash out of the burst
    K = xp.relu(K + P['kk'] * (1.0 - K) - P['kc'] * xp.abs(f) * (1.0 + P['ct'] * tn) - P['cbt'] * b * tn)
    # dealer inventory: absorbed flow and burst, cleared by capacity-limited hedging that the tax slows
    I = xp.relu(I + P['kf'] * xp.abs(f) + P['kb2'] * b - P['hc'] * (1.0 - P['gh'] * tn) * I / (I + P['ih']))
    dt = P['dmax'] / (1.0 + P['kt'] * tn) * xp.maximum(1.0 - P['ki'] * I, DFL)
    D = D + P['ad'] * (dt - D)
    V = V + P['av'] * (P['v0'] * (1.0 - P['kvt'] * tn) + P['kv'] * xp.abs(f) + b - V)
    B = B * (1.0 - P['eb'])
    return [p, m, n, q1, q2, K, I, D, V, B], [p, V, D]
