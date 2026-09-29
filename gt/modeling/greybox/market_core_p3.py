"""Market grey-box p3 (= p2 plus a bounded permanent rate shift in the fundamental). Observables: price, volume, depth. Controls: interest_rate, transaction_tax.

What the six runs show directly, and how each fact enters the model:

* **Lagged commitments.** Price keeps moving for ~10-20 steps after a policy changes (run 002: still falling into
  the recovery after t=115, still rising after the pulse starts at t=180). Desired flow therefore passes a
  two-stage preparation -> execution pipeline; a new policy does not cancel what is already committed.
* **Finite, replenishing trading capacity.** The first pulse after a reset moves price 24-27 units, later pulses in
  the same run only 4-6 (002/005/006). Executed trading consumes customers' working cash K, which replenishes
  slowly, so the cumulative price response to a pulse is bounded and path-dependent.
* **A taxed opening burst costs capacity.** Run 004 applies the pulse at t=0, so the reset volume burst is taxed:
  its 200-step pulse moves price only -14 (-0.07/step) and strands dealer inventory (depth -> 10), while 002's
  otherwise identical pulse 30 steps later moves price -12.6 in 35 steps (-0.36/step, depth 41).
* **An adaptive fundamental, anchored.** After a rate-only pulse price does not recover (006: flat 78-80, then
  falling again; 005: flat at 75); after a pulse that included tax it recovers at +0.08..+0.25/step (001/002/004).
  Trades at the new price move the customers' reservation values (pf) toward it, and the transaction tax blocks
  that repricing, which is what separates the two cases. pf is also pulled back to a global anchor p0, so a
  sustained pulse reaches a finite price level instead of the runaway that sent v12's long-run rate-only price to
  58 -- a level the public board rejects (v21, which moved price down after rate-only, lost 0.014).
* **Trend followers.** Participation n rises with |momentum| and is suppressed by the tax (recently successful
  strategies attract exposure; the tax makes them unattractive). It feeds the trend (gm < 1 keeps that loop
  stable) and damps reversion, but never fully (nz < 1), so price always has an attractor.
* **Depth is dealer capacity net of tied-up inventory.** Executed flow and the absorbed burst build dealer
  inventory; outside hedging clears it at a capacity-limited rate that the tax slows. Depth in turn limits
  execution, which is what freezes price in run 004.
"""

PARAMS = {
    # fundamental: adapts toward traded price unless the tax blocks repricing, pulled back to the anchor p0
    'p0': (80.0, 108.0, 95.0), 'aa': (0.0, 0.2, 0.02), 'asl': (0.0, 0.05, 0.004),
    'pr': (0.0, 40.0, 25.0),
    'kr': (0.0, 0.05, 0.01), 'nz': (0.0, 0.95, 0.8),
    # desired sell pressure: financing cost of the interest rate, damped by tax friction
    'ar': (0.0, 4.0, 1.0), 'at': (0.0, 1.0, 0.3), 'rho': (0.02, 0.8, 0.12),
    # execution and price impact
    'kp': (0.0, 4.0, 0.65), 'dh': (0.5, 60.0, 10.0),
    # trading capacity (working cash)
    'kc': (0.0, 0.4, 0.03), 'ct': (0.0, 5.0, 1.0), 'kk': (0.0, 0.05, 0.008),
    # momentum and trend-follower participation
    'km': (0.01, 0.6, 0.1), 'gm': (0.0, 0.9, 0.3),
    'b0': (-8.0, 4.0, -1.0), 'bt': (0.0, 16.0, 5.0), 'bm': (0.0, 60.0, 15.0), 'an': (0.005, 0.4, 0.05),
    # dealer inventory and depth
    'kf': (0.0, 1.0, 0.15), 'hc': (0.0, 0.5, 0.06), 'ih': (0.01, 3.0, 0.3), 'gh': (0.0, 1.0, 0.8),
    'dmax': (60.0, 130.0, 90.0), 'kt': (0.0, 4.0, 1.0), 'ki': (0.0, 4.0, 1.0), 'ad': (0.01, 0.8, 0.15),
    # opening burst: two-sided trading as the market initialises (volume and inventory, no net price impact)
    'eb': (0.02, 0.9, 0.25), 'kb': (0.0, 200.0, 70.0), 'kb2': (0.0, 0.6, 0.05), 'cbt': (0.0, 0.2, 0.01),
    # volume
    'v0': (0.5, 4.0, 1.8), 'kv': (0.0, 8.0, 2.0), 'av': (0.05, 0.95, 0.3),
}
DFL = 0.05   # depth floor as a fraction of dmax (not fitted)


def init_state(y0, P, xp):
    z = y0[0] * 0.0 + 0.0 * P['p0']
    # price, fundamental pf, momentum m, participation n, pipeline q1 q2, capacity K, inventory I, depth, volume, burst B
    return [z + y0[0], z + P['p0'], z, z, z, z, z + 1.0, z, z + y0[2], z + y0[1], z + 1.0]


def step(x, u, P, xp):
    p, pf, m, n, q1, q2, K, I, D, V, B = x
    rn, tn = u[0] / 0.1, u[1] / 0.05
    # desired customer net sell pressure: financing cost of the rate, damped by transaction-tax friction
    pft = pf - P['pr'] * rn          # the rate lowers the level customers will hold at, while it is on
    s = P['ar'] * rn * (1.0 - P['at'] * tn)
    # preparation -> execution pipeline (commitments survive a policy change)
    q2 = q2 + P['rho'] * (q1 - q2)
    q1 = q1 + P['rho'] * (s - q1)
    # executed flow, limited by remaining capacity and by liquidity; b = two-sided opening burst
    liq = D / (D + P['dh'])
    f = q2 * K * liq
    b = P['kb'] * B * liq
    # price: impact of executed flow, trend following, reversion damped while trend followers are in
    dp = -P['kp'] * f + P['gm'] * n * m + P['kr'] * (1.0 - P['nz'] * n) * (pft - p)
    p = p + dp
    m = m + P['km'] * (dp - m)
    n = n + P['an'] * (xp.sigmoid(P['b0'] - P['bt'] * tn + P['bm'] * xp.abs(m)) - n)
    # reservation values reprice toward the traded price unless the tax blocks it, pulled back to the anchor
    pf = pf + P['aa'] * (1.0 - tn) * (p - pf) + P['asl'] * (P['p0'] - pf)
    # working cash: consumed by executed trading (dearer under tax), the tax also leaks cash out of the burst
    K = xp.relu(K + P['kk'] * (1.0 - K) - P['kc'] * xp.abs(f) * (1.0 + P['ct'] * tn) - P['cbt'] * b * tn)
    # dealer inventory: absorbed flow and burst, cleared by capacity-limited hedging that the tax slows
    I = xp.relu(I + P['kf'] * xp.abs(f) + P['kb2'] * b - P['hc'] * (1.0 - P['gh'] * tn) * I / (I + P['ih']))
    dt = P['dmax'] / (1.0 + P['kt'] * tn) * xp.maximum(1.0 - P['ki'] * I, DFL)
    D = D + P['ad'] * (dt - D)
    V = V + P['av'] * (P['v0'] + P['kv'] * xp.abs(f) + b - V)
    B = B * (1.0 - P['eb'])
    return [p, pf, m, n, q1, q2, K, I, D, V, B], [p, V, D]
