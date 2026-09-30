"""Equilibrium + drift report for a social_contagion grey-box (the part of the behaviour the public score is
mostly made of: 51% of scored steps sit at the all-zero recovery action and 56% are >= 50 steps after the last
control change).

Known facts, read off the runs:
  (0, 0, 0)        adopters_b = 78.43 +- 0.40 (run 006, 90 flat steps); adopters_a -> 98.8 (run 006 tail, tau 49)
  (9, 2, 0.3)      241.4 / 147.1 (run 004, t 100-200 flat)
  seeding 7.65 alone for 30 steps then zero: peak 179.2 / 79.8 at t ~ 40, 108.4 / 78.2 at t = 150 (run 006)

  python experiments/soc_eqcheck.py --core social_contagion_core_v8 --params p1.json,p2.json [--label name]
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from fitnp import simulate  # noqa

TRUTH_ZERO = np.array([99.0, 78.4])
TRUTH_PULSE = np.array([241.4, 147.1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--core', required=True); ap.add_argument('--params', required=True)
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    core = importlib.import_module(a.core)
    Ps = [json.loads(Path(p).read_text()) for p in a.params.split(',')]
    f = lambda y0, u, T: np.mean([simulate(core, P, np.asarray(y0, float),
                                           np.tile(np.asarray(u, float), (T, 1))) for P in Ps], 0)  # noqa

    def hold(y0, u, T):
        return f(y0, u, T)

    print(f'{a.label or a.core}:')
    # zero-control fixed point from three starts (low reset, high reset, and after a full pulse)
    z1 = hold([50, 38], (0, 0, 0), 3000)
    z2 = hold([65, 52], (0, 0, 0), 3000)
    pre = hold([48.6, 50.9], (9, 2, 0.6), 300)
    u = np.vstack([np.tile([9., 2., 0.6], (300, 1)), np.tile([0., 0., 0.], (3000, 1))])
    z3 = np.mean([simulate(core, P, np.array([48.6, 50.9]), u) for P in Ps], 0)[300:]
    for nm, z in (('from low reset', z1), ('from high reset', z2), ('after a 300-step pulse', z3)):
        e = z[-1] - TRUTH_ZERO
        print(f'  zero-control {nm:23s} {z[-1, 0]:6.1f}/{z[-1, 1]:5.1f}  err {e[0]:+5.1f}/{e[1]:+5.1f}'
              f'   drift t1000->t3000 {z[-1, 0] - z[999, 0]:+5.1f}/{z[-1, 1] - z[999, 1]:+5.1f}')
    p4 = hold([48.57, 50.90], (9, 2, 0.3), 3000)
    e = p4[-1] - TRUTH_PULSE
    print(f'  pulse (9,2,.3) t200 {p4[199, 0]:6.1f}/{p4[199, 1]:5.1f}  t3000 {p4[-1, 0]:6.1f}/{p4[-1, 1]:5.1f}'
          f'  err {e[0]:+5.1f}/{e[1]:+5.1f}  drift {p4[-1, 0] - p4[999, 0]:+5.1f}/{p4[-1, 1] - p4[999, 1]:+5.1f}')
    pr = hold([50, 38], (9, 2, 0.6), 3000)
    print(f'  reference pulse (9,2,.6) t3000 {pr[-1, 0]:6.1f}/{pr[-1, 1]:5.1f}   (no measured truth)')
    u = np.vstack([np.tile([7.65, 0., 0.], (30, 1)), np.tile([0., 0., 0.], (120, 1))])
    so = np.mean([simulate(core, P, np.array([31.24, 30.03]), u) for P in Ps], 0)
    print(f'  run-006 replay: peak {so[:, 0].max():6.1f}/{so[:, 1].max():5.1f} at t={so[:, 0].argmax():3d}'
          f'  t150 {so[-1, 0]:6.1f}/{so[-1, 1]:5.1f}   [truth peak 179.2/79.8 at t~40, t150 108.4/78.2]')
    # one number: mean score of the two measured fixed points under the calibrated sigma
    from judge import calibrated_sigma
    SIG = calibrated_sigma('social_contagion', ['adopters_a', 'adopters_b'])
    s = np.mean([1 / (1 + np.abs(z3[-1] - TRUTH_ZERO) / SIG), 1 / (1 + np.abs(p4[-1] - TRUTH_PULSE) / SIG)])
    print(f'  EQ SCORE (both measured fixed points, calibrated sigma): {s:.4f}')


if __name__ == '__main__':
    main()
