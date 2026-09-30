"""Physics signatures of a social_contagion grey-box parameter set, next to the values the runs imply.

  python experiments/soc_sig.py --core social_contagion_core_v8 --params p1.json[,p2.json]

Signatures (all from reset at the mean reset observation, forecasts averaged over the given param sets):
  plateau   : level after 600 steps of the reference pulse (s 9, i 2, b 0.6) and of run 004's setting (9, 2, 0.3)
  zero      : level after 1500 steps of zero controls from the pulse plateau, and from a fresh reset
  seedonly  : level after 30 steps of seeding 7.65 alone (run 006's design) and 20 steps later
  spacing   : peak of a 35-step pulse (s 8.6, i 1.5, b 0.5) after gaps of 15 / 60 / 150 zero steps
Data anchors: 004 plateau 241/148 (s 9, i 2, b 0.3); zero-control level ~90-110 / 75-80; run 006 peak 179/79
at t~40 after 30 steps of seeding alone; run 002 pulse peaks 158.6 (fresh) / 138.3 (gap 15) / 150.4 (gap 60).
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from fitnp import simulate  # noqa

Y0 = np.array([50.0, 38.0])


def run(core, Ps, u):
    return np.mean([simulate(core, P, Y0, np.asarray(u, float)) for P in Ps], 0)


def seg(s, i, b, n):
    return [[s, i, b]] * n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--core', required=True); ap.add_argument('--params', required=True)
    a = ap.parse_args()
    core = importlib.import_module(a.core)
    Ps = [json.loads(Path(p).read_text()) for p in a.params.split(',')]
    f = lambda u: run(core, Ps, u)  # noqa: E731

    p_ref = f(seg(9, 2, 0.6, 600))
    p_004 = f(seg(9, 2, 0.3, 600))
    print(f'plateau  ref pulse (9,2,.6) {p_ref[-1, 0]:7.1f}/{p_ref[-1, 1]:6.1f}   run-004 (9,2,.3) '
          f'{p_004[-1, 0]:7.1f}/{p_004[-1, 1]:6.1f}   [data 004: 241.5/148.3]')
    z = f(seg(9, 2, 0.3, 200) + seg(0, 0, 0, 1500))
    zf = f(seg(0, 0, 0, 1500))
    print(f'zero     after pulse {z[-1, 0]:7.1f}/{z[-1, 1]:6.1f}   from reset {zf[-1, 0]:7.1f}/{zf[-1, 1]:6.1f}'
          f'   min after pulse {z[200:, 0].min():.1f}/{z[200:, 1].min():.1f}   [data ~90-110/75-80]')
    so = f(seg(7.65, 0, 0, 30) + seg(0, 0, 0, 120))
    print(f'seedonly peak {so[:, 0].max():7.1f}/{so[:, 1].max():6.1f} at t={so[:, 0].argmax()}'
          f'   t=150 {so[-1, 0]:.1f}/{so[-1, 1]:.1f}   [data 179.2/79.8 at t~40, t150 108/78]')
    pk = []
    for gap in (0, 15, 60, 150):
        u = seg(7.55, 1.6, 0.45, 35) + seg(0, 0, 0, gap) + seg(8.6, 1.5, 0.5, 35) + seg(0, 0, 0, 40)
        y = f(u)
        pk.append((gap, y[:35 + 10, 0].max(), y[35 + gap:, 0].max()))
    print('spacing  first-pulse peak %.1f | second peak after gap ' % pk[0][1]
          + '  '.join(f'{g}: {p:.1f}' for g, _, p in pk[1:]) + '   [data 158.6 | 15: 138.3, 60: 150.4]')


if __name__ == '__main__':
    main()
