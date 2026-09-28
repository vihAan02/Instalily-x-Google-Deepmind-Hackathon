"""Sun Sep 27 fresh social run (user-approved 150 social steps; old run_ids return 404, so no continuations).

Design G = the 150-step schedule where the live model and the v2 core disagree most (agreement 0.40):
seeding alone 30, zero 30, bridge outreach alone 30, zero 60. Pulse levels = 85% of the reference pulse.

  python research/sun_fresh.py --budget   # print remaining steps only (free)
  python research/sun_fresh.py            # run it -> data/social_contagion/runs/006_single150.json
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research')); sys.path.insert(0, str(ROOT / 'tools'))
from client import Client  # noqa
from specs import load_specs  # noqa
from designs import custom  # noqa
from runner import run  # noqa

SYSTEM = 'social_contagion'
SEGS = [['seed_only', {'seeding': 7.65}, 30], ['zero', {}, 30],
        ['bridge_only', {'bridge_outreach': 0.51}, 30], ['zero', {}, 60]]

if __name__ == '__main__':
    for k in ('GROUNDTRUTH_GATEWAY_URL', 'GROUNDTRUTH_KEY'):
        if not os.environ.get(k):
            raise SystemExit(f'{k} is not set in this shell')
    with Client(os.environ['GROUNDTRUTH_GATEWAY_URL'], os.environ['GROUNDTRUTH_KEY']) as sim:
        left = int(sim.budget(SYSTEM)['simulator_steps_remaining'])
        print(f'{SYSTEM}: {left} steps remaining', flush=True)
        if '--budget' in sys.argv:
            raise SystemExit(0)
        segs = custom(load_specs()[SYSTEM], SEGS)
        path, rec = run(sim, SYSTEM, segs, 'single150', params={'design': 'G', 'segments': SEGS},
                        notes='seeding alone / zero / bridge alone / zero (max live-vs-v2 disagreement)', reserve=0)
        print(f'saved {path.relative_to(ROOT)}; remaining {rec["budget_after"]}; last obs {rec["observations"][-1]}')
