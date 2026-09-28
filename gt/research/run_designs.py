"""Run saved max-disagreement designs (experiments/designs/<system>.json, from tools/design_search.py) as fresh runs
from reset. Prints each system's remaining budget first; the runner refuses any design larger than what remains.

  python research/run_designs.py --budget                       # remaining steps per system (free)
  python research/run_designs.py market hospital_queue ...      # run those systems' designs
Output: data/<system>/runs/<next>_maxdis<N>.json
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research')); sys.path.insert(0, str(ROOT / 'tools'))
from client import Client  # noqa
from specs import load_specs, SYSTEMS  # noqa
from designs import custom  # noqa
from runner import run  # noqa

if __name__ == '__main__':
    for k in ('GROUNDTRUTH_GATEWAY_URL', 'GROUNDTRUTH_KEY'):
        if not os.environ.get(k):
            raise SystemExit(f'{k} is not set in this shell')
    todo = [a for a in sys.argv[1:] if not a.startswith('--')]
    specs = load_specs()
    with Client(os.environ['GROUNDTRUTH_GATEWAY_URL'], os.environ['GROUNDTRUTH_KEY']) as sim:
        if '--budget' in sys.argv:
            for s in SYSTEMS:
                print(f'{s:17s} {int(sim.budget(s)["simulator_steps_remaining"])} steps remaining', flush=True)
            raise SystemExit(0)
        for system in todo:
            d = json.loads((ROOT / 'experiments' / 'designs' / f'{system}.json').read_text())
            segs = custom(specs[system], d['segments'])
            n = sum(x[2] for x in segs)
            left = int(sim.budget(system)['simulator_steps_remaining'])
            print(f'{system}: {left} remaining, running {n}-step design (model agreement {d["agreement"]:.3f})', flush=True)
            path, rec = run(sim, system, segs, f'maxdis{n}', params={'design': d}, reserve=0,
                            notes=f'max-disagreement design {d["a"]} vs {d["b"]}')
            print(f'  saved {path.relative_to(ROOT)}; remaining {rec["budget_after"]}', flush=True)
