"""Sun Sep 27 continuation plan (user-approved): extend existing runs past their recorded end.

  python research/sun_cont.py --probe     # 1 social step: checks that old run_ids can still be continued
  python research/sun_cont.py             # the rest: social 149, hospital 150, market 150

Continuations land in data/<system>/holdout/<base>_<name>.json (never in runs/), via research/extend.py.
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research')); sys.path.insert(0, str(ROOT / 'tools'))
from client import Client  # noqa
from specs import load_specs  # noqa
from designs import custom  # noqa
from extend import extend  # noqa

HQ_PULSE = {'staffing': 7.25, 'elective_scheduling': 17.0, 'diagnostic_allocation': 0.6975, 'urgent_priority': 0.94,
            'overtime': 0.85, 'followup_capacity': 0.15}
MK_PULSE = {'interest_rate': 0.085, 'transaction_tax': 0.0425}

PROBE = [('social_contagion', '004_sustain300.json', [['zero', {}, 1]], 'zero')]
PLAN = [
    ('social_contagion', '004_sustain300.json', [['zero', {}, 49]], 'zero'),
    ('social_contagion', '003_random800.json', [['zero', {}, 100]], 'zero'),
    ('hospital_queue', '003_random800.json', [['pulse85', HQ_PULSE, 50], ['recovery', {}, 100]], 'pr'),
    ('market', '003_random800.json', [['pulse85', MK_PULSE, 60], ['recovery', {}, 90]], 'pr'),
]

if __name__ == '__main__':
    for k in ('GROUNDTRUTH_GATEWAY_URL', 'GROUNDTRUTH_KEY'):
        if not os.environ.get(k):
            raise SystemExit(f'{k} is not set in this shell')
    specs = load_specs()
    todo = PROBE if '--probe' in sys.argv else PLAN
    with Client(os.environ['GROUNDTRUTH_GATEWAY_URL'], os.environ['GROUNDTRUTH_KEY']) as sim:
        for system, base, segs, name in todo:
            path, rec = extend(sim, system, base, custom(specs[system], segs), name)
            print(f'{system} {base} +{sum(n for _, _, n in segs)}: {len(rec["actions"])} continuation steps in '
                  f'{path.relative_to(ROOT)}; remaining {rec["budget_after"]}; last obs '
                  f'{ {k: round(v, 2) for k, v in rec["observations"][-1].items()} }', flush=True)
