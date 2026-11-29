"""Compute the banner's forecast traces: final forecasters run open-loop on recorded
800-step runs, next to the noisy readings. Local only, no simulator steps.

    gt/.venv/bin/python assets/hero_trace.py
    # writes assets/data/hero_trace.json (reservoir level) and hero_multi.json (3 systems)
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GT = REPO / 'gt'
sys.path.insert(0, str(GT / 'tools'))
from specs import load_specs, make_context  # noqa: E402
from score import proxy_sigma, score  # noqa: E402

RUN = '003_random800.json'
MULTI = [('epidemic', 'daily_cases', 'Epidemic · daily cases'),
         ('wildlife', 'prey_north', 'Wildlife · prey (north)'),
         ('power_grid', 'load', 'Power grid · load')]


def trace(system, obs):
    sub = GT / 'submission' / system
    sys.path.insert(0, str(sub))
    spec = importlib.util.spec_from_file_location(f'sub_{system}', sub / 'predict.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.remove(str(sub))
    ctx = make_context(load_specs()[system])
    run = json.loads((GT / 'data' / system / 'runs' / RUN).read_text())
    pred = mod.predict(dict(run['initial']), [dict(a) for a in run['actions']], ctx)
    _, per_obs = score(pred, run['observations'], proxy_sigma(system, ctx['observables']))
    acts = run['actions']
    return {
        'system': system, 'run': RUN, 'observable': obs,
        'readings': [round(o[obs], 3) for o in run['observations']],
        'forecast': [round(p[obs], 3) for p in pred],
        'initial': round(run['initial'][obs], 3),
        'control_changes': [i for i in range(1, len(acts)) if acts[i] != acts[i - 1]],
        'proxy_score': round(per_obs[obs], 3),
    }


(REPO / 'assets' / 'data').mkdir(exist_ok=True)
main = trace('reservoir', 'level')
(REPO / 'assets' / 'data' / 'hero_trace.json').write_text(json.dumps(main))
print(f"reservoir level: proxy score {main['proxy_score']}")
multi = []
for system, obs, label in MULTI:
    t = trace(system, obs)
    t['label'] = label
    multi.append(t)
    print(f"{system} {obs}: proxy score {t['proxy_score']}")
(REPO / 'assets' / 'data' / 'hero_multi.json').write_text(json.dumps(multi))
