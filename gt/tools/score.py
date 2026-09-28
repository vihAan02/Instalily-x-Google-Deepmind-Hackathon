"""Local version of the official metric: mean over observables/ticks of 1/(1+|err|/sigma).

sigma is unknown (organizer-fixed from reference trajectories); we use a proxy per observable:
the std of that observable over all our research observations for the system.
"""
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_runs(system, complete_only=True, extend=None):
    """extend (default: env GT_EXTEND=1): append data/<system>/holdout/<run>_*.json continuations (same run_id,
    recorded after the run's end) to their base runs, so fitters can train on them."""
    if extend is None:
        extend = os.environ.get('GT_EXTEND') == '1'
    runs = []
    for p in sorted((ROOT / 'data' / system / 'runs').glob('*.json')):
        r = json.loads(p.read_text())
        if complete_only and not r.get('complete'):
            continue
        r['file'] = p.name
        if extend:
            for h in sorted((ROOT / 'data' / system / 'holdout').glob(p.stem + '_*.json')):
                c = json.loads(h.read_text())
                if c.get('run_id') == r['run_id'] and c.get('start_t') == len(r['actions']):
                    for k in ('labels', 'actions', 'observations', 'extras'):
                        r[k] = r[k] + c[k]
        runs.append(r)
    return runs


def proxy_sigma(system, observables=None):
    runs = load_runs(system, extend=False)
    observables = observables or list(runs[0]['initial'])
    vals = np.array([[o[k] for k in observables] for r in runs for o in r['observations']])
    return dict(zip(observables, np.maximum(vals.std(axis=0), 1e-9).tolist()))


def score(pred, truth, sigma):
    """pred/truth: list of dicts (or arrays T x O with sigma as array). Returns (mean, per-observable)."""
    keys = list(sigma)
    if isinstance(pred, list):
        pred = np.array([[p[k] for k in keys] for p in pred], dtype=float)
        truth = np.array([[t[k] for k in keys] for t in truth], dtype=float)
    s = np.array([sigma[k] for k in keys])
    per = (1.0 / (1.0 + np.abs(pred - truth) / s)).mean(axis=0)
    return float(per.mean()), dict(zip(keys, per.tolist()))
