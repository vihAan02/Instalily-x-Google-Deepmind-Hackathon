"""Experiment schedules. A design is a list of segments (label, action, n_steps), run from a fresh reset."""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import load_specs  # noqa: E402


def clip(spec, action):
    return {k: min(max(float(action[k]), lo), hi) for k, (lo, hi) in spec['bounds'].items()}


def level(spec, frac, controls=None):
    """Recovery action moved `frac` of the way to the reference pulse (optionally only some controls)."""
    rec, pul = spec['recovery'], spec['pulse']
    out = {}
    for k in spec['bounds']:
        f = frac if (controls is None or k in controls) else 0.0
        out[k] = rec[k] + f * (pul[k] - rec[k])
    return clip(spec, out)


def total(segments):
    return sum(n for _, _, n in segments)


# ---- designs -------------------------------------------------------------

def probe(spec, rest0=60, pulse=80, rest1=100, frac=0.85):
    """Startup drift under recovery, a full pulse, then recovery (rebound / time constants)."""
    return [('recovery', level(spec, 0.0), rest0),
            (f'pulse{int(frac*100)}', level(spec, frac), pulse),
            ('recovery', level(spec, 0.0), rest1)]


def one_factor(spec, hold=40, rest=40, lead=30, frac=1.0, controls=None):
    """Each control alone: recovery -> that control at pulse level -> recovery."""
    segs = [('recovery', level(spec, 0.0), lead)]
    for c in controls or list(spec['bounds']):
        segs.append((f'{c}@{frac:g}', level(spec, frac, [c]), hold))
        segs.append(('recovery', level(spec, 0.0), rest))
    return segs


def pulse_action(spec, fracs):
    rec, pul = spec['recovery'], spec['pulse']
    return clip(spec, {k: rec[k] + fracs[k] * (pul[k] - rec[k]) for k in spec['bounds']})


def recovery_spacing(spec, pulse=35, rests=(15, 60, 150), lead=30, seed=0, frac_lo=0.7, frac_hi=1.0):
    """Repeated stress pulses (70-100% of recovery->pulse, independently per control) with varied rests."""
    rng = random.Random(seed)
    segs = [('recovery', level(spec, 0.0), lead)]
    for r in rests:
        fracs = {k: rng.uniform(frac_lo, frac_hi) for k in spec['bounds']}
        segs.append(('pulse', pulse_action(spec, fracs), pulse))
        segs.append(('recovery', level(spec, 0.0), r))
    return segs


def order_swap(spec, a, b, hold=40, rest=60, lead=20, frac=1.0):
    A, B, AB = level(spec, frac, [a]), level(spec, frac, [b]), level(spec, frac, [a, b])
    R = level(spec, 0.0)
    return [('recovery', R, lead), (f'{a}', A, hold), (f'{b}', B, hold), ('recovery', R, rest),
            (f'{b}', B, hold), (f'{a}', A, hold), ('recovery', R, rest),
            (f'{a}+{b}', AB, hold), ('recovery', R, rest)]


def random_holds(spec, n_steps, seed, min_hold=5, max_hold=200, p_single=0.5, p_extreme=0.15):
    rng = random.Random(seed)
    bounds = spec['bounds']
    action = level(spec, 0.0)
    segs, used = [], 0
    while used < n_steps:
        hold = int(round(math.exp(rng.uniform(math.log(min_hold), math.log(max_hold)))))
        hold = min(hold, n_steps - used)
        new = dict(action)
        targets = [rng.choice(list(bounds))] if rng.random() < p_single else list(bounds)
        for c in targets:
            lo, hi = bounds[c]
            r = rng.random()
            if r < p_extreme:
                new[c] = lo if rng.random() < 0.5 else hi
            elif r < p_extreme + 0.2:
                new[c] = level(spec, rng.uniform(0.7, 1.0))[c]
            else:
                new[c] = rng.uniform(lo, hi)
        action = clip(spec, new)
        segs.append(('random', action, hold))
        used += hold
    return segs


def custom(spec, segments):
    """segments: list of [label, {control: value (missing -> recovery)}, n]."""
    rec = level(spec, 0.0)
    return [(lab, clip(spec, {**rec, **act}), n) for lab, act, n in segments]


DESIGNS = {'custom': custom, 'probe': probe, 'one_factor': one_factor, 'recovery_spacing': recovery_spacing,
           'order_swap': order_swap, 'random_holds': random_holds}


def build(system, design, **params):
    spec = load_specs()[system]
    return DESIGNS[design](spec, **params)


if __name__ == '__main__':
    system, design = sys.argv[1], sys.argv[2]
    params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    segs = build(system, design, **params)
    for label, action, n in segs:
        print(f'{n:5d}  {label:24s} {action}')
    print('total steps:', total(segs))
