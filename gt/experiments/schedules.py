"""Synthetic eval-like schedules, following the four scored categories in PROMPT.md and the briefs' rule that
recovery scenarios use 70-100% of the distance from the recovery action to the reference pulse, per control.

  kind 0 sustained    : long holds of one pulse-like setting, then recovery
  kind 1 order        : single-control pulses A then B vs B then A, similar durations
  kind 2 recovery     : repeated full pulses separated by varied recovery intervals
  kind 3 composition  : controls pulsed separately or jointly in different sequences
"""
import numpy as np


def _pulse(spec, rng, controls=None):
    rec, pul, b = spec['recovery'], spec['pulse'], spec['bounds']
    act = dict(rec)
    for k in (controls if controls is not None else list(b)):
        f = rng.uniform(0.7, 1.0)
        act[k] = min(max(rec[k] + f * (pul[k] - rec[k]), b[k][0]), b[k][1])
    return act


def eval_like(spec, T, rng, kind=0):
    rec, ctrls = dict(spec['recovery']), list(spec['bounds'])
    moving = [c for c in ctrls if abs(spec['pulse'][c] - rec[c]) > 1e-12]
    segs = [(rec, int(rng.integers(10, 80)))]
    while sum(n for _, n in segs) < T:
        if kind == 0:
            segs += [(_pulse(spec, rng, list(rng.choice(moving, rng.integers(1, len(moving) + 1), replace=False))),
                      int(rng.integers(150, 800))), (rec, int(rng.integers(50, 400)))]
        elif kind == 1:
            a, b = rng.choice(moving, 2, replace=len(moving) < 2)
            d = int(rng.integers(20, 120))
            A, B = _pulse(spec, rng, [a]), _pulse(spec, rng, [b])
            first = [(A, d), (B, d)] if rng.random() < 0.5 else [(B, d), (A, d)]
            segs += first + [(rec, int(rng.integers(30, 200)))]
        elif kind == 2:
            segs += [(_pulse(spec, rng), int(rng.integers(20, 80))),
                     (rec, int(np.exp(rng.uniform(np.log(10), np.log(400)))))]
        else:
            k = rng.integers(1, len(moving) + 1)
            segs += [(_pulse(spec, rng, list(rng.choice(moving, k, replace=False))), int(rng.integers(20, 150))),
                     (rec, int(rng.integers(20, 200)))]
    acts = [a for a, n in segs for _ in range(n)]
    return acts[:T]
