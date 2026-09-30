"""Market episodes that match the disclosed evaluation design, for every local judge and for synthesised data.

docs/market/context.json says exactly what the scored set is:
  "Each phase contains 40 secret episodes of 4000 steps: ten sustained-operation, ten intervention-order, ten
   recovery-spacing and ten joint-intervention episodes."
  "A reset samples only the initial physical observable values from these ranges:
   depth [80,120], price [90,110], volume [80,120]" ... "Unobserved memory always starts from the same fixed
   reference rule ... including any deterministic dependence on the initial observable state. There is no random
   prehistory. Public and final hidden episodes use this same reset rule."
  "Initial reported measurements include the same observation-noise process used during research."

So: 40 x 4000 with exactly ten of each kind, initial observables uniform over the disclosed box (our 30 sampled
resets cover it only where they happened to land), and the initial handed to a forecaster carries measurement noise
even though the scored trajectory does not.

  python experiments/mk_episodes.py          # summary of the generated set
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from schedules import eval_like  # noqa

SYS = 'market'
BOX = {'price': (90.0, 110.0), 'volume': (80.0, 120.0), 'depth': (80.0, 120.0)}
NOISE = {'price': 0.323, 'volume': 0.014, 'depth': 0.214}   # measured in experiments/mk_clean.py
KINDS = 4
PER_KIND = 10
T = 4000


def episodes(n_per_kind=PER_KIND, T=T, seed=101, noisy_initial=True, box=True):
    """[(initial, actions)] with exactly n_per_kind episodes of each of the four scored categories."""
    spec = load_specs()[SYS]; obs = list(spec['observables'])
    rng = np.random.default_rng(seed)
    resets = json.loads((ROOT / 'data' / SYS / 'resets.json').read_text())
    out = []
    for kind in range(KINDS):
        for i in range(n_per_kind):
            if box:
                true0 = {k: float(rng.uniform(*BOX[k])) for k in obs}
            else:
                true0 = dict(resets[rng.integers(len(resets))]['observation'])
            init = {k: v + (rng.normal(0, NOISE[k]) if noisy_initial else 0.0) for k, v in true0.items()}
            out.append((init, eval_like(spec, T, rng, kind=kind)))
    return out


def summary():
    spec = load_specs()[SYS]; ctrl = list(spec['bounds'])
    eps = episodes()
    A = np.array([[[float(a[c]) for c in ctrl] for a in acts] for _, acts in eps])
    rn, tn = A[:, :, 0] / 0.1, A[:, :, 1] / 0.05
    reg = np.where((rn > .05) & (tn > .05), 'both', np.where(rn > .05, 'rate', np.where(tn > .05, 'tax', 'zero')))
    print(f'{len(eps)} episodes x {A.shape[1]} steps, {PER_KIND} per scored category')
    for r in ('zero', 'rate', 'tax', 'both'):
        print(f'  {r:5s} {(reg == r).mean() * 100:5.1f}% of steps')
    I = np.array([[v for v in init.values()] for init, _ in eps])
    print('initial observables: min', np.round(I.min(0), 1), 'max', np.round(I.max(0), 1),
          '(disclosed box', {k: v for k, v in BOX.items()}, ')')
    import itertools
    for lbl, idx in (('sustained', 0), ('order', PER_KIND), ('recovery', 2 * PER_KIND), ('joint', 3 * PER_KIND)):
        keys = [(round(a[ctrl[0]], 5), round(a[ctrl[1]], 5)) for a in eps[idx][1]]
        n = [len(list(g)) for _, g in itertools.groupby(keys)]
        print(f'  example {lbl:10s} {len(n):3d} segments, lengths {n[:8]}')


if __name__ == '__main__':
    summary()
