"""Score per-observable blends of ad_lab tags on LORO and horizon200 (calibrated sigma).
  python experiments/ad_blend.py base_late100 seg2_late100 [--grid]"""
import sys, itertools
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import ad_lab as L  # noqa


def score(tags, W, judge):
    """W: len(tags) x 3 per-observable weights (columns sum to 1)."""
    tot, n, folds = np.zeros(3), 0, []
    start = 200 if judge == 'h200' else 0
    for r in L.runs_all():
        stem = r['file'][:-5]; _, _, Y = L.arrays(r)
        F = sum(np.asarray(W[i]) * np.load(L.OUT / t / f'{judge}__{stem}.npy') for i, t in enumerate(tags))
        s = L.score_arr(F, Y)[start:]
        tot += s.sum(0); n += len(s); folds.append(s.mean())
    return (tot / n).mean(), tot / n, np.round(folds, 3)


if __name__ == '__main__':
    tags = [a for a in sys.argv[1:] if not a.startswith('--')]
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        W = [[1 - w] * 3, [w] * 3]
        lo, lper, lf = score(tags, W, 'loro'); ho, hper, hf = score(tags, W, 'h200')
        print(f'w({tags[1]})={w:.2f} loro {lo:.4f} {lper.round(3)} {lf}  h200 {ho:.4f} {hper.round(3)}')
    if '--grid' in sys.argv:
        best = []
        for combo in itertools.product((0, 1), repeat=3):
            W = [[1 - c for c in combo], list(combo)]
            best.append((score(tags, W, 'loro')[0], score(tags, W, 'h200')[0], combo))
        for b in sorted(best, reverse=True):
            print('splice (1=second tag) per obs', b[2], f'loro {b[0]:.4f} h200 {b[1]:.4f}')
