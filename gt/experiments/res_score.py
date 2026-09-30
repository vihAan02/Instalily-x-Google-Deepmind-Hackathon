"""Reservoir per-observable LORO table: physics variants (experiments/preds/res/phys), hybrid, GRU k-seed means
(experiments/preds/res/<tag>/f<fold>_s<seed>.joblib) and per-observable splices/blends.

  python experiments/res_score.py [--gru loro] [--seeds 0,1,2,3,4]
"""
import argparse, sys
from pathlib import Path
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
from res_phys import RUNS, arrays, SIG, OUT  # noqa

STEMS = [r['file'][:-5] for r in RUNS]
TRUTH = {r['file'][:-5]: arrays(r)[1] for r in RUNS}


def gru_loro(tag='loro', seeds=(0, 1, 2, 3, 4)):
    """{stem: T x 4} held-out forecasts, mean over seeds."""
    out = {}
    for i, stem in enumerate(STEMS):
        P = [joblib.load(ROOT / 'experiments' / 'preds' / 'res' / tag / f'f{i + 1}_s{s}.joblib')['preds'][stem]
             for s in seeds]
        out[stem] = np.mean(P, 0)
    return out


def gru_seed(tag, seed):
    return {stem: joblib.load(ROOT / 'experiments' / 'preds' / 'res' / tag / f'f{i + 1}_s{seed}.joblib')['preds'][stem]
            for i, stem in enumerate(STEMS)}


def phys_loro(variant):
    return {stem: np.load(OUT / f'{variant}__f{i + 1}.npz')[stem] for i, stem in enumerate(STEMS)}


def table(preds, skip=0):
    """per-fold per-observable scores (4 x n_obs)"""
    rows = []
    for stem in STEMS:
        P, Y = preds[stem], TRUTH[stem]
        n = P.shape[1]
        rows.append((1 / (1 + np.abs(P[skip:] - Y[skip:, :n]) / SIG[:n])).mean(0))
    return np.array(rows)


def combine(parts):
    """parts: list of (preds, weights per observable (len 4)) -> blended preds (T x 4)."""
    out = {}
    for stem in STEMS:
        T = len(TRUTH[stem])
        acc = np.zeros((T, 4)); ws = np.zeros(4)
        for P, w in parts:
            w = np.asarray(w, float)
            X = np.zeros((T, 4)); X[:, :P[stem].shape[1]] = P[stem]
            acc += w * X; ws += w
        out[stem] = acc / np.where(ws > 0, ws, 1)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--gru', default='loro'); p.add_argument('--seeds', default='0,1,2,3,4')
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    G = gru_loro(a.gru, seeds)
    S = table(G)
    print(f'GRU{len(seeds)} ({a.gru}) LORO per-obs (L I O Q): {np.round(S.mean(0), 4)}  mean4 {S.mean():.4f}')
    for i, stem in enumerate(STEMS):
        print(f'   {stem}: {np.round(S[i], 3)}')
    # single seeds
    for s in seeds:
        Ss = table(gru_seed(a.gru, s))
        print(f'   seed {s}: {np.round(Ss.mean(0), 4)}')
    H = phys_loro('hyb')
    for v in ['hyb', 'capLiC', 'capLiCR300', 'capLiCD']:
        Pv = phys_loro(v)
        peak_like = combine([(Pv, [1, 1, 1, 0]), (G, [0, 0, 0, 1])])
        St = table(peak_like)
        print(f'{v:10s} + GRU quality: per-obs {np.round(St.mean(0), 4)} mean4 {St.mean():.4f}  folds {np.round(St.mean(1), 3)}')
    Sh = table(H)
    print(f'hyb (tree quality) alone: per-obs {np.round(Sh.mean(0), 4)} mean4 {Sh.mean():.4f}')
    for w in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        Q = combine([(H, [0, 0, 0, 1 - w]), (G, [0, 0, 0, w])]) if w <= 1 else \
            {k: np.column_stack([np.zeros((len(v), 3)), (1 - w) * H[k][:, 3] + w * G[k][:, 3]]) for k, v in G.items()}
        print(f'   quality GRU weight {w}: {table(Q)[:, 3].mean():.4f}  folds {np.round(table(Q)[:, 3], 3)}')
