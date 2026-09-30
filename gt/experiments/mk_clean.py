"""Denoised market training targets.

docs/market/context.json: "Measurement noise is present in research observations; forecasts are scored against the
underlying noiseless physical observables." Our six runs therefore carry noise that the board does not charge us for,
and fitting to it (or scoring against it) adds an error term that is not in the objective.

The noise is white: lag-1 autocorrelation of first differences inside constant-control segments is -0.479 (price),
-0.355 (depth), +0.330 (volume), against -0.5 for pure measurement noise and 0 for a random walk. Implied std:
price 0.32, depth 0.24, volume 0.02.

Each constant-control segment is smoothed on its own (control changes make real kinks, and the brief says commitments
are not cancelled, so the kinks matter) with a Whittaker-Henderson second-difference smoother whose penalty is chosen
by the discrepancy principle: raise lambda until the residual RMS matches that observable's measured noise std. The
raw `initial` observation is left untouched, because at scoring time the model is handed a noisy initial too.

  python experiments/mk_clean.py            # write data/market/clean/*.json and print the validation table
Use with GT_MARKET_CLEAN=1, which makes mk_lab/mk_bank_runs load the cleaned observations.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa

SYS = 'market'
OUT = ROOT / 'data' / SYS / 'clean'


def noise_std(runs, obs):
    """White-noise std per observable from first differences inside long constant-control segments."""
    out = []
    for j in range(len(obs)):
        sds = []
        for r in runs:
            y = np.array([[o[k] for k in obs] for o in r['observations']])[:, j]
            a = np.array([[x[c] for c in load_specs()[SYS]['bounds']] for x in r['actions']])
            b = [0] + [t for t in range(1, len(a)) if not np.allclose(a[t], a[t - 1])] + [len(a)]
            for s, e in zip(b[:-1], b[1:]):
                seg = y[s + 10:e]
                if len(seg) < 40:
                    continue
                t = np.arange(len(seg))
                d = np.diff(seg - np.polyval(np.polyfit(t, seg, 3), t))
                sds.append(d.std() / np.sqrt(2))
        out.append(float(np.median(sds)) if sds else 0.0)
    return np.array(out)


def wh_smooth(y, lam):
    """Whittaker-Henderson smoother with a second-difference penalty."""
    n = len(y)
    if n < 5:
        return y.copy()
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    A = sparse.eye(n) + lam * (D.T @ D)
    return spsolve(A.tocsc(), y)


def smooth_to_noise(y, sigma, lam_hi=1e7):
    """Largest lambda whose residual RMS still does not exceed sigma (discrepancy principle)."""
    if sigma <= 0 or len(y) < 5:
        return y.copy()
    lo, hi = 1e-4, lam_hi
    if np.sqrt(((wh_smooth(y, lo) - y) ** 2).mean()) > sigma:
        return wh_smooth(y, lo)
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if np.sqrt(((wh_smooth(y, mid) - y) ** 2).mean()) > sigma:
            hi = mid
        else:
            lo = mid
    return wh_smooth(y, lo)


def clean_run(r, obs, ctrl, sig):
    Y = np.array([[o[k] for k in obs] for o in r['observations']], float)
    a = np.array([[x[c] for c in ctrl] for x in r['actions']], float)
    b = [0] + [t for t in range(1, len(a)) if not np.allclose(a[t], a[t - 1])] + [len(a)]
    Z = Y.copy()
    for s, e in zip(b[:-1], b[1:]):
        for j in range(len(obs)):
            Z[s:e, j] = smooth_to_noise(Y[s:e, j], sig[j])
    return Y, Z


def main():
    spec = load_specs()[SYS]; obs = list(spec['observables']); ctrl = list(spec['bounds'])
    runs = load_runs(SYS)
    sig = noise_std(runs, obs)
    print('measured white-noise std:', dict(zip(obs, np.round(sig, 3))))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'{"run":5s} {"obs":7s} {"resid RMS":>9s} {"target":>7s} {"ac1 raw":>8s} {"ac1 clean":>10s} {"max|d|":>7s}')
    for r in runs:
        Y, Z = clean_run(r, obs, ctrl, sig)
        rec = dict(r)
        rec['observations'] = [dict(zip(obs, row)) for row in Z.tolist()]
        rec['clean'] = {'method': 'whittaker-henderson per constant-control segment, discrepancy principle',
                        'noise_std': dict(zip(obs, sig.tolist()))}
        (OUT / r['file']).write_text(json.dumps(rec, indent=1))
        for j, o in enumerate(obs):
            res = Y[:, j] - Z[:, j]
            d_raw, d_cl = np.diff(Y[:, j]), np.diff(Z[:, j])
            ac = lambda d: float(np.corrcoef(d[:-1], d[1:])[0, 1])  # noqa: E731
            print(f'{r["file"][:3]:5s} {o:7s} {np.sqrt((res**2).mean()):9.3f} {sig[j]:7.3f} '
                  f'{ac(d_raw):8.3f} {ac(d_cl):10.3f} {np.abs(res).max():7.3f}')
    print(f'\nwrote {len(runs)} cleaned runs to {OUT}')


if __name__ == '__main__':
    main()
