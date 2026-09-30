"""hospital_queue residual diagnostics (no simulator calls).

  python experiments/hq_resid.py base            # held-out scores per run/segment for gb, gru, mixes
  python experiments/hq_resid.py drivers         # correlate held-out residuals with candidate mechanism drivers
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
from data_audit import step_class  # noqa

SYS = 'hospital_queue'
OBS = ['wait_time', 'queue', 'discharges']
SPEC = load_specs()[SYS]
CTRL = list(SPEC['bounds'])
SIG = calibrated_sigma(SYS, OBS)
GB = ROOT / 'experiments' / 'preds' / 'hq_gb' / 'hospital_queue_core_v2h_h'
OOF = ROOT / 'data' / SYS / 'oof'


def arrays(r):
    y0 = np.array([r['initial'][k] for k in OBS], float)
    u = np.array([[a[c] for c in CTRL] for a in r['actions']], float)
    Y = np.array([[o[k] for k in OBS] for o in r['observations']], float)
    return y0, u, Y


def sc(P, Y):
    return 1 / (1 + np.abs(P - Y) / SIG)


def held_out(r, which):
    stem = r['file'][:-5]
    if which == 'gb':
        return np.load(GB / f'loro__{stem}.npy')
    return np.load(OOF / f'{which}_{stem}.npy')


def segments(u):
    ch = [0] + [i for i in range(1, len(u)) if np.any(u[i] != u[i - 1])] + [len(u)]
    return list(zip(ch[:-1], ch[1:]))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'base'
    runs = [r for r in load_runs(SYS) if (GB / f'loro__{r["file"][:-5]}.npy').exists()]
    if mode == 'base':
        print(f'{"run":22s} {"gb":>18s} {"gru":>18s} {"et":>18s} {"live(.25et+.75gru)":>10s} {"mix .75gb+.25live":>10s}')
        for r in runs:
            _, u, Y = arrays(r)
            gb, gru, et = held_out(r, 'gb'), held_out(r, 'gru'), held_out(r, 'fm_et')
            live = .25 * et + .75 * gru
            mix = .75 * gb + .25 * live
            row = [f'{r["file"][:-5]:22s}']
            for F in (gb, gru, et):
                s = sc(F, Y); row.append(f'{s.mean():.3f} {np.round(s.mean(0), 2)}')
            row.append(f'{sc(live, Y).mean():10.3f}')
            row.append(f'{sc(mix, Y).mean():10.3f}')
            print(' '.join(row))
        print()
        print('per-segment (mix .75gb+.25live) — worst first, |resid|/sigma per observable')
        rows = []
        for r in runs:
            _, u, Y = arrays(r)
            mix = .75 * held_out(r, 'gb') + .25 * (.25 * held_out(r, 'fm_et') + .75 * held_out(r, 'gru'))
            for a, b in segments(u):
                s = sc(mix[a:b], Y[a:b])
                z = np.abs(mix[a:b] - Y[a:b]) / SIG
                rows.append((s.mean(), r['file'][:-5], a, b, np.round(s.mean(0), 2), np.round(z.mean(0), 1),
                             np.round(u[a], 2)))
        for t in sorted(rows)[:18]:
            print(f'  {t[0]:.3f} {t[1]:20s} t {t[2]:4d}-{t[3]:4d} obs {t[4]} z {t[5]} u {t[6]}')
    elif mode == 'drivers':
        # residual (signed, in sigma) vs candidate mechanism drivers
        feats = {}
        res = {k: [] for k in OBS}
        for r in runs:
            _, u, Y = arrays(r)
            gb = held_out(r, 'gb')
            T = len(u)
            st, el, dg, ug, ot, fu = [u[:, i] for i in range(6)]
            def ema(x, tau):
                out = np.zeros(T); v = 0.0
                for t in range(T):
                    v += (x[t] - v) / tau; out[t] = v
                return out
            D = Y[:, 2]
            def lag(x, k):
                return np.concatenate([np.zeros(k), x[:-k]])
            f = {
                'ot': ot, 'ot_ema30': ema(ot, 30), 'ot_ema100': ema(ot, 100), 'ot_ema300': ema(ot, 300),
                'cum_ot': np.cumsum(ot) / 100.0,
                'dst_up': ema(np.concatenate([[0], np.maximum(np.diff(st), 0)]), 10),
                'dst_abs': ema(np.concatenate([[0], np.abs(np.diff(st))]), 10),
                'fu': fu, 'ret20': lag(D, 20) * (1 - fu), 'ret40': lag(D, 40) * (1 - fu),
                'ret20_all': lag(D, 20), 'staff': st, 'el': el, 'dg': dg, 'ug': ug,
            }
            for k, v in f.items():
                feats.setdefault(k, []).append(v)
            for j, k in enumerate(OBS):
                res[k].append((gb[:, j] - Y[:, j]) / SIG[j])
        feats = {k: np.concatenate(v) for k, v in feats.items()}
        res = {k: np.concatenate(v) for k, v in res.items()}
        print('Pearson r of held-out gb residual (pred - truth, in sigma) with drivers, n=%d' % len(res['queue']))
        print(f'{"driver":12s} ' + ' '.join(f'{k:>12s}' for k in OBS))
        for k, v in feats.items():
            cs = [np.corrcoef(v, res[o])[0, 1] for o in OBS]
            print(f'{k:12s} ' + ' '.join(f'{c:12.3f}' for c in cs))
        print()
        print('mean signed residual (sigma):', {o: round(float(res[o].mean()), 2) for o in OBS})


main()
