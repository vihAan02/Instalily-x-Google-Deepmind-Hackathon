"""Reservoir physics (mass-balance) variants: fit, leave-one-run-out forecasts, per-observable scores.

Variants (all share: seasonal inflow sinusoid anchored at reset, losses l0 + l1*L, return g*irr, spill at cap):
  hyb      = live v1.1 hybrid recipe (HGB efficiency on control history, inflow = sinusoid)  [reference]
  capL     = outflow = min(request, c0 + c1*sqrt(L)) (level-dependent outlet capacity), no efficiency model
  capLi    = capL + inflow level feedback: inflow = sinusoid + kL*(L_prev - 600)/100
  capLif   = capLi + fouling factor: capacity x (1 - F), F relaxes towards fmax*(1 - aeration) while releasing
Saves experiments/preds/res/phys/<variant>__f<fold>.npz (preds per run) and prints per-observable LORO.

  python experiments/res_phys.py [variants...]
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs, proxy_sigma  # noqa

OBS = ['level', 'inflow', 'outflow', 'quality']
SPEC = load_specs()['reservoir']
RUNS = load_runs('reservoir', extend=False)
SIG = np.array(list(proxy_sigma('reservoir', OBS).values()))
OUT = ROOT / 'experiments' / 'preds' / 'res' / 'phys'


def arrays(r):
    A = np.array([[a[k] for k in ['release_rate', 'irrigation_allocation', 'withdrawal_depth', 'aeration']]
                  for a in r['actions']], float)
    Y = np.array([[o[k] for k in OBS] for o in r['observations']], float)
    return A, Y


# ---- simulator ------------------------------------------------------------------------------------------
NAMES = {'capL': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'cap', 'c0', 'c1'],
         'capLi': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'cap', 'c0', 'c1', 'kL'],
         'capLif': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'cap', 'c0', 'c1', 'kL', 'fmax', 'ftau', 'fa'],
         'capLi2': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'cap', 'c0', 'c1', 'kL', 'b2', 'ph2'],
         'capLiR': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'cap', 'c0', 'c1', 'kL', 'rtau'],
         'capLiC': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'c0', 'c1', 'kL'],
         'capLiRC': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'c0', 'c1', 'kL', 'rtau'],
         'capLiRf': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'cap', 'c0', 'c1', 'kL', 'rtau', 'fmax', 'ftau', 'fa']}
NAMES.update({
    'capLiCD': NAMES['capLiC'] + ['kd'], 'capLiCDI': NAMES['capLiC'] + ['kd', 'ki'], 'capLiCR': NAMES['capLiC'] + ['kr'],
    'capLiCI': NAMES['capLiC'] + ['ki'], 'capLiCDR': NAMES['capLiC'] + ['kd', 'kr'],
    'capLD': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'c0', 'c1', 'kd'],
    'capLiCO': NAMES['capLiC'] + ['ko'], 'capLCO': ['a', 'b', 'P', 'ph', 'l0', 'l1', 'g', 'c0', 'c1', 'ko'],
    'capLiCD30': NAMES['capLiC'] + ['kd'], 'capLiCD300': NAMES['capLiC'] + ['kd'],
    'capLiCR30': NAMES['capLiC'] + ['kr'], 'capLiCR300': NAMES['capLiC'] + ['kr']})
FIXED = {'capLiC': {'cap': 941.0}, 'capLiRC': {'cap': 941.0}}
for _v in ('capLiCD', 'capLiCDI', 'capLiCR', 'capLiCI', 'capLiCDR', 'capLD', 'capLiCO', 'capLCO'):
    FIXED[_v] = {'cap': 941.0}
for _v, _t in (('capLiCD30', 30.0), ('capLiCD300', 300.0), ('capLiCR30', 30.0), ('capLiCR300', 300.0)):
    FIXED[_v] = {'cap': 941.0, 'itau': _t}
ITAU = 100.0
X0 = {'a': 11.44, 'b': 2.19, 'P': 67.71, 'ph': 0.01, 'l0': 0.33, 'l1': 0.0015, 'g': 0.08, 'cap': 945.0,
      'c0': 4.6, 'c1': 0.39, 'kL': 0.0, 'fmax': 0.05, 'ftau': 50.0, 'fa': 1.0, 'b2': 0.0, 'ph2': 0.0, 'rtau': 30.0,
      'kd': 0.0, 'ki': 0.0, 'kr': 0.0, 'ko': 0.0}
LB = {'a': 9, 'b': 1, 'P': 60, 'ph': -3, 'l0': -2, 'l1': -0.01, 'g': -1, 'cap': 900, 'c0': -5, 'c1': 0.0,
      'kL': -1, 'fmax': 0.0, 'ftau': 2.0, 'fa': 0.0, 'b2': -1, 'ph2': -7, 'rtau': 1.0, 'kd': -2, 'ki': -1, 'kr': -3, 'ko': -3}
UB = {'a': 14, 'b': 3.5, 'P': 75, 'ph': 3, 'l0': 3, 'l1': 0.01, 'g': 1, 'cap': 1000, 'c0': 12, 'c1': 1.5,
      'kL': 1, 'fmax': 0.6, 'ftau': 500.0, 'fa': 1.0, 'b2': 1, 'ph2': 7, 'rtau': 400.0, 'kd': 2, 'ki': 1, 'kr': 3, 'ko': 3}


def simulate(p, level0, A):
    T = len(A)
    t = np.arange(1, T + 1, dtype=float)
    seas = p['a'] + p['b'] * np.sin(2 * np.pi * t / p['P'] + p['ph'])
    if 'b2' in p:
        seas = seas + p['b2'] * np.sin(4 * np.pi * t / p['P'] + p['ph2'])
    rel, irr, aer = A[:, 0], A[:, 1], A[:, 3]
    req = rel + irr
    ai = np.exp(-1.0 / p.get('itau', ITAU))
    for key, col, init, sc in (('kd', 2, 0.0, 1.0), ('ki', 1, 0.0, 1.0), ('kr', 0, 2.0, 0.1)):
        if p.get(key):
            e = lfilter([1 - ai], [1, -ai], A[:, col] * sc, zi=[ai * init * sc])[0]
            seas = seas + p[key] * e
    kL = p.get('kL', 0.0)
    fouling = 'fmax' in p
    F = 0.0
    af = np.exp(-1.0 / p['ftau']) if fouling else 0.0
    ar = np.exp(-1.0 / p['rtau']) if 'rtau' in p else 0.0
    R = 0.0
    ko = p.get('ko', 0.0); Eo = 0.2
    L = np.empty(T); I = np.empty(T); O = np.empty(T)
    lev = level0
    for k in range(T):
        inf = seas[k] + kL * (lev - 600.0) / 100.0 + ko * Eo
        capo = p['c0'] + p['c1'] * np.sqrt(max(lev, 0.0))
        if fouling:
            target = p['fmax'] * (1.0 - p['fa'] * aer[k])
            F = af * F + (1 - af) * target
            capo *= (1.0 - F)
        out = min(req[k], max(capo, 0.0))
        R = ar * R + (1 - ar) * irr[k]
        lev = lev + inf - out - (p['l0'] + p['l1'] * lev) + p['g'] * R
        if lev > p['cap']:
            out += lev - p['cap']; lev = p['cap']
        if lev < 0.0:
            out += lev; lev = 0.0
        L[k] = lev; I[k] = inf; O[k] = out
        Eo = ai * Eo + (1 - ai) * out / 10.0
    return np.column_stack([L, I, O])


def fit(variant, runs, x0=None, skip=3):
    """variant '<base>' = soft_l1 fit; '<base>_m' = then refine on the score itself (sum of 1 - 1/(1+|e|/sigma));
    '<base>_w' = soft_l1 fit with the first 50 steps after reset weighted 0.1 (startup down-weighting)."""
    suffix = variant.split('_')[1] if '_' in variant else ''
    variant = variant.split('_')[0]
    names = NAMES[variant]
    x0 = np.array([x0.get(n, X0[n]) if x0 else X0[n] for n in names])
    lb = np.array([LB[n] for n in names]); ub = np.array([UB[n] for n in names])
    data = [(arrays(r), r['initial']['level']) for r in runs]

    def resid(x):
        p = dict(zip(names, x)); p.update(FIXED.get(variant, {}))
        out = []
        for (A, Y), l0 in data:
            P = simulate(p, l0, A)
            E = ((P[:, :3] - Y[:, :3]) / SIG[:3])
            if suffix == 'w':
                E = E * np.where(np.arange(len(E)) < 50, 0.1, 1.0)[:, None]
            out.append(E[skip:].ravel())
        return np.concatenate(out)
    sol = least_squares(resid, np.clip(x0, lb + 1e-9, ub - 1e-9), bounds=(lb, ub), loss='soft_l1', f_scale=0.3,
                        x_scale='jac', max_nfev=400)
    if suffix == 'm':
        def mres(x):
            e = resid(x)
            u = np.sqrt(e * e + 1e-4) - 1e-2
            return np.sqrt(u / (1 + u))
        sol = least_squares(mres, sol.x, bounds=(lb, ub), x_scale='jac', max_nfev=300)
    return {**dict(zip(names, sol.x.tolist())), **FIXED.get(variant, {})}


def per_obs(P, Y):
    return (1 / (1 + np.abs(P - Y) / SIG[:P.shape[1]])).mean(0)


# ---- the live hybrid recipe (reference) ----------------------------------------------------------------
def hyb_forecasts(train_runs, test_runs):
    import reservoir as R
    m = R.train(SPEC, train_runs)
    return {r['file'][:-5]: R.forecast(SPEC, m, r) for r in test_runs}, m['p']


def loro(variant):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, test in enumerate(RUNS):
        tr = [r for j, r in enumerate(RUNS) if j != i]
        if variant == 'hyb':
            preds, p = hyb_forecasts(tr, RUNS)
        else:
            p = fit(variant, tr)
            preds = {r['file'][:-5]: simulate(p, r['initial']['level'], arrays(r)[0]) for r in RUNS}
        np.savez(OUT / f'{variant}__f{i + 1}.npz', **{k: v for k, v in preds.items()})
        (OUT / f'{variant}__f{i + 1}.json').write_text(json.dumps({k: float(v) for k, v in p.items()}))
        Y = arrays(test)[1]
        s = per_obs(preds[test['file'][:-5]][:, :3], Y[:, :3])
        rows.append(s)
        print(f'{variant:8s} fold {test["file"][:3]}: level {s[0]:.3f} inflow {s[1]:.3f} outflow {s[2]:.3f}  '
              + ' '.join(f'{k}={v:.4g}' for k, v in p.items()), flush=True)
    rows = np.array(rows)
    print(f'{variant:8s} LORO fold-mean: level {rows[:, 0].mean():.4f} inflow {rows[:, 1].mean():.4f} '
          f'outflow {rows[:, 2].mean():.4f}', flush=True)
    # full-data fit
    if variant != 'hyb':
        p = fit(variant, RUNS)
        (OUT / f'{variant}__all.json').write_text(json.dumps(p))
        preds = {r['file'][:-5]: simulate(p, r['initial']['level'], arrays(r)[0]) for r in RUNS}
        np.savez(OUT / f'{variant}__all.npz', **preds)
        ins = np.mean([per_obs(preds[r['file'][:-5]], arrays(r)[1][:, :3]) for r in RUNS], 0)
        print(f'{variant:8s} all-run fit in-sample {np.round(ins, 4)} ' + ' '.join(f'{k}={v:.4g}' for k, v in p.items()))
    return rows


if __name__ == '__main__':
    for v in sys.argv[1:] or ['hyb', 'capL', 'capLi']:
        loro(v)
