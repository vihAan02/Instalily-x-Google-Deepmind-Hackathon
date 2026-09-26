"""Predict public scores of candidate uploads from local judges, calibrated on every public result so far.

Calibration: for each judge (old LORO judge 'oof', 'horizon200'; all steps / eval-like steps) fit
    public_delta = beta * local_delta          (through the origin, over experiments/judge.py FACTS)
and report beta, correlation and sign agreement. A candidate's prediction is
    public(reference) + beta * (local(candidate) - local(reference)),
where the reference is the best publicly scored model of that system. Exact entries (restores, splices derived from
public scores) are passed through unchanged.

  python tools/predict_public.py
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from judge import FACTS, Judge  # noqa

JUDGES = [('oof', 'all'), ('oof', 'eval'), ('horizon200', 'all'), ('horizon200', 'eval')]


def calibrate():
    cal = {}
    for jn, sub in JUDGES:
        L, P = [], []
        for system, better, worse, delta, note in FACTS:
            if jn == 'oof' and any(('teach' in m or 'late' in m) for m in list(better) + list(worse)):
                continue
            J = Judge(system, jn)
            if not all(J.has(m) for m in list(better) + list(worse)):
                continue
            if jn == 'oof' and {m.split('__')[0]: w for m, w in better.items()} == \
                    {m.split('__')[0]: w for m, w in worse.items()}:
                continue
            L.append(J.score(better, sub) - J.score(worse, sub)); P.append(delta)
        L, P = np.array(L), np.array(P)
        beta = float(L @ P / (L @ L))
        cal[(jn, sub)] = {'beta': beta, 'n': len(L), 'corr': float(np.corrcoef(L, P)[0, 1]),
                          'sign': float(np.mean(np.sign(L) == np.sign(P))),
                          'resid': float(np.sqrt(np.mean((P - beta * L) ** 2)))}
    return cal


def score_fn(J, loader, sub):
    tot = n = 0
    for stem, Y in J.truth.items():
        v = (1 / (1 + np.abs(loader(stem) - Y) / J.sig)).mean(1)[J.start:]
        m = J.evalmask[stem][J.start:]
        v = v[m] if sub == 'eval' else v
        tot += v.sum(); n += len(v)
    return tot / n


def L(path_fmt):
    return lambda stem: np.load(ROOT / path_fmt.format(stem=stem))


def mix(*parts):
    return lambda stem: sum(w * f(stem) for w, f in parts)


H = 'experiments/preds/horizon200/{sys}/{m}__{stem}.npy'


def h(sys_, m):
    return L(H.replace('{sys}', sys_).replace('{m}', m))


def o(sys_, m):
    return L(f'data/{sys_}/oof/{m}_{{stem}}.npy')


# candidate -> (system, reference public score, {judge: (candidate loader, reference loader)})
CANDIDATES = {
    'social v2 core (3-fit ensemble)': ('social_contagion', 0.5541, {
        'oof': (L('experiments/preds/soc_gb/v2pri/loro__{stem}.npy'), mix((.75, o('social_contagion', 'gb')), (.25, o('social_contagion', 'gru')))),
        'horizon200': (L('experiments/preds/soc_gb/v2pri/h200__{stem}.npy'),
                       mix((.75, h('social_contagion', 'gb__1234-eq')), (.25, h('social_contagion', 'gru__1234-eq'))))}),
    'supply grey-box alone': ('supply_chain', 0.6972, {
        'oof': (o('supply_chain', 'gbsc'), o('supply_chain', 'fm_hgb')),
        'horizon200': (L('experiments/preds/sc_gb/supply_chain_core_v7/h200__{stem}.npy'), h('supply_chain', 'fm_hgb__123-eq'))}),
    'market 0.75 gb + 0.25 v4-GRU': ('market', 0.6457, {
        'oof': (mix((.75, o('market', 'gbmk')), (.25, o('market', 'gru'))), o('market', 'gru')),
        'horizon200': (mix((.75, h('market', 'gbmk_v12e4__1234-eq')), (.25, h('market', 'gru__1234-eq'))), h('market', 'gru__1234-eq'))}),
    'epidemic v6 with late gb': ('epidemic', 0.7438, {
        'oof': (mix((.25, L('experiments/preds/loro/epidemic/gb__1234-late__{stem}.npy')), (.25, o('epidemic', 'gru')),
                    (.5, L('experiments/preds/loro/epidemic/gru__1234-teach__{stem}.npy'))),
                mix((.25, o('epidemic', 'gb')), (.25, o('epidemic', 'gru')), (.5, L('experiments/preds/loro/epidemic/gru__1234-teach__{stem}.npy')))),
        'horizon200': (mix((.25, h('epidemic', 'gb__123-late')), (.25, h('epidemic', 'gru__1234-eq')), (.5, h('epidemic', 'gru__1234-teach'))),
                       mix((.25, h('epidemic', 'gb__123-eq')), (.25, h('epidemic', 'gru__1234-eq')), (.5, h('epidemic', 'gru__1234-teach'))))}),
    'ad grey-box late100': ('ad_auction', 0.8635, {
        'oof': (L('experiments/preds/loro/ad_auction/gb__1234-late100__{stem}.npy'), L('experiments/preds/loro/ad_auction/gb__1234-late__{stem}.npy')),
        'horizon200': (h('ad_auction', 'gb__1234-late100'), h('ad_auction', 'gb__1234-late'))}),
}
EXACT = {'power splice (mix load+freq, GRU renewable)': ('power_grid', 0.7647),
         'hospital restore v3': ('hospital_queue', 0.6879), 'traffic restore v7': ('traffic', 0.7915),
         'market restore v4': ('market', 0.6457), 'social restore v4': ('social_contagion', 0.5541),
         'supply restore v1': ('supply_chain', 0.6972)}


def predict(cal):
    rows = {}
    for name, (system, ref, loaders) in CANDIDATES.items():
        preds = {}
        for jn, sub in JUDGES:
            if jn not in loaders:
                continue
            J = Judge(system, jn)
            try:
                d = score_fn(J, loaders[jn][0], sub) - score_fn(J, loaders[jn][1], sub)
            except FileNotFoundError:
                continue
            preds[(jn, sub)] = (d, ref + cal[(jn, sub)]['beta'] * d)
        rows[name] = (system, ref, preds)
    return rows


if __name__ == '__main__':
    cal = calibrate()
    print('Calibration (public delta = beta x local delta):')
    for k, c in cal.items():
        print(f'  {k[0]:10s} {k[1]:4s} n={c["n"]:2d} beta={c["beta"]:.2f} corr={c["corr"]:+.2f} '
              f'sign-agree={c["sign"]:.0%} resid={c["resid"]:.3f}')
    print('\nPredicted public scores (reference = best public so far):')
    for name, (system, ref, preds) in predict(cal).items():
        txt = '  '.join(f'{j[0][:4]}/{j[1]}: {d:+.3f}->{p:.4f}' for j, (d, p) in preds.items())
        mean = np.mean([p for _, p in preds.values()]) if preds else float('nan')
        print(f'  {name:36s} ref {ref:.4f} | mean pred {mean:.4f} | {txt}')
    for name, (system, s) in EXACT.items():
        print(f'  {name:36s} exact {s:.4f}')
