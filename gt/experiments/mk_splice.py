"""market: does splicing or blending a grey-box core's price onto v4 beat v4 on the statistics that actually track
the public board? Core params come from the runs-001-004 fit, so 005/006 stay structural holdouts for both sides.

  python experiments/mk_splice.py <core> <tag> [--obs price] [--weights 0,0.25,0.5,0.75,1]
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from score import load_runs  # noqa
from mk_lab import arrays, simulate, OBS, SIG_CAL, evalmask, OUT  # noqa
from mk_anchor import build as anchor_build  # noqa
import importlib.util
from specs import load_specs, make_context  # noqa


def v4_on(runs):
    s = importlib.util.spec_from_file_location('mk_v4', ROOT / 'submission' / 'market' / 'predict.py')
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    ctx = make_context(load_specs()['market'])
    return {r['file'][:3]: np.array([[d[k] for k in OBS] for d in
                                     m.predict(dict(r['initial']), [dict(a) for a in r['actions']], ctx)])
            for r in runs}, m, ctx


def main(core_name, tag, obs_names, weights):
    runs = load_runs('market')
    core = importlib.import_module(core_name)
    P = json.loads((OUT / tag / 'params_s14.json').read_text())
    Pv = {k: np.array([v]) for k, v in P.items()}
    V4, mod, ctx = v4_on(runs)
    C = {r['file'][:3]: simulate(core, Pv, *arrays(r)[:2])[:, :, 0] for r in runs}
    Y = {r['file'][:3]: arrays(r)[2] for r in runs}
    EM = {r['file'][:3]: evalmask(r) for r in runs}
    jj = [OBS.index(o) for o in obs_names]
    print(f'blending {obs_names} of {core_name}/{tag} into v4 (w = weight on the core)')
    print(f'{"w":>5s} {"all6":>6s} {"eval":>6s} {"r56":>6s} {"r56_p":>6s} {"ins":>6s}   price obs')
    for w in weights:
        allsc, ev, r56, ins = [], [], [], []
        for k in Y:
            Pm = V4[k].copy()
            Pm[:, jj] = (1 - w) * V4[k][:, jj] + w * C[k][:, jj]
            s = 1 / (1 + np.abs(Pm - Y[k]) / SIG_CAL)
            allsc.append(s); ev.append(s[EM[k]])
            (r56 if k in ('005', '006') else ins).append(s)
        A = np.concatenate(allsc); E = np.concatenate(ev)
        R = np.concatenate(r56); I = np.concatenate(ins)
        print(f'{w:5.2f} {A.mean():6.3f} {E.mean():6.3f} {R.mean():6.3f} {R[:,0].mean():6.3f} {I.mean():6.3f}'
              f'   {np.round(A.mean(0),3)}')
    # long-run levels of each blend on the anchor schedules (v4 levels are the publicly validated reference)
    names, inits, scheds, YV = anchor_build()
    print('\nlong-run price (t=800) on the constant-control anchors: v4 vs blends')
    hdr = '  '.join(f'w={w:g}' for w in weights)
    print(f'{"sched":6s} {"v4":>7s}  {hdr}')
    for nm, init, acts, yv in zip(names[:4], inits[:4], scheds[:4], YV[:4]):
        y0 = np.array([float(init[k]) for k in OBS])
        u = np.array([[float(a[c]) for c in load_specs()['market']['bounds']] for a in acts])
        cc = simulate(core, Pv, y0, u)[:, :, 0]
        vals = [(1 - w) * yv[-1, 0] + w * cc[-1, 0] for w in weights]
        print(f'{nm:6s} {yv[-1,0]:7.2f}  ' + '  '.join(f'{v:6.2f}' for v in vals))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('core'); ap.add_argument('tag')
    ap.add_argument('--obs', default='price'); ap.add_argument('--weights', default='0,0.25,0.5,0.75,1')
    a = ap.parse_args()
    main(a.core, a.tag, a.obs.split(','), [float(x) for x in a.weights.split(',')])
