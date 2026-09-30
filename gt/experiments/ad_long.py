"""ad_auction long-horizon checks for grey-box parameter sets or candidate folders.

  python experiments/ad_long.py <spec> [<spec> ...] [--ref submission/ad_auction]
    spec = candidate folder with predict.py, or core:params.json (e.g. ad_core_seg:experiments/preds/ad_lab/x/params_full.json)

Per spec: finiteness + output range on 8 eval-like 4,000-step schedules (schedules.eval_like kinds 0-3), 8 validator-style
schedules (uniform random holds, 10% exact-bound actions) and edge schedules (all-min, all-max, bid 0 + budget < 10,
min<->max toggling every step); pure drift = the same 1,000-step eval-like block repeated 4x (mean |block4 - block1| /
sigma_cal); agreement with the reference (1/(1+|a-b|/sigma_cal)) on the eval-like set, t<800 and t>=800, per observable.
"""
import argparse, importlib, importlib.util, json, math, random, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from schedules import eval_like  # noqa
import ad_lab as L  # noqa

SPEC = load_specs()['ad_auction']
CTX = make_context(SPEC)
OBS = L.OBS
RESETS = json.loads((ROOT / 'data' / 'ad_auction' / 'resets.json').read_text())
M = __import__('joblib').load(ROOT / 'submission' / 'ad_auction' / 'model.joblib')
LO, HI, CENTER = np.asarray(M['lo']), np.asarray(M['hi']), np.asarray(M['center'])


def make_predictor(spec):
    if ':' in spec and not Path(spec).is_dir():
        core_name, ppath = spec.split(':', 1)
        core = L.load_core(core_name)
        P = json.loads(Path(ppath).read_text())

        def f(initial, acts):
            y0 = np.array([initial[k] for k in OBS], float)
            u = np.array([[a[c] for c in L.CTRL] for a in acts], float)
            Y = L.simulate(core, P, y0, u)
            Y = np.where(np.isfinite(Y), Y, CENTER)
            return np.clip(Y, LO, HI)
        return f
    s = importlib.util.spec_from_file_location(f'sub_{abs(hash(spec))}', Path(spec) / 'predict.py')
    mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod)
    return lambda initial, acts: np.array([[d[k] for k in OBS] for d in mod.predict(dict(initial), acts, CTX)])


def raw_finite(spec, initial, acts):
    """Finiteness of the RAW core output (before the predict-time NaN fallback)."""
    if ':' not in spec or Path(spec).is_dir():
        return True
    core_name, ppath = spec.split(':', 1)
    core = L.load_core(core_name); P = json.loads(Path(ppath).read_text())
    y0 = np.array([initial[k] for k in OBS], float)
    u = np.array([[a[c] for c in L.CTRL] for a in acts], float)
    with np.errstate(all='ignore'):
        return bool(np.all(np.isfinite(L.simulate(core, P, y0, u))))


def validator_schedule(rng, kind, t=4000):
    b = SPEC['bounds']; out, action = [], None
    while len(out) < t:
        hold = rng.randint(200, 1000) if kind == 0 else int(math.exp(rng.uniform(math.log(1), math.log(300))))
        if kind == 3 and action is not None and rng.random() < 0.5:
            name = rng.choice(list(b)); action = dict(action); action[name] = rng.uniform(*b[name])
        else:
            action = {k: rng.uniform(lo, hi) for k, (lo, hi) in b.items()}
        if rng.random() < 0.1:
            action = {k: (lo if rng.random() < 0.5 else hi) for k, (lo, hi) in b.items()}
        out.extend(dict(action) for _ in range(hold))
    return out[:t]


def schedules():
    rng = np.random.default_rng(1)
    ev = [eval_like(SPEC, 4000, rng, kind=e % 4) for e in range(8)]
    r2 = random.Random(7)
    va = [validator_schedule(r2, e % 4) for e in range(8)]
    b = SPEC['bounds']
    mn = {k: v[0] for k, v in b.items()}; mx = {k: v[1] for k, v in b.items()}
    edge = [[dict(mn)] * 4000, [dict(mx)] * 4000, [{'bid': 0.0, 'budget_cap': 5.0, 'targeting_breadth': 0.5}] * 4000,
            [dict(mn) if t % 2 else dict(mx) for t in range(4000)]]
    blk = eval_like(SPEC, 1000, np.random.default_rng(5), kind=2)
    drift = blk * 4
    return ev, va, edge, drift


def check(spec, ref=None):
    f = make_predictor(spec)
    ev, va, edge, drift = schedules()
    res = {'spec': spec}
    allY, fin = [], True
    evY = []
    for i, acts in enumerate(ev + va + edge):
        Y = f(RESETS[i % len(RESETS)]['observation'], acts)
        fin &= bool(np.all(np.isfinite(Y))) and raw_finite(spec, RESETS[i % len(RESETS)]['observation'], acts)
        allY.append(Y)
        if i < len(ev):
            evY.append(Y)
    Ycat = np.vstack(allY)
    res['finite'] = fin
    res['range_min'] = Ycat.min(0).round(3).tolist(); res['range_max'] = Ycat.max(0).round(3).tolist()
    D = f(RESETS[0]['observation'], drift)
    res['drift'] = (np.abs(D[3000:] - D[:1000]).mean(0) / L.SIG_CAL).round(4).tolist()
    res['drift_2v4'] = (np.abs(D[3000:] - D[1000:2000]).mean(0) / L.SIG_CAL).round(4).tolist()
    ev_levels = np.vstack([Y[800:] for Y in evY]).mean(0)
    res['eval_level_late'] = ev_levels.round(3).tolist()
    if ref is not None:
        g = make_predictor(ref)
        ae, al = [], []
        for i, acts in enumerate(ev):
            R = g(RESETS[i % len(RESETS)]['observation'], acts)
            s = 1 / (1 + np.abs(evY[i] - R) / L.SIG_CAL)
            ae.append(s[:800].mean(0)); al.append(s[800:].mean(0))
        res['agree_early'] = np.mean(ae, 0).round(3).tolist(); res['agree_late'] = np.mean(al, 0).round(3).tolist()
        res['agree'] = float(np.mean([np.mean(ae), np.mean(al)]))
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('specs', nargs='+')
    p.add_argument('--ref', default=str(ROOT / 'submission' / 'ad_auction'))
    a = p.parse_args()
    for s in a.specs:
        r = check(s, a.ref)
        print(json.dumps(r))
