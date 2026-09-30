"""Build a market candidate folder from the live v4 bundle with its GRU seeds replaced (same predict.py, grucore,
fmcore, center/scale, clip bounds). Seeds are 'v4:<i>' (live bundle seed i for i < 5, else extra/market_v4_s<i>),
or '<tag>:<i>' for modeling/gru_models/extra/market_<tag>_s<i>.joblib. build_gate() makes the gated variant.

  python experiments/mk_build.py v21_mk_ft56 ft56:0-4 [--label "..."]
"""
import argparse, shutil, sys
from pathlib import Path
import joblib
ROOT = Path(__file__).resolve().parents[1]
SYS = 'market'
EX = ROOT / 'modeling' / 'gru_models' / 'extra'


def parse(specs):
    out = []
    for sp in specs:
        tag, rng = sp.split(':')
        if '-' in rng:
            a, b = rng.split('-'); ids = range(int(a), int(b) + 1)
        else:
            ids = [int(x) for x in rng.split(',')]
        out += [(tag, i) for i in ids]
    return out


def load(tag, i, live):
    if tag == 'v4' and i < len(live['members'][0]['sds']):
        return live['members'][0]['sds'][i], live['trained_on']
    g = joblib.load(EX / f'{SYS}_{tag}_s{i}.joblib')
    return g['sd'], g.get('runs')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('name'); p.add_argument('seeds', nargs='+')
    p.add_argument('--label', default=None)
    a = p.parse_args()
    src = ROOT / 'submission' / SYS
    dst = ROOT / 'candidates' / a.name / SYS
    if dst.exists():
        sys.exit(f'{dst} exists; pick a new name')
    dst.mkdir(parents=True)
    for f in ('predict.py', 'grucore.py', 'fmcore.py'):
        shutil.copy2(src / f, dst / f)
    live = joblib.load(src / 'model.joblib')
    seeds = parse(a.seeds)
    sds, trained = [], set()
    for tag, i in seeds:
        sd, tr = load(tag, i, live)
        sds.append(sd); trained |= set(tr or [])
    m = dict(live)
    m['members'] = [dict(live['members'][0], sds=sds, weight=1.0)]
    m['weights'] = {a.label or f'gru({",".join(a.seeds)})': 1.0}
    m['trained_on'] = sorted(trained)
    joblib.dump(m, dst / 'model.joblib')
    print(f'built {dst}: {len(sds)} seeds {a.seeds}, trained_on {m["trained_on"]}')


def build_gate(name, after, label):
    """candidates/<name>/market: v4 seeds until the first rate-only step, then `after` seeds (see mk_gate_predict.py)."""
    src = ROOT / 'submission' / SYS
    dst = ROOT / 'candidates' / name / SYS
    if dst.exists():
        sys.exit(f'{dst} exists; pick a new name')
    dst.mkdir(parents=True)
    for f in ('grucore.py', 'fmcore.py'):
        shutil.copy2(src / f, dst / f)
    shutil.copy2(ROOT / 'experiments' / 'mk_gate_predict.py', dst / 'predict.py')
    live = joblib.load(src / 'model.joblib')
    sds_after, trained = [], set(live['trained_on'])
    for tag, i in parse(after):
        sd, tr = load(tag, i, live)
        sds_after.append(sd); trained |= set(tr or [])
    m = {k: live[k] for k in ('family', 'observables', 'controls', 'bounds', 'center', 'scale', 'lo', 'hi')}
    ctr = list(live['controls'])
    m.update(sds_base=list(live['members'][0]['sds']), sds_after=sds_after,
             gate={'on_idx': ctr.index('interest_rate'), 'off_idx': ctr.index('transaction_tax'), 'on': 0.2, 'off': 0.2},
             weights={label: 1.0}, trained_on=sorted(trained))
    joblib.dump(m, dst / 'model.joblib')
    print(f'built {dst}: v4 GRU5 until first rate-only step, then {len(sds_after)} seeds {after}')
