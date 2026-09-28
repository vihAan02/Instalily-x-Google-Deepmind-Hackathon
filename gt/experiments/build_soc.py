"""Build a social_contagion candidate folder from a grey-box core + fitted params (optionally a weighted mix of
several param sets of the same core, averaged as forecasts by predict.py's member loop).

  python experiments/build_soc.py --core social_contagion_core_v7 --params p.json[,p2.json] [--weights 1,1] \
      --out candidates/v19_soc_x --note "..."

Copies predict.py / xp.py / fmcore.py / grucore.py from the v18 candidate (same member-mix predict.py as live) and
the core file from modeling/greybox/; writes model.joblib with gb members. Validate with
  python tools/validate.py social_contagion --root candidates/<ver>
"""
import argparse, json, shutil
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'candidates' / 'v18_soc_v2rt150' / 'social_contagion'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--core', required=True); ap.add_argument('--params', required=True)
    ap.add_argument('--weights', default=''); ap.add_argument('--out', required=True); ap.add_argument('--note', default='')
    a = ap.parse_args()
    out = ROOT / a.out / 'social_contagion'
    out.mkdir(parents=True, exist_ok=True)
    for f in ('predict.py', 'xp.py', 'fmcore.py', 'grucore.py'):
        shutil.copy(TEMPLATE / f, out / f)
    shutil.copy(ROOT / 'modeling' / 'greybox' / (a.core + '.py'), out / (a.core + '.py'))
    base = joblib.load(TEMPLATE / 'model.joblib')
    paths = a.params.split(',')
    ws = [float(x) for x in a.weights.split(',')] if a.weights else [1.0] * len(paths)
    members = [{'type': 'gb', 'weight': w, 'params': {k: float(v) for k, v in json.loads(Path(p).read_text()).items()}}
               for p, w in zip(paths, ws)]
    m = {k: v for k, v in base.items() if k != 'members'}
    m.update(members=members, gb_core=a.core, weights={Path(p).stem: w for p, w in zip(paths, ws)},
             trained_on=['001', '002', '003', '004', '005', '006'], note=a.note)
    joblib.dump(m, out / 'model.joblib')
    print('wrote', out, [(Path(p).name, w) for p, w in zip(paths, ws)])


if __name__ == '__main__':
    main()
