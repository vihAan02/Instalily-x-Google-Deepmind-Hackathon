"""Build a social_contagion candidate as a per-observable splice of two grey-box ensembles.

  python experiments/build_soc_splice.py --out candidates/v26_soc_x \
      --a core_name:p1.json,p2.json --b core_name:p3.json,p4.json --note "..."

Each side becomes its own complete forecaster folder (build_soc.py style, member-mix predict.py averaging the
grey-box fits); blend.json then takes adopters_a from the first and adopters_b from the second, exactly as the
live v19d package does. Pass the same core+params to --a and --b for a plain (non-spliced) candidate.
"""
import argparse, json, shutil
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'candidates' / 'v18_soc_v2rt150' / 'social_contagion'


def side(out, spec):
    core, params = spec.split(':')
    out.mkdir(parents=True, exist_ok=True)
    for f in ('predict.py', 'xp.py', 'fmcore.py', 'grucore.py'):
        shutil.copy(TEMPLATE / f, out / f)
    shutil.copy(ROOT / 'modeling' / 'greybox' / (core + '.py'), out / (core + '.py'))
    base = joblib.load(TEMPLATE / 'model.joblib')
    paths = sorted(sum([__import__('glob').glob(x) for x in params.split(',')], [])) or params.split(',')
    members = [{'type': 'gb', 'weight': 1.0,
                'params': {k: float(v) for k, v in json.loads(Path(p).read_text()).items()}} for p in paths]
    m = {k: v for k, v in base.items() if k != 'members'}
    m.update(members=members, gb_core=core, trained_on=['001', '002', '003', '004', '005', '006'],
             note=f'{core}, {len(paths)}-fit ensemble')
    joblib.dump(m, out / 'model.joblib')
    return core, len(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--a', default=None); ap.add_argument('--b', default=None)
    ap.add_argument('--part', action='append', default=[],
                    help='NAME:CORE:params:wa:wb - repeatable, for per-observable weights over >2 groups')
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    root = ROOT / a.out / 'social_contagion'
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    if a.part:
        parts = []
        for spec in a.part:
            name, core, params, wa, wb = spec.split(':')
            c, n = side(root / name, f'{core}:{params}')
            parts.append({'dir': name, 'w': {'adopters_a': float(wa), 'adopters_b': float(wb)}})
            print(f'  part {name}: {c} x{n}  weights a={wa} b={wb}')
        shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_blend.py', root / 'predict.py')
        (root / 'blend.json').write_text(json.dumps({'parts': parts, 'note': a.note}, indent=1))
        print('wrote', root)
        return
    if a.a == a.b:                       # one model for both observables
        ca, na = side(root / 'both', a.a)
        parts = [{'dir': 'both', 'w': {'adopters_a': 1.0, 'adopters_b': 1.0}}]
        print(f'single model: {ca} x{na}')
    else:
        ca, na = side(root / 'a_side', a.a)
        cb, nb = side(root / 'b_side', a.b)
        parts = [{'dir': 'a_side', 'w': {'adopters_a': 1.0, 'adopters_b': 0.0}},
                 {'dir': 'b_side', 'w': {'adopters_a': 0.0, 'adopters_b': 1.0}}]
        print(f'splice: a = {ca} x{na}, b = {cb} x{nb}')
    shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_blend.py', root / 'predict.py')
    (root / 'blend.json').write_text(json.dumps({'parts': parts, 'note': a.note}, indent=1))
    print('wrote', root)


if __name__ == '__main__':
    main()
