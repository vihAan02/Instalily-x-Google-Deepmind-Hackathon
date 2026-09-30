"""Build a hospital_queue candidate by editing the SCORED peak payload, so the tree/GRU members stay
byte-identical to the 0.7486 upload and the only changes are the grey-box core, its params and the weights.
(The peak's GRU member holds 2 seeds trained on runs 001-004; no saved gru_models joblib has that exact set,
so build_mix.py cannot reproduce it - it asserts on trained_on.)

  python experiments/hq_pack.py <out_dir> <core_module> <params.json> <w_gb>
  python experiments/hq_pack.py <out_dir> --splice <coreA> <paramsA> <obsA,..> <coreB> <paramsB> <w_gb>
"""
import json, shutil, sys
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
PEAK = ROOT / 'submission' / 'hospital_queue' / 'model.joblib'
OBS = ['wait_time', 'queue', 'discharges']


def one(out, core, params, w_gb):
    m = joblib.load(PEAK)
    assert [mem['type'] for mem in m['members']] == ['fm', 'gru', 'gb'], [x['type'] for x in m['members']]
    P = json.loads(Path(params).read_text())
    w_live = 1.0 - float(w_gb)
    m['members'][0]['weight'] = w_live * 0.25      # ExtraTrees, unchanged models
    m['members'][1]['weight'] = w_live * 0.75      # GRU, unchanged seeds
    m['members'][2] = {'type': 'gb', 'weight': float(w_gb), 'params': P}
    m['gb_core'] = core
    m['weights'] = {'gb': float(w_gb), 'fm_et': w_live * 0.25, 'gru': w_live * 0.75}
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*'):
        if f.is_file():
            f.unlink()
    joblib.dump(m, out / 'model.joblib', compress=3)
    for src, dst in [(ROOT / 'modeling' / 'fmcore.py', 'fmcore.py'),
                     (ROOT / 'modeling' / 'grucore.py', 'grucore.py'),
                     (ROOT / 'modeling' / 'greybox' / 'xp.py', 'xp.py'),
                     (ROOT / 'modeling' / 'greybox' / f'{core}.py', f'{core}.py'),
                     (ROOT / 'modeling' / 'templates' / 'predict_mix.py', 'predict.py')]:
        shutil.copy(src, out / dst)
    print(f'  built {out}: gb {w_gb} ({core}) + fm_et {w_live * 0.25:g} + gru {w_live * 0.75:g}')


def main():
    a = sys.argv[1:]
    out = Path(a[0]).resolve()
    if a[1] == '--splice':
        coreA, paramsA, obsA, coreB, paramsB, w_gb = a[2:8]
        obsA = obsA.split(',')
        one(out / 'p0', coreA, paramsA, float(w_gb))
        one(out / 'p1', coreB, paramsB, float(w_gb))
        cfg = {'parts': [{'dir': 'p0', 'w': {o: (1.0 if o in obsA else 0.0) for o in OBS}},
                         {'dir': 'p1', 'w': {o: (0.0 if o in obsA else 1.0) for o in OBS}}]}
        (out / 'blend.json').write_text(json.dumps(cfg, indent=1) + '\n')
        shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_blend.py', out / 'predict.py')
        print(f'  splice {out.name}: p0 ({coreA}) -> {obsA}, p1 ({coreB}) -> the rest')
    else:
        one(out, a[1], a[2], float(a[3]))


main()
