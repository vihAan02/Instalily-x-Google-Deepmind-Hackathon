"""Build ad_auction candidate folders (never touches submission/).

  python experiments/ad_build.py guard  candidates/v23a_ad_guard
      peak (v12 late100 params, files byte-identical to submission/ad_auction) + bid==0 NaN guard in the core
  python experiments/ad_build.py blend  candidates/v23a_ad_<tag> --parts peak@0.5 ad_core_seg2=experiments/preds/ad_lab/seg2_late100/params_full.json@0.5
      per-observable weights: peak@{"win_rate":1,"spend":1,"conversions":0.5}
  python experiments/ad_build.py gb candidates/v23a_ad_seg3 --parts ad_core_seg3=experiments/preds/ad_lab/seg3_late100/params_full.json
"""
import argparse, json, shutil, sys
from pathlib import Path
import joblib
ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / 'submission' / 'ad_auction'
GUARDED_CORE = ROOT / 'modeling' / 'greybox' / 'ad_auction_core.py'   # has spend = max(smin(..), 0)
OBS = ['win_rate', 'spend', 'conversions']


def guard_folder(dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in ('predict.py', 'xp.py', 'fmcore.py', 'model.joblib'):
        shutil.copyfile(SUB / f, dst / f)
    shutil.copyfile(GUARDED_CORE, dst / 'ad_auction_core.py')


def gb_folder(dst, core_name, params_path, note='', ens=None):
    """ens: optional list of (params_path, weight) -> several gb members of the same core (forecast average)."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in ('predict.py', 'xp.py', 'fmcore.py'):
        shutil.copyfile(SUB / f, dst / f)
    src = ROOT / 'experiments' / f'{core_name}.py'
    shutil.copyfile(src, dst / f'{core_name}.py')
    m = joblib.load(SUB / 'model.joblib')
    ens = ens or [(params_path, 1.0)]
    m['members'] = [{'type': 'gb', 'weight': float(w), 'params': json.loads(Path(pp).read_text())} for pp, w in ens]
    m['gb_core'] = core_name
    m['weights'] = {'gb': 1.0}
    m['note'] = note or f'{core_name} fitted params {[str(pp) for pp, _ in ens]}'
    joblib.dump(m, dst / 'model.joblib')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('out')
    p.add_argument('--parts', nargs='*', default=[]); p.add_argument('--note', default='')
    a = p.parse_args()
    out = ROOT / a.out / 'ad_auction'
    if out.exists():
        sys.exit(f'{out} exists; pick a new folder')
    if a.mode == 'guard':
        guard_folder(out)
    elif a.mode == 'gb':   # --parts core=params.json[+params2.json ...] (several = equal-weight fit ensemble)
        core_name, pps = a.parts[0].split('=', 1)
        pl = [ROOT / q for q in pps.split('+')]
        gb_folder(out, core_name, pl[0], a.note, ens=[(q, 1.0 / len(pl)) for q in pl])
    else:
        out.mkdir(parents=True)
        shutil.copyfile(ROOT / 'modeling' / 'templates' / 'predict_blend.py', out / 'predict.py')
        parts = []
        for i, spec in enumerate(a.parts):
            src, w = spec.split('@', 1)
            w = json.loads(w)
            if src == 'peak':
                d = f'p{i}_peak_guard'; guard_folder(out / d)
            elif '+' in src:   # core=params1+params2 -> equal-weight fit ensemble of one core
                core_name, pps = src.split('=', 1)
                d = f'p{i}_{core_name}_ens'
                pl = [ROOT / q for q in pps.split('+')]
                gb_folder(out / d, core_name, pl[0], ens=[(q, 1.0 / len(pl)) for q in pl])
            else:
                core_name, pp = src.split('=', 1)
                d = f'p{i}_{core_name}'; gb_folder(out / d, core_name, ROOT / pp)
            parts.append({'dir': d, 'w': w})
        (out / 'blend.json').write_text(json.dumps({'parts': parts, 'note': a.note}, indent=1) + '\n')
    print('built', out)
