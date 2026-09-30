"""Build a reservoir candidate folder: physics mass balance (params json) for level/inflow/outflow + a GRU bundle for
quality (default: the live peak's gru.joblib, i.e. quality byte-for-byte the v13b peak's).

  python experiments/res_build.py <tag> <params.json>[,<params2.json>...] [--gru submission/reservoir/gru.joblib]
  (several params files -> level/inflow/outflow = mean of their simulations)
  -> candidates/v23r_res_<tag>/reservoir/
"""
import argparse, json, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('tag'); p.add_argument('params')
    p.add_argument('--gru', default=str(ROOT / 'submission' / 'reservoir' / 'gru.joblib'))
    p.add_argument('--template', default=str(ROOT / 'experiments' / 'res_templates' / 'predict_phys.py'))
    a = p.parse_args()
    out = ROOT / 'candidates' / f'v23r_res_{a.tag}' / 'reservoir'
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*'):
        if f.is_file():
            f.unlink()
    shutil.copy(a.template, out / 'predict.py')
    shutil.copy(ROOT / 'submission' / 'reservoir' / 'grucore.py', out / 'grucore.py')
    shutil.copy(a.gru, out / 'gru.joblib')
    params = [json.loads(Path(f).read_text()) for f in a.params.split(',')]
    params = params[0] if len(params) == 1 else params
    (out / 'phys.json').write_text(json.dumps(params, indent=1) + '\n')
    print('built', out, params)
