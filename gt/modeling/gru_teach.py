"""Synthetic-data branch for production: a GRU pretrained on grey-box rollouts of synthetic eval-like schedules
(the physics model as teacher), then fine-tuned on every real run. Same file format as gru.build, so
build_mix.py can load it as member 'gru_teach'.

  python modeling/gru_teach.py <system> --seed 0 [--params modeling/greybox/<system>_params.json]
  python modeling/gru_teach.py <system> --merge      # seed files -> modeling/gru_models/<system>_teach.joblib
"""
import argparse, importlib, json, sys, time
from pathlib import Path
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
import fmcore  # noqa
from gru import norm_stats, export  # noqa
from branches import gru_train, teacher_data, arrays  # noqa

OUT = ROOT / 'modeling' / 'gru_models'


class Teacher:
    def __init__(self, system, params_path):
        self.core = importlib.import_module(f'{system}_core')
        self.params = json.loads(Path(params_path).read_text())


def train_seed(system, seed, params_path, n_eps=24, T=800, epochs=1500):
    spec = load_specs()[system]; runs = load_runs(system); controls = list(spec['bounds'])
    center, scale = norm_stats(spec, runs)
    teacher = teacher_data(system, spec, Teacher(system, params_path), n_eps=n_eps, T=T, seed=seed)
    real = []
    for r in runs:
        y0, _, Y = arrays(spec, r)
        real.append((y0, fmcore.normalize_actions(r['actions'], controls, spec['bounds']), Y, np.ones(len(Y))))
    t0 = time.time()
    net = gru_train(spec, teacher, center, scale, seed=seed, epochs=epochs // 2)
    net = gru_train(spec, real, center, scale, seed=seed, net=net, epochs=epochs)
    joblib.dump({'sds': [export(net)], 'center': center, 'scale': scale, 'teacher': str(params_path),
                 'trained_on': [r['file'] for r in runs]}, OUT / f'{system}_teach_s{seed}.joblib')
    print(f'{system} teach seed {seed} done ({time.time() - t0:.0f}s)', flush=True)


def merge(system):
    parts = sorted(OUT.glob(f'{system}_teach_s*.joblib'))
    gs = [joblib.load(p) for p in parts]
    assert len({tuple(g['trained_on']) for g in gs}) == 1 and len({g['teacher'] for g in gs}) == 1
    out = {**gs[0], 'sds': [sd for g in gs for sd in g['sds']]}
    joblib.dump(out, OUT / f'{system}_teach.joblib')
    print(f'{system}_teach.joblib: {len(out["sds"])} seeds, teacher {out["teacher"]}, runs {out["trained_on"]}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('system')
    p.add_argument('--seed', type=int); p.add_argument('--merge', action='store_true')
    p.add_argument('--params', default=None)
    a = p.parse_args()
    if a.merge:
        merge(a.system)
    else:
        train_seed(a.system, a.seed, a.params or ROOT / 'modeling' / 'greybox' / f'{a.system}_params.json')
