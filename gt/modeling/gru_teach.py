"""Production GRU seeds (batched trainer), optionally pretrained on grey-box rollouts of synthetic eval-like
schedules (the physics model as teacher), then fine-tuned on the real runs. Same file format as gru.build, so
build_mix.py loads <system>_<tag>.joblib as member 'gru_<tag>'.

  python modeling/gru_teach.py <system> --seed 0 [--params <gb params json>]          # tag 'teach'
  python modeling/gru_teach.py <system> --seed 0 --no-teacher --runs 1235 --tag r1235   # plain GRU on a run subset
  python modeling/gru_teach.py <system> --merge [--tag teach]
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
    def __init__(self, system, params, core=None):
        self.core = importlib.import_module(core or f'{system}_core')
        self.params = params


def train_seed(system, seed, params_path, n_eps=24, T=800, epochs=1500, runs_sel=None, tag='teach', use_teacher=True,
               core=None, norm=None):
    """params_path: one params json, or several comma-separated (teacher ensemble: episodes split between them)."""
    spec = load_specs()[system]; controls = list(spec['bounds'])
    runs = [r for r in load_runs(system) if runs_sel is None or r['file'][2] in runs_sel]
    center, scale = norm_stats(spec, runs)
    if norm:   # reuse a live bundle's normalization so the new seeds can replace members of that bundle
        _m = joblib.load(Path(norm) / 'model.joblib')
        center, scale = np.asarray(_m['center']), np.asarray(_m['scale'])
    teacher = None
    if use_teacher:
        files = str(params_path).split(',')
        teacher = []
        for k, f in enumerate(files):
            P = json.loads(Path(f).read_text())
            for j, q in enumerate(P if isinstance(P, list) else [P]):   # a list inside a file: use its first fit
                teacher += teacher_data(system, spec, Teacher(system, q, core), n_eps=max(1, n_eps // len(files)),
                                        T=T, seed=seed * 100 + k, offset=k * 7)
                break
    real = []
    for r in runs:
        y0, _, Y = arrays(spec, r)
        real.append((y0, fmcore.normalize_actions(r['actions'], controls, spec['bounds']), Y, np.ones(len(Y))))
    t0 = time.time()
    net = gru_train(spec, teacher, center, scale, seed=seed, epochs=epochs // 2) if teacher else None
    net = gru_train(spec, real, center, scale, seed=seed, net=net, epochs=epochs)
    joblib.dump({'sds': [export(net)], 'center': center, 'scale': scale,
                 'teacher': str(params_path) if use_teacher else None,
                 'trained_on': [r['file'] for r in runs]}, OUT / f'{system}_{tag}_s{seed}.joblib')
    print(f'{system} {tag} seed {seed} done ({time.time() - t0:.0f}s)', flush=True)


def merge(system, tag='teach'):
    parts = sorted(OUT.glob(f'{system}_{tag}_s*.joblib'))
    gs = [joblib.load(p) for p in parts]
    assert len({tuple(g['trained_on']) for g in gs}) == 1 and len({g['teacher'] for g in gs}) == 1
    out = {**gs[0], 'sds': [sd for g in gs for sd in g['sds']]}
    joblib.dump(out, OUT / f'{system}_{tag}.joblib')
    print(f'{system}_{tag}.joblib: {len(out["sds"])} seeds, teacher {out["teacher"]}, runs {out["trained_on"]}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('system')
    p.add_argument('--seed', type=int); p.add_argument('--merge', action='store_true')
    p.add_argument('--params', default=None); p.add_argument('--runs', default=None)
    p.add_argument('--tag', default='teach'); p.add_argument('--no-teacher', action='store_true')
    p.add_argument('--T', type=int, default=800); p.add_argument('--n-eps', type=int, default=24)
    p.add_argument('--core', default=None)
    p.add_argument('--norm', default=None, help='bundle folder whose center/scale to reuse (e.g. submission/epidemic)')
    a = p.parse_args()
    if a.merge:
        merge(a.system, a.tag)
    else:
        train_seed(a.system, a.seed, a.params or ROOT / 'modeling' / 'greybox' / f'{a.system}_params.json',
                   runs_sel=a.runs, tag=a.tag, use_teacher=not a.no_teacher, n_eps=a.n_eps, T=a.T, core=a.core,
                   norm=a.norm)
