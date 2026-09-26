"""Build <root>/<system>/ as a weighted mixture.

Weights JSON: member -> weight, where a weight is a number or a per-observable dict (splicing), e.g.
  '{"gru": 0.625, "fm_et": 0.375}'
  '{"gru": {"flow_a": 1, "flow_b": 1, "speed_a": 0.625, "speed_b": 0.625},
    "fm_et": {"flow_a": 0, "flow_b": 0, "speed_a": 0.375, "speed_b": 0.375}}'
Members: fm_<kind>[@runs] (M1 trees, fitted here, optionally on a run subset, e.g. fm_hgb@123), gb (grey-box params json), gru (modeling/gru_models/<system>.joblib),
gru_<tag> (modeling/gru_models/<system>_<tag>.joblib, e.g. gru_teach, gru_r1235).

  python modeling/build_mix.py <system> '<weights json>' [gb params json[,json2,...]] [--runs 1235] [--root candidates/x]
                               [--gb-core social_contagion_core_v2]
"""
import argparse, json, shutil, sys, warnings
from pathlib import Path
import joblib
import numpy as np
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs  # noqa
from score import load_runs  # noqa
import fmcore  # noqa
from fm import fit  # noqa


def _w(w, obs):
    """Scalar weight, or a per-observable list for splices."""
    if isinstance(w, dict):
        return [float(w.get(o, 0.0)) for o in obs]
    return float(w)


def _pos(w):
    return max(w) > 0 if isinstance(w, list) else w > 0


def build(system, weights, gb_params=None, runs_sel=None, root=None, gb_core=None):
    gb_core = gb_core or f'{system}_core'
    spec = load_specs()[system]; obs, controls = list(spec['observables']), list(spec['bounds'])
    runs = [r for r in load_runs(system) if runs_sel is None or r['file'][2] in runs_sel]
    allv = np.array([[o[k] for k in obs] for r in runs for o in r['observations']])
    center, scale = allv.mean(0), np.maximum(allv.std(0), 1e-9)
    W = {name: _w(w, obs) for name, w in weights.items()}
    grus = {}
    for name, w in W.items():
        if name.startswith('gru') and _pos(w):
            fname = system if name == 'gru' else f'{system}_{name[4:]}'
            g = joblib.load(ROOT / 'modeling' / 'gru_models' / f'{fname}.joblib')
            assert g['trained_on'] == [r['file'] for r in runs], (name, 'GRU runs differ', g['trained_on'])
            if grus:   # every GRU member must share the payload normalization
                assert np.allclose(g['center'], center) and np.allclose(g['scale'], scale), name
            center, scale = np.asarray(g['center']), np.asarray(g['scale'])   # GRU trained in this normalization
            grus[name] = g
    lo, hi = allv.min(0), allv.max(0); pad = 0.1 * (hi - lo)
    lo = np.where(lo >= 0, np.maximum(lo - pad, 0.0), lo - pad); hi = hi + pad
    members = []
    for name, w in W.items():
        if not _pos(w):
            continue
        if name.startswith('fm_'):
            kind, _, sel = name[3:].partition('@')      # fm_hgb@123 = trees fitted on runs 001-003 only
            ms = fit(spec, [r for r in runs if not sel or r['file'][2] in sel], kind, center, scale)
            for mm in ms:
                if hasattr(mm, 'n_jobs'):
                    mm.set_params(n_jobs=1)
            members.append({'type': 'fm', 'kind': kind, 'weight': w, 'models': ms})
        elif name.startswith('gru'):
            members.append({'type': 'gru', 'weight': w, 'sds': grus[name]['sds']})
        elif name == 'gb':
            files = gb_params.split(',') if gb_params else [ROOT / 'modeling' / 'greybox' / f'{system}_params.json']
            Ps = [json.loads(Path(f).read_text()) for f in files]   # several files = seed ensemble of fits
            members.append({'type': 'gb', 'weight': w, 'params': Ps if len(Ps) > 1 else Ps[0]})
        else:
            raise ValueError(name)
    payload = {'family': system, 'observables': obs, 'controls': controls, 'bounds': spec['bounds'],
               'u_ref': fmcore.normalize_actions([spec['recovery']], controls, spec['bounds'])[0].tolist(),
               'center': center.tolist(), 'scale': scale.tolist(), 'lo': lo.tolist(), 'hi': hi.tolist(),
               'members': members, 'gb_core': gb_core, 'weights': weights,
               'trained_on': [r['file'] for r in runs]}
    out = Path(root or ROOT / 'submission').resolve() / system
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*'):
        if f.is_file():
            f.unlink()
    joblib.dump(payload, out / 'model.joblib', compress=3)
    shutil.copy(ROOT / 'modeling' / 'fmcore.py', out / 'fmcore.py')
    if grus:
        shutil.copy(ROOT / 'modeling' / 'grucore.py', out / 'grucore.py')
    if 'gb' in W and _pos(W['gb']):
        shutil.copy(ROOT / 'modeling' / 'greybox' / 'xp.py', out / 'xp.py')
        shutil.copy(ROOT / 'modeling' / 'greybox' / f'{gb_core}.py', out / f'{gb_core}.py')
    shutil.copy(ROOT / 'modeling' / 'templates' / 'predict_mix.py', out / 'predict.py')
    print(f'built {out.relative_to(ROOT)}: {weights} runs={[r["file"][:3] for r in runs]} '
          f'{(out / "model.joblib").stat().st_size / 1024:.0f} KiB')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('system'); p.add_argument('weights'); p.add_argument('gb_params', nargs='?', default=None)
    p.add_argument('--runs', default=None); p.add_argument('--root', default=None)
    p.add_argument('--gb-core', default=None, help='grey-box core module name (default <system>_core)')
    a = p.parse_args()
    build(a.system, json.loads(a.weights), a.gb_params, a.runs, a.root, a.gb_core)
