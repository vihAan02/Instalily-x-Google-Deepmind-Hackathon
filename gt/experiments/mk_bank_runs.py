"""Back-test of the local judges against the 11 publicly scored market uploads.

Extracts each scored upload's market/ folder and scores it on our six runs with the calibrated sigma, so we can ask
which local statistic ranks the uploads the way the public board did. Runs 005/006 are genuine holdouts for the
uploads trained on runs 001-004 only (v1..v4, v9, v12, v13b).

  python experiments/mk_bank_runs.py
"""
import importlib.util, json, sys, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments', 'modeling'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, make_context  # noqa
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
from data_audit import step_class  # noqa

SYS = 'market'
WORK = Path('/private/tmp/claude-501/-Users-vihaank-Desktop-deepmind-hackathon/'
            '5d088a6b-cb63-4046-8921-8e85e7e58285/scratchpad/bank')
# version -> (zip, public score, training runs)
BANK = {
    'v1':   ('v1_fm_all10.zip', 0.5641, '123'),
    'v2':   ('v2.1_social_supply.zip', 0.6144, '123'),
    'v3':   ('v3_9sys.zip', 0.6101, '1234'),
    'v4':   ('v4_8sys.zip', 0.6457, '1234'),
    'v5':   ('v5_social_market_hospital.zip', 0.6149, '12345'),
    'v9':   ('v9_sat-slot1_8sys.zip', 0.5987, '123'),
    'v12':  ('v11_market-gb75-gru25.zip', 0.6128, '1234'),
    'v13b': ('v13b_market-gb-teacher_social-restore_epi-teachLE_supply-ens_res-q1_wl-10seeds.zip', 0.5982, '12345'),
    'v15':  ('v15_hosp-gb75_wl-predgb_epi-teachmix_mk-volgb.zip', 0.6364, '12345'),
    'v18c': ('v18c_MON-slot1_market-epi-tests_social-v19c_hosp-restore.zip', 0.6116, '123456'),
    'v21':  ('v21_market-gate-ft56.zip', 0.6318, '123456'),
}


def extract(ver):
    z, _, _ = BANK[ver]
    d = WORK / ver
    if (d / 'market' / 'predict.py').exists():
        return d / 'market'
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / 'uploads' / z) as f:
        for n in f.namelist():
            if '/market/' in n or n.startswith('market/'):
                f.extract(n, d)
    hits = list(d.rglob('market/predict.py'))
    return hits[0].parent if hits else None


def load(ver, folder):
    s = importlib.util.spec_from_file_location(f'bank_{ver}', folder / 'predict.py')
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def clean_truth(r, obs):
    """Denoised observations from data/market/clean (experiments/mk_clean.py), else the raw ones."""
    f = ROOT / 'data' / SYS / 'clean' / r['file']
    src = json.loads(f.read_text())['observations'] if f.exists() else r['observations']
    return np.array([[o[k] for k in obs] for o in src])


def main(clean=False):
    spec = load_specs()[SYS]; obs = list(spec['observables'])
    sig = calibrated_sigma(SYS, obs); ctx = make_context(spec)
    runs = load_runs(SYS)
    print('truth =', 'DENOISED (data/market/clean)' if clean else 'raw research observations')
    rows = []
    for ver in BANK:
        folder = extract(ver)
        if folder is None:
            print(f'  {ver}: market/ not in {BANK[ver][0]}'); continue
        mod = load(ver, folder)
        sc, hold, ev = {}, [], []
        for r in runs:
            P = np.array([[d[k] for k in obs] for d in mod.predict(dict(r['initial']),
                                                                   [dict(a) for a in r['actions']], ctx)])
            Y = clean_truth(r, obs) if clean else np.array([[o[k] for k in obs] for o in r['observations']])
            s = 1 / (1 + np.abs(P - Y) / sig)
            sc[r['file'][:3]] = s
            if r['file'][:3] not in BANK[ver][2]:
                hold.append(s)
            m = np.array([step_class(spec, a) == 'eval' for a in r['actions']])
            ev.append(s[m])
        H = np.concatenate(hold) if hold else None
        E = np.concatenate(ev)
        rows.append(dict(ver=ver, public=BANK[ver][1], trained=BANK[ver][2],
                         all6=float(np.concatenate(list(sc.values())).mean()),
                         hold=None if H is None else float(H.mean()),
                         hold_price=None if H is None else float(H[:, 0].mean()),
                         r56=float(np.concatenate([sc['005'], sc['006']]).mean()),
                         r56_price=float(np.concatenate([sc['005'], sc['006']])[:, 0].mean()),
                         evl=float(E.mean()),
                         per_run={k: round(float(v.mean()), 3) for k, v in sc.items()}))
    rows.sort(key=lambda r: -r['public'])
    print(f'{"ver":5s} {"public":>7s} {"train":>7s} {"all6":>6s} {"eval":>6s} {"r56":>6s} {"r56_p":>6s} '
          f'{"hold":>6s} {"hold_p":>6s}   per-run')
    for r in rows:
        h = f'{r["hold"]:.3f}' if r['hold'] is not None else '  -  '
        hp = f'{r["hold_price"]:.3f}' if r['hold'] is not None else '  -  '
        print(f'{r["ver"]:5s} {r["public"]:7.4f} {r["trained"]:>7s} {r["all6"]:6.3f} {r["evl"]:6.3f} '
              f'{r["r56"]:6.3f} {r["r56_price"]:6.3f} {h:>6s} {hp:>6s}   {r["per_run"]}')
    pub = np.array([r['public'] for r in rows])
    print('\nrank correlation of each local statistic with the public score (all 11 uploads):')
    for key in ('all6', 'evl', 'r56', 'r56_price'):
        x = np.array([r[key] for r in rows])
        from scipy.stats import spearmanr
        print(f'  {key:10s} spearman {spearmanr(x, pub).statistic:+.3f}  pearson {np.corrcoef(x, pub)[0,1]:+.3f}')
    sub = [r for r in rows if r['hold'] is not None and len(r['trained']) == 4]
    if len(sub) > 2:
        from scipy.stats import spearmanr
        x = np.array([r['hold'] for r in sub]); y = np.array([r['public'] for r in sub])
        print(f'  hold (runs-1234 uploads only, n={len(sub)}) spearman {spearmanr(x, y).statistic:+.3f}')
        print('   ', [(r['ver'], round(r['hold'], 3), r['public']) for r in sub])
    tag = 'clean' if clean else 'raw'
    json.dump(rows, (ROOT / 'experiments' / 'preds' / f'mk_bank_runs_{tag}.json').open('w'), indent=1)
    return rows


if __name__ == '__main__':
    main(clean='--clean' in sys.argv)
