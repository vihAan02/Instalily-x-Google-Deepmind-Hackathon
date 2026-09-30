"""One number per candidate, built to match how the public score averages.

31.5% of scored steps are >= 100 steps after the last control change ("deep"), and of those 50.8% are at the
all-zero recovery action and 49.2% at a pulse-like setting (measured on 40 x 4,000 eval_like schedules). Deep
steps are therefore scored by the two directly measured fixed points; the remaining 68.5% are scored by
importance-weighted LORO restricted to the shallow steps of the research runs (age < 100), which is what those
runs actually measure.

    est = 0.685 * IW-LORO(age < 100) + 0.315 * (0.508 * score(zero fixed point) + 0.492 * score(pulse fixed point))

This is a proxy, not a prediction: the deep term uses two settings to stand for all deep steps, and the two
terms are estimated from different data. It is used only to rank candidates the way the metric would.

  python experiments/soc_pubest.py CORE:p1.json,p2.json:predsdir [...]
"""
import importlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'modeling', 'modeling/greybox', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from score import load_runs  # noqa
from judge import calibrated_sigma  # noqa
from fitnp import simulate  # noqa
import soc_gb_eval as E  # noqa
import soc4  # noqa

OBS = ['adopters_a', 'adopters_b']
SIG = calibrated_sigma('social_contagion', OBS)
W_DEEP, W_ZERO = 0.315, 0.508
TZ, TP = np.array([99.0, 78.4]), np.array([241.4, 147.1])
runs = load_runs('social_contagion')
Y = [np.array([[o[k] for k in OBS] for o in r['observations']]) for r in runs]
IW = soc4.iw_weights(runs, E.SPEC['bounds'])
AGE = []
for r in runs:
    u = np.array([[a[c] for c in soc4.CTR] for a in r['actions']], float)
    age = np.zeros(len(u))
    for t in range(1, len(u)):
        age[t] = 0 if np.any(u[t] != u[t - 1]) else age[t - 1] + 1
    AGE.append(age)

print(f'{"candidate":30s} {"est":>6s} {"est_a":>6s} {"est_b":>6s} | {"shallow":>7s} {"deep":>6s} '
      f'{"zeroFP":>6s} {"pulseFP":>7s} | {"LORO":>6s}')
for arg in sys.argv[1:]:
    core_name, params, pdir = arg.split(':')
    core = importlib.import_module(core_name)
    Ps = [json.loads(Path(p).read_text()) for p in params.split(',')]
    hold = lambda y0, u, T: np.mean([simulate(core, P, np.asarray(y0, float),  # noqa
                                              np.tile(np.asarray(u, float), (T, 1))) for P in Ps], 0)
    z = hold([50, 38], (0, 0, 0), 2500)[-1]
    p4 = hold([48.57, 50.90], (9, 2, 0.3), 1500)[-1]
    fz = 1 / (1 + np.abs(z - TZ) / SIG)          # per observable
    fp4 = 1 / (1 + np.abs(p4 - TP) / SIG)
    num = np.zeros(2); den = np.zeros(2)
    plain = []
    for i, r in enumerate(runs):
        F = np.load(ROOT / pdir / f'loro__{r["file"][:-5]}.npy')
        s = 1 / (1 + np.abs(F - Y[i]) / SIG)
        plain.append(s.mean())
        m = AGE[i] < 100
        num += (s[m] * IW[i][m][:, None]).sum(0); den += IW[i][m].sum()
    sh_o = num / den
    deep_o = W_ZERO * fz + (1 - W_ZERO) * fp4
    est_o = (1 - W_DEEP) * sh_o + W_DEEP * deep_o
    sz, sp, sh, deep, est = fz.mean(), fp4.mean(), sh_o.mean(), deep_o.mean(), est_o.mean()
    print(f'{Path(pdir).name:30s} {est:6.4f} {est_o[0]:6.4f} {est_o[1]:6.4f} | {sh:7.4f} {deep:6.3f} '
          f'{sz:6.3f} {sp:7.3f} | {np.mean(plain):6.4f}')
