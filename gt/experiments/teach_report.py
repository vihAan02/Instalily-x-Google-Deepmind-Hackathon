"""Score the synthetic-data (teacher) experiments: every teacher variant, alone and mixed with the physics model,
on the LORO judge (best calibrated vs public, beta 0.93) and horizon200. Missing prediction files are skipped.

  python experiments/teach_report.py
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from judge import Judge  # noqa

P = ROOT / 'experiments' / 'preds'


def f(path):
    return lambda stem: np.load(str(path).format(stem=stem))


def mix(*parts):
    return lambda stem: sum(w * g(stem) for w, g in parts)


def score(J, g, sub='all'):
    tot = n = 0
    for stem, Y in J.truth.items():
        v = (1 / (1 + np.abs(g(stem) - Y) / J.sig)).mean(1)[J.start:]
        if sub == 'eval':
            v = v[J.evalmask[stem][J.start:]]
        tot += v.sum(); n += len(v)
    return tot / n


def table(system, judge, entries):
    J = Judge(system, judge)
    print(f'\n{system} [{judge}]  (all steps / eval-like steps)')
    base = None
    for name, g in entries:
        try:
            a, e = score(J, g), score(J, g, 'eval')
        except FileNotFoundError:
            print(f'  {name:44s} (missing)'); continue
        base = a if base is None else base
        print(f'  {name:44s} {a:.3f} / {e:.3f}   vs first row {a - base:+.3f}')


TV = ['teach', 'teachL', 'teachJ', 'teachE', 'teachN']
if __name__ == '__main__':
    # epidemic: live best v6 = 0.25 gb + 0.25 GRU + 0.5 teacher-GRU
    L = P / 'loro' / 'epidemic'; O = ROOT / 'data' / 'epidemic' / 'oof'
    gb, gru = f(O / 'gb_{stem}.npy'), f(O / 'gru_{stem}.npy')
    table('epidemic', 'loro', [('v6 mix with baseline teacher', mix((.25, gb), (.25, gru), (.5, f(L / 'gru__1234-teach__{stem}.npy'))))]
          + [(f'v6 mix with {t}', mix((.25, gb), (.25, gru), (.5, f(L / f'gru__1234-{t}__{{stem}}.npy')))) for t in TV[1:]]
          + [(f'{t} GRU alone', f(L / f'gru__1234-{t}__{{stem}}.npy')) for t in TV] + [('plain GRU (new trainer)', f(L / 'gru__1234-eq__{stem}.npy'))])
    H = P / 'horizon200' / 'epidemic'
    hgb, hgru = f(H / 'gb__123-eq__{stem}.npy'), f(H / 'gru__1234-eq__{stem}.npy')
    table('epidemic', 'horizon200', [(f'v6 mix with {t}', mix((.25, hgb), (.25, hgru), (.5, f(H / f'gru__1234-{t}__{{stem}}.npy')))) for t in TV]
          + [(f'{t} GRU alone', f(H / f'gru__1234-{t}__{{stem}}.npy')) for t in TV])

    # social: v2 physics core, teacher = v2 fold fits
    V2 = P / 'soc_gb' / 'v2pri'; LT = P / 'loro_v2t' / 'social_contagion'; LS = P / 'loro' / 'social_contagion'
    v2 = f(V2 / 'loro__{stem}.npy')
    table('social_contagion', 'loro', [('v2 physics alone (v12 candidate)', v2)]
          + [(f'{w} v2 + {1 - w:g} {t}-GRU(v2 teacher)', mix((w, v2), (1 - w, f(LT / f'gru__12345-{t}__{{stem}}.npy'))))
             for t in ('teach', 'teachJ') for w in (.75, .5)]
          + [(f'{t}-GRU(v2 teacher) alone', f(LT / f'gru__12345-{t}__{{stem}}.npy')) for t in ('teach', 'teachJ')]
          + [('plain GRU', f(LS / 'gru__12345-eq__{stem}.npy'))])
    HT = P / 'horizon200_v2t' / 'social_contagion'; hv2 = f(V2 / 'h200__{stem}.npy')
    table('social_contagion', 'horizon200', [('v2 physics alone', hv2)]
          + [(f'{w} v2 + {1 - w:g} {t}-GRU', mix((w, hv2), (1 - w, f(HT / f'gru__12345-{t}__{{stem}}.npy')))) for t in ('teach', 'teachJ') for w in (.75, .5)])

    # market: physics = agent's v12 core
    LM = P / 'loro_gbt' / 'market'; OM = ROOT / 'data' / 'market' / 'oof'
    gbm, grum = f(OM / 'gbmk_{stem}.npy'), f(OM / 'gru_{stem}.npy')
    table('market', 'loro', [('0.75 gb + 0.25 GRU (v12 candidate)', mix((.75, gbm), (.25, grum))),
                             ('0.75 gb + 0.25 teacher-GRU', mix((.75, gbm), (.25, f(LM / 'gru__12345-teach__{stem}.npy')))),
                             ('0.5 gb + 0.5 teacher-GRU', mix((.5, gbm), (.5, f(LM / 'gru__12345-teach__{stem}.npy')))),
                             ('gb alone', gbm), ('teacher-GRU alone', f(LM / 'gru__12345-teach__{stem}.npy')),
                             ('plain GRU (new trainer)', f(LM / 'gru__12345-eq__{stem}.npy')), ('plain GRU (live-style)', grum)])
    HM = P / 'horizon200' / 'market'; HMT = P / 'horizon200_gbt' / 'market'
    hgbm, hgrum = f(HM / 'gbmk_v12e4__1234-eq__{stem}.npy'), f(HM / 'gru__1234-eq__{stem}.npy')
    table('market', 'horizon200', [('0.75 gb + 0.25 GRU', mix((.75, hgbm), (.25, hgrum))),
                                   ('0.75 gb + 0.25 teacher-GRU', mix((.75, hgbm), (.25, f(HMT / 'gru__1234-teach__{stem}.npy')))),
                                   ('teacher-GRU alone', f(HMT / 'gru__1234-teach__{stem}.npy')), ('plain GRU', hgrum)])

    # supply: physics = agent's v7 core
    LSC = P / 'loro_gbt' / 'supply_chain'; OS = ROOT / 'data' / 'supply_chain' / 'oof'
    gbs = f(OS / 'gbsc_{stem}.npy')
    table('supply_chain', 'loro', [('gb alone (v12 candidate)', gbs),
                                   ('0.75 gb + 0.25 teacher-GRU', mix((.75, gbs), (.25, f(LSC / 'gru__1234-teach__{stem}.npy')))),
                                   ('0.5 gb + 0.5 teacher-GRU', mix((.5, gbs), (.5, f(LSC / 'gru__1234-teach__{stem}.npy')))),
                                   ('teacher-GRU alone', f(LSC / 'gru__1234-teach__{stem}.npy')),
                                   ('plain GRU (new trainer)', f(LSC / 'gru__1234-eq__{stem}.npy')),
                                   ('HGB (live v1 family)', f(OS / 'fm_hgb_{stem}.npy'))])
    HS = P / 'sc_gb' / 'supply_chain_core_v7'; HST = P / 'horizon200_gbt' / 'supply_chain'
    table('supply_chain', 'horizon200', [('gb alone', f(HS / 'h200__{stem}.npy')),
                                         ('0.75 gb + 0.25 teacher-GRU', mix((.75, f(HS / 'h200__{stem}.npy')), (.25, f(HST / 'gru__1234-teach__{stem}.npy')))),
                                         ('teacher-GRU alone', f(HST / 'gru__1234-teach__{stem}.npy'))])
