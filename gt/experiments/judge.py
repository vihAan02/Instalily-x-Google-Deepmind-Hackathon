"""Score branch-test predictions and back-test the judges against what the public leaderboard told us.

  python experiments/judge.py table <system> [--judge horizon200]      # every member x recipe, + eval-like-only
  python experiments/judge.py backtest [--judge horizon200]            # which judge agrees with public results

A 'mix' is {member__recipe: weight}. Scores use the calibrated sigma (proxy std x modeling/sigma_scale.json).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for p in ('tools', 'experiments'):
    sys.path.insert(0, str(ROOT / p))
from specs import load_specs, SYSTEMS  # noqa
from score import load_runs, proxy_sigma  # noqa
from data_audit import step_class  # noqa

# Public facts: (system, better mix, worse mix, public delta, note). Recipes name the runs each uploaded
# version was actually trained on (v1/v2 = runs 001-003, v3/v4 = 001-004, v5 = 001-005).
FACTS = [
    ('epidemic', {'gb__123-eq': 1}, {'gb__123-eq': .75, 'fm_et__1234-eq': .25}, .036, 'v2 gb vs v3.1 gb+ET'),
    ('epidemic', {'gb__123-eq': .5, 'gru__1234-eq': .5}, {'gb__123-eq': 1}, .042, 'v4 gb+GRU vs v2 gb'),
    ('epidemic', {'gb__123-eq': 1}, {'fm_hgb__123-eq': .5, 'fm_et__123-eq': .5}, .224, 'v2 gb vs v1 M1'),
    ('epidemic', {'gb__123-eq': .75, 'fm_et__1234-eq': .25}, {'gb__1234-eq': .75, 'fm_et__1234-eq': .25}, .016,
     'DATA: gb 3-run vs 4-run'),
    ('social_contagion', {'gb__1234-eq': .75, 'gru__1234-eq': .25}, {'gb__1234-eq': 1}, .048, 'v3 gb+GRU vs v2.1 gb'),
    ('social_contagion', {'gb__123-eq': 1}, {'fm_ridge__123-eq': .5, 'fm_hgb__123-eq': .5}, .031, 'v2 gb vs v1 M1'),
    ('social_contagion', {'gb__123-eq': 1}, {'gb__1234-eq': 1}, .021, 'DATA: gb 3-run vs 4-run'),
    ('social_contagion', {'gb__1234-eq': .75, 'gru__1234-eq': .25}, {'gb__12345-eq': .75, 'fm_et__12345-eq': .25},
     .008, 'v4 vs v5 (gb+ET, 5 runs)'),
    ('market', {'gru__1234-eq': 1}, {'fm_et__123-eq': 1}, .082, 'v4 GRU vs v1 ET'),
    ('market', {'gru__1234-eq': 1}, {'gru__12345-eq': .75, 'fm_hgb__12345-eq': .25}, .031, 'v4 vs v5 (GRU+HGB, 5 runs)'),
    ('hospital_queue', {'fm_et__1234-eq': .25, 'gru__1234-eq': .75}, {'fm_hgb__123-eq': 1}, .074, 'v3 vs v1 HGB'),
    ('hospital_queue', {'fm_et__1234-eq': .25, 'gru__1234-eq': .75}, {'fm_hgb__123-eq': .5, 'gru__123-eq': .5}, .039,
     'v3 vs v2'),
    ('hospital_queue', {'fm_hgb__123-eq': .5, 'gru__123-eq': .5}, {'fm_hgb__123-eq': 1}, .036, 'v2 vs v1'),
    ('hospital_queue', {'fm_et__1234-eq': .25, 'gru__1234-eq': .75}, {'fm_et__12345-eq': .25, 'gru__12345-eq': .75},
     .007, 'DATA: 4-run vs 5-run, same weights'),
    ('supply_chain', {'fm_hgb__123-eq': 1}, {'fm_hgb__123-eq': .5, 'gru__123-eq': .5}, .064, 'v1 HGB vs v2 HGB+GRU'),
    ('supply_chain', {'fm_hgb__123-eq': 1}, {'fm_hgb__1234-eq': 1}, .021, 'DATA: HGB 3-run vs 4-run'),
    ('traffic', {'fm_et__1234-eq': .5, 'gru__1234-eq': .5}, {'fm_et__123-eq': 1}, .065, 'v3 vs v1 ET'),
    ('traffic', {'fm_et__1234-eq': .5, 'gru__1234-eq': .5}, {'fm_et__123-eq': .5, 'gru__123-eq': .5}, .028,
     'DATA: 4-run vs 3-run (4-run better here)'),
    ('power_grid', {'fm_ridge__123-eq': .25, 'fm_hgb__123-eq': .25, 'gru__123-eq': .5},
     {'fm_ridge__123-eq': .5, 'fm_hgb__123-eq': .5}, .037, 'v2 vs v1'),
    ('power_grid', {'fm_et__1234-eq': .25, 'fm_hgb__1234-eq': .25, 'gru__1234-eq': .5},
     {'fm_ridge__123-eq': .25, 'fm_hgb__123-eq': .25, 'gru__123-eq': .5}, .067, 'v3 vs v2 (data + weights)'),
    ('wildlife', {'fm_ridge__123-eq': 1 / 6, 'fm_hgb__123-eq': 1 / 6, 'fm_et__123-eq': 1 / 6, 'gru__123-eq': .5},
     {'fm_ridge__123-eq': 1 / 3, 'fm_hgb__123-eq': 1 / 3, 'fm_et__123-eq': 1 / 3}, .082, 'v2 vs v1'),
    ('wildlife', {'fm_hgb__1234-eq': .25, 'gru__1234-eq': .75},
     {'fm_ridge__123-eq': 1 / 6, 'fm_hgb__123-eq': 1 / 6, 'fm_et__123-eq': 1 / 6, 'gru__123-eq': .5}, .035,
     'v3 vs v2 (data + weights)'),
    ('ad_auction', {'gb__1234-eq': 1}, {'fm_ridge__123-eq': 1 / 6, 'fm_hgb__123-eq': 1 / 6, 'fm_et__123-eq': 1 / 6,
                                        'gru__123-eq': .5}, .189, 'v3 gb vs v2'),
    ('ad_auction', {'fm_ridge__123-eq': 1 / 6, 'fm_hgb__123-eq': 1 / 6, 'fm_et__123-eq': 1 / 6, 'gru__123-eq': .5},
     {'fm_ridge__123-eq': 1 / 3, 'fm_hgb__123-eq': 1 / 3, 'fm_et__123-eq': 1 / 3}, .081, 'v2 vs v1'),
    # v6 / v7 (Fri night)
    ('epidemic', {'gb__123-eq': .25, 'gru__1234-eq': .25, 'gru__1234-teach': .5}, {'gb__123-eq': .5, 'gru__1234-eq': .5},
     .006, 'v6 teacher mix vs v4'),
    ('epidemic', {'gb__123-eq': .25, 'gru__1234-eq': .25, 'gru__1234-teach': .5}, {'gru__1234-eq': .25, 'gru__1234-teach': .75},
     .013, 'v6 vs v7 (drop gb, teacher .75)'),
    ('traffic', {'gru__1234-eq': 1}, {'fm_et__1234-eq': .375, 'gru__1234-eq': .625}, .033, 'v7 GRU-only vs v4 mix'),
    ('power_grid', {'fm_et__1234-eq': .125, 'fm_hgb__1234-eq': .375, 'gru__1234-eq': .5}, {'gru__1234-eq': 1}, .010,
     'v4 mix vs v7 GRU-only'),
    ('wildlife', {'gru__1234-eq': 1}, {'fm_hgb__1234-eq': .25, 'gru__1234-eq': .75}, .027, 'v7 GRU-only vs v4 mix'),
    ('supply_chain', {'fm_hgb__123-eq': 1}, {'gru__1234-eq': 1}, .010, 'v1 HGB vs v7 GRU-only'),
]


def calibrated_sigma(system, obs):
    k = json.loads((ROOT / 'modeling' / 'sigma_scale.json').read_text()).get(system, 1.0)
    s = proxy_sigma(system, obs)
    return np.array([s[o] * k for o in obs])


class Judge:
    def __init__(self, system, judge='horizon200', runs_filter=None):
        self.system, self.judge = system, judge
        self.spec = load_specs()[system]; obs = list(self.spec['observables'])
        self.sig = calibrated_sigma(system, obs)
        self.oof = judge == 'oof'   # the existing leave-one-run-out predictions in data/<system>/oof (recipe ignored)
        self.dir = ROOT / 'data' / system / 'oof' if self.oof else ROOT / 'experiments' / 'preds' / judge / system
        self.start = int(judge[len('horizon'):].split('_')[0]) if judge.startswith('horizon') else 0
        self.runs = [r for r in load_runs(system) if len(r['actions']) > self.start
                     and (runs_filter is None or r['file'][2] in runs_filter)]
        self.truth = {r['file'][:-5]: np.array([[o[k] for k in obs] for o in r['observations']]) for r in self.runs}
        self.evalmask = {r['file'][:-5]: np.array([step_class(self.spec, a) == 'eval' for a in r['actions']])
                         for r in self.runs}

    def path(self, name, stem):
        if self.oof:
            return self.dir / f'{name.split("__")[0]}_{stem}.npy'
        return self.dir / f'{name}__{stem}.npy'

    def members(self):
        if self.oof:
            names = {p.name.rsplit('_', 2)[0] + '__oof' for p in self.dir.glob('*.npy')}
            names = {n.split('_0')[0] if '_0' in n else n for n in names}
        else:
            names = {p.name.split('__')[0] + '__' + p.name.split('__')[1] for p in self.dir.glob('*.npy')}
        return sorted(n for n in names if self.has(n))

    def has(self, name):
        return all(self.path(name, s).exists() for s in self.truth)

    def pred(self, mix, stem):
        return sum(w * np.load(self.path(m, stem)) for m, w in mix.items())

    def score(self, mix, subset='all'):
        """Step-weighted mean of 1/(1+|e|/sigma) over scored steps of every run (t >= start)."""
        tot, n = 0.0, 0
        for stem, Y in self.truth.items():
            P = self.pred(mix, stem)
            s = (1 / (1 + np.abs(P - Y) / self.sig)).mean(1)[self.start:]
            m = self.evalmask[stem][self.start:]
            if subset == 'eval':
                s = s[m]
            elif subset == 'off':
                s = s[~m]
            tot += s.sum(); n += len(s)
        return tot / max(n, 1)


def table(system, judge):
    J = Judge(system, judge)
    rows = []
    for m in J.members():
        rows.append((m, J.score({m: 1}), J.score({m: 1}, 'eval'), J.score({m: 1}, 'off')))
    rows.sort(key=lambda r: -r[1])
    print(f'{system} [{judge}]  scored runs {list(J.truth)}  (all / eval-like / off-distribution steps)')
    for m, a, e, o in rows:
        print(f'  {m:28s} {a:.3f}  {e:.3f}  {o:.3f}')
    return rows


def backtest(judge):
    ok = ok_e = n = 0
    out = []
    for system, better, worse, delta, note in FACTS:
        J = Judge(system, judge)
        if not all(J.has(m) for m in list(better) + list(worse)):
            out.append(f'  {system:17s} {note:40s} (missing preds)')
            continue
        if J.oof and {m.split('__')[0]: w for m, w in better.items()} == {m.split('__')[0]: w for m, w in worse.items()}:
            out.append(f'  {system:17s} {note:40s} (n/a: same members, data-only difference)')
            continue
        res = []
        for subset in ('all', 'eval'):
            d = J.score(better, subset) - J.score(worse, subset)
            res.append(d)
        agree, agree_e = res[0] > 0, res[1] > 0
        ok += agree; ok_e += agree_e; n += 1
        out.append(f'  {system:17s} {note:40s} public +{delta:.3f}  all {res[0]:+.3f} {"ok " if agree else "BAD"}'
                   f'  eval-like {res[1]:+.3f} {"ok " if agree_e else "BAD"}')
    print(f'Backtest [{judge}]: public orderings reproduced: all steps {ok}/{n}, eval-like steps {ok_e}/{n}')
    print('\n'.join(out))


def search(system, judge, members, subset='eval', step=0.125, top=6):
    """Grid-search mixture weights over the given member__recipe names."""
    import itertools
    J = Judge(system, judge)
    members = [m for m in members if J.has(m)]
    grid = np.arange(0, 1 + 1e-9, step)
    res = []
    for w in itertools.product(grid, repeat=len(members)):
        if abs(sum(w) - 1) > 1e-9:
            continue
        mix = {m: x for m, x in zip(members, w) if x > 0}
        res.append((J.score(mix, subset), J.score(mix, 'all'), mix))
    res.sort(key=lambda r: -r[0])
    print(f'{system} [{judge}] best mixes by {subset}-steps score (then all-steps):')
    for sc, sa, mix in res[:top]:
        print(f'  {sc:.3f} {sa:.3f}  ' + ' + '.join(f'{x:g} {m}' for m, x in mix.items()))
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode'); p.add_argument('systems', nargs='*'); p.add_argument('--judge', default='horizon200')
    p.add_argument('--members', default=''); p.add_argument('--subset', default='eval')
    a = p.parse_args()
    if a.mode == 'search':
        for s in a.systems:
            search(s, a.judge, a.members.split(','), a.subset)
        sys.exit()
    if a.mode == 'table':
        for s in a.systems or SYSTEMS:
            table(s, a.judge)
    else:
        backtest(a.judge)
