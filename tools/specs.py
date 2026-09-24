"""System specs (observables, bounds, reference actions) parsed from the kit's briefs.md.

Once gateway briefs are downloaded to docs/<system>/brief.json, prefer those.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIEFS_MD = ROOT.parent / 'toronto26-participant-kit' / 'briefs.md'

SYSTEMS = ['epidemic', 'market', 'traffic', 'power_grid', 'supply_chain', 'wildlife',
           'reservoir', 'ad_auction', 'social_contagion', 'hospital_queue']


def _parse_md():
    text = BRIEFS_MD.read_text()
    sections = re.split(r'^## ', text, flags=re.M)[1:]
    specs = {}
    for sec in sections:
        name, body = sec.split('\n', 1)
        name = name.strip()
        obs = re.search(r'Observables: (.+?)\.\s*$', body, flags=re.M).group(1)
        observables = [o.strip() for o in obs.split(',')]
        bounds = {}
        for m in re.finditer(r'^\| (\w+) \| ([\d.]+) \| ([\d.]+) \|', body, flags=re.M):
            bounds[m.group(1)] = [float(m.group(2)), float(m.group(3))]
        rec = json.loads(re.search(r'Reference recovery action: `(\{.+?\})`', body).group(1))
        pulse = json.loads(re.search(r'Reference pulse action: `(\{.+?\})`', body).group(1))
        description = body.split('\n\nObservables:')[0].strip()
        specs[name] = {'family': name, 'observables': observables, 'bounds': bounds,
                       'recovery': rec, 'pulse': pulse, 'description': description}
    return specs


def load_specs():
    specs = _parse_md()
    for name in specs:
        brief_path = ROOT / 'docs' / name / 'brief.json'
        if brief_path.exists():
            brief = json.loads(brief_path.read_text())
            specs[name]['brief'] = brief
            if 'observables' in brief:
                specs[name]['observables'] = list(brief['observables'])
            if 'interventions' in brief:
                specs[name]['bounds'] = {k: list(v) for k, v in brief['interventions'].items()}
        docs_path = ROOT / 'docs' / name / 'documents.json'
        if docs_path.exists():
            specs[name]['documents'] = json.loads(docs_path.read_text())
    return specs


def make_context(spec):
    """The runner's context mapping: the gateway's forecast_context when downloaded."""
    ctx_path = ROOT / 'docs' / spec['family'] / 'context.json'
    if ctx_path.exists():
        return json.loads(ctx_path.read_text())
    docs = spec.get('documents', [])
    if isinstance(docs, dict):
        docs = docs.get('documents', docs)
    return {'protocol': 'local', 'revision': 'local', 'family': spec['family'],
            'observables': list(spec['observables']),
            'intervention_bounds': {k: list(v) for k, v in spec['bounds'].items()},
            'brief': spec.get('brief', spec['description']), 'documents': docs}


if __name__ == '__main__':
    specs = load_specs()
    assert sorted(specs) == sorted(SYSTEMS), sorted(specs)
    for name in SYSTEMS:
        s = specs[name]
        print(f"{name:17s} obs={s['observables']} controls={list(s['bounds'])}")
