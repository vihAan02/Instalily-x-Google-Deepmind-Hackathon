"""System specs (observables, bounds, reference actions) read from docs/<system>/."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SYSTEMS = ['epidemic', 'market', 'traffic', 'power_grid', 'supply_chain', 'wildlife',
           'reservoir', 'ad_auction', 'social_contagion', 'hospital_queue']


def _from_gateway(name):
    """Build one spec from the gateway brief and forecast context in docs/<system>/."""
    brief = json.loads((ROOT / 'docs' / name / 'brief.json').read_text())
    ctx = json.loads((ROOT / 'docs' / name / 'context.json').read_text())
    text = brief['brief']
    rec = json.loads(re.search(r'Reference recovery action: (\{.+?\})', text).group(1))
    pulse = json.loads(re.search(r'Reference pulse action: (\{.+?\})', text).group(1))
    return {'family': name, 'observables': list(ctx['observables']),
            'bounds': {k: list(v) for k, v in ctx['intervention_bounds'].items()},
            'recovery': rec, 'pulse': pulse, 'description': text}


def load_specs():
    specs = {name: _from_gateway(name) for name in SYSTEMS}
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
