"""Free gateway calls only: brief, documents, budget and repeated resets (no steps spent).

  python research/fetch_free.py --resets 30
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'tools'))
from client import Client  # noqa: E402
from specs import SYSTEMS  # noqa: E402


def main(systems, resets):
    with Client(os.environ['GROUNDTRUTH_GATEWAY_URL'], os.environ['GROUNDTRUTH_KEY']) as sim:
        for system in systems:
            ddir, rdir = ROOT / 'docs' / system, ROOT / 'data' / system
            ddir.mkdir(parents=True, exist_ok=True); rdir.mkdir(parents=True, exist_ok=True)
            brief = sim.brief(system)
            (ddir / 'brief.json').write_text(json.dumps(brief, indent=2) + '\n')
            if 'forecast_context' in brief:
                (ddir / 'context.json').write_text(json.dumps(brief['forecast_context'], indent=2) + '\n')
            (ddir / 'documents.json').write_text(json.dumps(sim.documents(system), indent=2) + '\n')
            budget = sim.budget(system)
            (rdir / 'budget.json').write_text(json.dumps(budget, indent=2) + '\n')
            path = rdir / 'resets.json'
            rows = json.loads(path.read_text()) if path.exists() else []
            for _ in range(resets):
                r = sim.reset(system)
                rows.append({'time': time.time(), **r})
            path.write_text(json.dumps(rows, indent=1) + '\n')
            print(f'{system:17s} budget={budget} resets={len(rows)} example={rows[-1] if rows else None}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('systems', nargs='*')
    parser.add_argument('--resets', type=int, default=30)
    args = parser.parse_args()
    main(args.systems or SYSTEMS, args.resets)
