"""Gemma research assistant: send a system's brief + compact data summary + a question; save the transcript.

  python research/gemma.py sustain [systems...]
"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from specs import SYSTEMS, load_specs  # noqa
from score import load_runs  # noqa

MODEL = 'gemma-4-31b-it'


def summarize_runs(system, max_segments=40):
    lines = []
    for r in load_runs(system):
        lines.append(f"RUN {r['file']} initial={ {k: round(v, 2) for k, v in r['initial'].items()} }")
        t = 0
        for label, action, n in r['segments'][:max_segments]:
            obs_end = r['observations'][t + n - 1]
            mid = r['observations'][t + n // 2]
            lines.append(f"  t={t:4d} hold {n:3d} {label[:10]:10s} action={ {k: round(v, 3) for k, v in action.items()} } "
                         f"mid={ {k: round(v, 2) for k, v in mid.items()} } end={ {k: round(v, 2) for k, v in obs_end.items()} }")
            t += n
    return '\n'.join(lines)


def ask(system, question, extra=''):
    from google import genai
    spec = load_specs()[system]
    brief = json.loads((ROOT / 'docs' / system / 'brief.json').read_text())['brief']
    prompt = (f"You are helping with system identification of a black-box simulator called '{system}'.\n\n"
              f"BRIEF:\n{brief}\n\nOBSERVABLES: {spec['observables']}\nCONTROL BOUNDS: {spec['bounds']}\n"
              f"REFERENCE RECOVERY ACTION: {spec['recovery']}\nREFERENCE PULSE ACTION: {spec['pulse']}\n\n"
              f"EXPERIMENT DATA SO FAR (every run starts from the same fixed reset; one tick per step):\n"
              f"{summarize_runs(system)}\n\n{extra}\n\nQUESTION:\n{question}")
    with genai.Client(api_key=os.environ['GEMMA_API_KEY']) as c:
        for attempt in range(3):
            try:
                text = c.models.generate_content(model=MODEL, contents=prompt).text or ''
                break
            except Exception as e:  # rate limits etc.
                text = f'ERROR {e}'
                time.sleep(10 * (attempt + 1))
    out = ROOT / 'docs' / system / 'gemma'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d_%H%M%S')}.md"
    path.write_text(f"# {system} — {time.strftime('%Y-%m-%d %H:%M')}\n\n## Question\n{question}\n\n## Gemma ({MODEL})\n{text}\n")
    return text, path


SUSTAIN_Q = """1. List the three candidate hidden memory mechanisms suggested by the brief, and for each say whether the data
   above looks consistent with it being ACTIVE (exactly two of three are active). Be brief and cite data.
2. The hidden test episodes are 4000 steps long and a quarter of them hold controls fixed for long stretches.
   Our data has no hold longer than ~300 steps. Propose TWO constant control settings (within bounds) that we should
   each hold for a long time (first for 200 steps, then the second for 100 steps, in one run from reset) to learn the
   most about slow effects, saturation levels and the active mechanisms. They should be typical of what a test
   schedule could contain, not only extremes.
End your answer with a single line of JSON exactly like:
SETTINGS_JSON: [{"<control>": value, ...}, {"<control>": value, ...}]"""


def parse_settings(text, spec):
    m = re.search(r'SETTINGS_JSON:\s*(\[.*\])', text, re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(1).strip().split('\n')[0])
    except Exception:
        return []
    out = []
    for a in arr:
        if isinstance(a, dict):
            out.append({k: min(max(float(a.get(k, spec['recovery'][k])), lo), hi) for k, (lo, hi) in spec['bounds'].items()})
    return out


if __name__ == '__main__':
    mode, systems = sys.argv[1], sys.argv[2:] or SYSTEMS
    if mode == 'sustain':
        specs = load_specs()
        def job(s):
            text, path = ask(s, SUSTAIN_Q)
            sett = parse_settings(text, specs[s])
            (ROOT / 'docs' / s / 'gemma' / 'sustain_settings.json').write_text(json.dumps(sett, indent=1))
            return s, path, sett
        with ThreadPoolExecutor(3) as ex:
            for s, path, sett in ex.map(job, systems):
                print(s, path.name, sett, flush=True)
