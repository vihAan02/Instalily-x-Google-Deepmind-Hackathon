"""Generate the README figures as self-contained, theme-aware, animated SVGs.

    gt/.venv/bin/python assets/hero_trace.py   # only if the banner's forecast trace changes
    gt/.venv/bin/python assets/make_figures.py # needs fontTools (in gt/.venv)

Every color lives in PALETTE below (light + dark). To re-theme the README,
edit PALETTE and re-run; nothing else needs to change. Numbers come from
gt/LOG.md (public leaderboard scores, 4 decimals).

Animation is pure CSS inside each SVG (GitHub strips scripts but runs SVG CSS
animations in README images). Every animated element's resting style is its
final state, so `prefers-reduced-motion` and any renderer without animation
support show the finished chart.

Type is IBM Plex Sans / Plex Mono (SIL OFL, assets/fonts/). An SVG shown through
<img> cannot fetch fonts, so each figure embeds its own subset: only the glyphs
it draws, only the weights it uses, as base64 WOFF inside its <style>.
"""
import base64
import html
import io
import json
import re
from pathlib import Path

from fontTools import subset as ft_subset
from fontTools.ttLib import TTFont

OUT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- palette
# Placeholder scheme. Swap these values for the final color scheme.
# Black + light blue. Every figure is a black card in both GitHub themes, so the
# two modes share one set of values (keep both keys so a theme can diverge later).
SCHEME = {
    'surface': '#000000',
    'ink': '#f2f5f8',        # primary text
    'ink2': '#a3adb8',       # secondary text
    'muted': '#7d8590',      # axis labels
    'grid': '#1c2128',
    'base': '#6b7280',       # "before" marks (first upload)
    'accent': '#7cc4ff',     # light blue: "after" marks (final model)
    'accent2': '#b9e0ff',    # paler blue: highlights
    'hero_bg': '#000000',    # banner background
    'hero_ink': '#f2f5f8',
    'hero_ink2': '#a3adb8',
    'hero_fc': '#7cc4ff',    # banner forecast line
    'hero_hi': '#7cc4ff',    # banner highlight (placement)
}
PALETTE = {'light': SCHEME, 'dark': SCHEME}

# Charts below the fold usually finish before anyone scrolls to them, so they
# replay: CYCLE seconds per loop, the finished chart held for most of it.
# Set LOOP_CHARTS = False to play once on load (the banner always plays once).
LOOP_CHARTS = True
CYCLE = 12.0

FONT = "'IBM Plex Sans', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
FONT_DIR = OUT / 'fonts'
FACES = {  # (family, weight) -> file in assets/fonts/
    ('IBM Plex Sans', 400): 'IBMPlexSans-Regular.woff',
    ('IBM Plex Sans', 600): 'IBMPlexSans-SemiBold.woff',
    ('IBM Plex Sans', 700): 'IBMPlexSans-Bold.woff',
    ('IBM Plex Mono', 400): 'IBMPlexMono-Regular.woff',
    ('IBM Plex Mono', 600): 'IBMPlexMono-SemiBold.woff',
}
EASE = 'cubic-bezier(.45,0,.2,1)'

# ---------------------------------------------------------------- data (gt/LOG.md)
PLACEMENT = 'Top 12 · Invited to present as a finalist'

# (label, first public upload v1, final public score)
SYSTEMS = [
    ('Ad auction',       0.5780, 0.8939),
    ('Reservoir',        0.6182, 0.8423),
    ('Traffic',          0.6755, 0.7915),
    ('Wildlife',         0.6131, 0.7819),
    ('Supply chain',     0.6972, 0.7814),
    ('Power grid',       0.6479, 0.7647),
    ('Hospital queue',   0.6135, 0.7486),
    ('Epidemic',         0.4722, 0.7485),
    ('Social contagion', 0.4908, 0.6715),
    ('Market',           0.5641, 0.6457),
]
MEAN_V1, MEAN_FINAL = 0.5971, 0.7670

# (version, day, best-of-each mean on the public board)
PROGRESSION = [
    ('v1',   'Wed', 0.5971), ('v1.1', 'Wed', 0.6143), ('v2',   'Thu', 0.6655),
    ('v3',   'Thu', 0.7027), ('v4',   'Fri', 0.7196), ('v14',  'Sun', 0.7430),
    ('v15',  'Sun', 0.7491), ('v18c', 'Mon', 0.7558), ('v23',  'Mon', 0.7617),
    ('v19d', 'Mon', 0.7636), ('v31',  'Wed', 0.7670),
]


# ---------------------------------------------------------------- svg helpers
def theme_css():
    def vars_(p):
        return ';'.join(f'--{k}:{v}' for k, v in p.items())
    return (f"svg{{{vars_(PALETTE['light'])}}}"
            f"@media (prefers-color-scheme: dark){{svg{{{vars_(PALETTE['dark'])}}}}}"
            f"text{{font-family:{FONT}}}.mono{{font-family:{MONO}}}")


def svg(w, h, body, title, desc, css='', bg=True):
    motion = '@media (prefers-reduced-motion: reduce){*{animation:none!important}}'
    rect = f'<rect width="{w}" height="{h}" rx="12" fill="var(--surface)"/>' if bg else ''
    doc = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
            f'height="{h}" role="img" aria-labelledby="t d">'
            f'<title id="t">{title}</title><desc id="d">{desc}</desc>'
            f'<style>{theme_css()}{css}{motion}</style>{rect}{body}</svg>\n')
    return embed_fonts(doc)


def _subset_woff(path, chars):
    font = TTFont(path)
    opts = ft_subset.Options()
    opts.flavor = 'woff'
    opts.layout_features = ['kern', 'liga', 'calt', 'tnum']
    opts.name_IDs, opts.notdef_outline = [], True
    sub = ft_subset.Subsetter(opts)
    sub.populate(text=chars)
    sub.subset(font)
    buf = io.BytesIO()
    font.flavor = 'woff'
    font.save(buf)
    return base64.b64encode(buf.getvalue()).decode()


def embed_fonts(doc):
    """Add @font-face rules (subset to this figure's glyphs) to an SVG string."""
    faces = {}
    for m in re.finditer(r'<text\b([^>]*)>(.*?)</text>', doc, re.S):
        attrs, inner = m.group(1), m.group(2)
        fam = 'IBM Plex Mono' if 'class="mono' in attrs else 'IBM Plex Sans'
        w = int((re.search(r'font-weight="(\d+)"', attrs) or [0, 400])[1])
        parts = [(w, t) for t in re.split(r'<tspan[^>]*>.*?</tspan>', inner, flags=re.S)]
        for ts in re.finditer(r'<tspan\b([^>]*)>(.*?)</tspan>', inner, re.S):
            tw = re.search(r'font-weight="(\d+)"', ts.group(1))
            parts.append((int(tw[1]) if tw else w, ts.group(2)))
        for wt, t in parts:
            faces.setdefault((fam, wt), set()).update(html.unescape(re.sub(r'<[^>]+>', '', t)))
    css = ''
    for (fam, wt), chars in sorted(faces.items()):
        chars.discard('\n')
        if not chars:
            continue
        b64 = _subset_woff(FONT_DIR / FACES[(fam, wt)], ''.join(sorted(chars)))
        css += (f"@font-face{{font-family:'{fam}';font-weight:{wt};"
                f"src:url(data:font/woff;base64,{b64}) format('woff')}}")
    return doc.replace('<style>', '<style>' + css, 1)


def loop_keyframes(name, start, end, active=0.22):
    """Keyframes for a looping chart: animate over the first `active` share of
    the cycle, hold the end state, fade back to the start in the last 4%."""
    return (f'@keyframes {name}{{0%{{{start}}}{active * 100:.0f}%{{{end}}}'
            f'95%{{{end}}}100%{{{start}}}}}')


def once_keyframes(name, start, end):
    return f'@keyframes {name}{{from{{{start}}}to{{{end}}}}}'


def chart_anim(name, delay, once_dur=1.6):
    if LOOP_CHARTS:
        return f'animation:{name} {CYCLE}s {EASE} {delay:.2f}s infinite both'
    return f'animation:{name} {once_dur}s {EASE} {delay:.2f}s both'


def keyframes(name, start, end, active=0.22):
    return loop_keyframes(name, start, end, active) if LOOP_CHARTS else once_keyframes(name, start, end)


def poly(xs, ys):
    return ' '.join(f'{x:.1f},{y:.1f}' for x, y in zip(xs, ys))


# ---------------------------------------------------------------- hero
HERO_CHART = 'multi'     # banner chart strip: current | reference | progression | multi
HERO_W, HERO_H = 1280, 560
CX0, CX1 = 64, 1216


def _tight(vals, pad=0.06):
    lo, hi = min(vals), max(vals)
    d = (hi - lo) or 1.0
    return lo - pad * d, hi + pad * d


def _hero_header():
    stats = [('0.597 → 0.767', 'mean public score, first model → final'),
             ('+28.5%', 'relative gain, +0.170 absolute'),
             ('10 / 10', 'systems improved, 2,000 steps each')]
    stat_svg = ''
    for k, (big, small) in enumerate(stats):
        x = 64 + k * 300
        stat_svg += (f'<text x="{x}" y="262" font-size="34" font-weight="700" fill="var(--hero_ink)">{big}</text>'
                     f'<text x="{x}" y="288" font-size="14" fill="var(--hero_ink2)">{small}</text>')
    return f"""
<rect width="{HERO_W}" height="{HERO_H}" rx="12" fill="var(--hero_bg)"/>
<g class="r1">
<text x="64" y="76" font-size="14" letter-spacing="3" fill="var(--hero_ink2)">INSTALILY × GOOGLE DEEPMIND · TORONTO 26</text>
<text x="61" y="140" font-size="62" font-weight="700" fill="var(--hero_ink)">Ground Truth</text>
<text x="64" y="176" font-size="20" fill="var(--hero_ink2)">Forecasting ten hidden simulators 4,000 steps ahead, open-loop.</text>
</g>
<g class="r2"><text x="64" y="212" font-size="17" font-weight="600" fill="var(--hero_hi)">{PLACEMENT}</text></g>
<g class="r3">{stat_svg}</g>"""


def _legend(x, y, items):
    """items: (label, stroke, width, opacity); laid out left to right from x."""
    out = ''
    for label, stroke, sw, op in items:
        out += (f'<line x1="{x}" y1="{y - 4}" x2="{x + 20}" y2="{y - 4}" stroke="{stroke}" '
                f'stroke-opacity="{op}" stroke-width="{sw}"/>'
                f'<text x="{x + 28}" y="{y}" font-size="12" fill="var(--hero_ink2)">{label}</text>')
        x += 28 + 6.0 * len(label) + 22
    return out


def _chart_current():
    tr = json.loads((OUT / 'data' / 'hero_trace.json').read_text())
    cy0, cy1 = 352, 500
    lo, hi = 150, 1050
    n = len(tr['forecast'])
    X = lambda i: CX0 + i / (n - 1) * (CX1 - CX0)  # noqa: E731
    Y = lambda v: cy1 - (v - lo) / (hi - lo) * (cy1 - cy0)  # noqa: E731
    xs = [X(i) for i in range(n)]
    ticks = ''.join(f'<line x1="{X(i):.1f}" y1="{cy0 - 6}" x2="{X(i):.1f}" y2="{cy1}" '
                    f'stroke="var(--hero_ink)" stroke-opacity="0.10" stroke-dasharray="2 4"/>'
                    for i in tr['control_changes'])
    axis = ''.join(f'<text class="mono" x="{X(t):.1f}" y="{cy1 + 22}" text-anchor="middle" '
                   f'font-size="11" fill="var(--hero_ink2)" fill-opacity="0.8">{t}</text>'
                   for t in (0, 200, 400, 600, 799))
    css = (f'#fc{{stroke-dasharray:1;stroke-dashoffset:0;animation:draw 3.4s {EASE} .6s both}}'
           f'#tip{{animation:fade .4s ease 3.8s both}}')
    body = f"""<g class="r3">
<line x1="{CX0}" y1="318" x2="{CX1}" y2="318" stroke="var(--hero_ink)" stroke-opacity="0.12"/>
<text x="{CX0}" y="340" font-size="13" fill="var(--hero_ink2)">Reservoir water level · recorded 800-step run · my final model, open-loop from step 0 (proxy score {tr['proxy_score']:.2f})</text>
{_legend(900, 339, [('readings (noisy)', 'var(--hero_ink)', 1, 0.55), ('forecast', 'var(--hero_fc)', 2.5, 1)])}
{ticks}
<polyline points="{poly(xs, [Y(v) for v in tr['readings']])}" fill="none" stroke="var(--hero_ink)" stroke-opacity="0.55" stroke-width="1" stroke-linejoin="round"/>
{axis}
</g>
<polyline id="fc" pathLength="1" points="{poly(xs, [Y(v) for v in tr['forecast']])}" fill="none" stroke="var(--hero_fc)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
<circle id="tip" cx="{xs[-1]:.1f}" cy="{Y(tr['forecast'][-1]):.1f}" r="4" fill="var(--hero_fc)"/>"""
    return body, css


def _chart_reference():
    """Same idea as the reference repo's banner: data-fitted y-range so the dynamics fill
    the strip, bright thin readings, one heavy forecast line, a bare step axis."""
    tr = json.loads((OUT / 'data' / 'hero_trace.json').read_text())
    cy0, cy1 = 358, 512
    lo, hi = _tight(tr['readings'] + tr['forecast'], 0.04)
    n = len(tr['forecast'])
    X = lambda i: CX0 + i / (n - 1) * (CX1 - CX0)  # noqa: E731
    Y = lambda v: cy1 - (v - lo) / (hi - lo) * (cy1 - cy0)  # noqa: E731
    xs = [X(i) for i in range(n)]
    axis = ''.join(f'<text x="{X(t):.1f}" y="{cy1 + 22}" text-anchor="{a}" font-size="12" '
                   f'fill="var(--hero_ink2)">{lab}</text>'
                   for t, a, lab in ((0, 'start', '0'), (200, 'middle', '200'), (400, 'middle', '400'),
                                     (600, 'middle', '600'), (n - 1, 'end', '800 steps')))
    css = f'#fc{{stroke-dasharray:1;stroke-dashoffset:0;animation:draw 3.2s {EASE} .5s both}}'
    body = f"""<g class="r3">
<text x="{CX0}" y="338" font-size="13" fill="var(--hero_ink2)">Reservoir water level: an 800-step recorded run, forecast open-loop from step 0 (proxy score {tr['proxy_score']:.2f})</text>
{_legend(900, 338, [('Simulator readings (noisy)', 'var(--hero_ink)', 1, 0.85), ('Forecast', 'var(--hero_fc)', 2.5, 1)])}
<line x1="{CX0}" y1="{cy1 + 4}" x2="{CX1}" y2="{cy1 + 4}" stroke="var(--hero_ink)" stroke-opacity="0.15"/>
{axis}
</g>
<polyline id="fc" pathLength="1" points="{poly(xs, [Y(v) for v in tr['forecast']])}" fill="none" stroke="var(--hero_fc)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
<polyline class="r3" points="{poly(xs, [Y(v) for v in tr['readings']])}" fill="none" stroke="var(--hero_ink)" stroke-opacity="0.8" stroke-width="0.8" stroke-linejoin="round"/>"""
    return body, css


def _chart_progression():
    """The week in one line: peak mean public score after every upload that set one."""
    cy0, cy1, x1 = 372, 500, 1120
    lo, hi = 0.58, 0.78
    n = len(PROGRESSION)
    X = lambda i: CX0 + 8 + i / (n - 1) * (x1 - CX0 - 8)  # noqa: E731
    Y = lambda v: cy1 - (v - lo) / (hi - lo) * (cy1 - cy0)  # noqa: E731
    xs = [X(i) for i in range(n)]
    ys = [Y(v) for _, _, v in PROGRESSION]
    area = poly([xs[0]] + xs + [xs[-1]], [cy1] + ys + [cy1])
    grid = ''.join(f'<line x1="{CX0}" y1="{Y(t):.1f}" x2="{x1}" y2="{Y(t):.1f}" stroke="var(--hero_ink)" '
                   f'stroke-opacity="0.08"/><text class="mono" x="{x1 + 8}" y="{Y(t) + 4:.1f}" font-size="11" '
                   f'fill="var(--hero_ink2)" fill-opacity="0.7">{t:.2f}</text>' for t in (0.60, 0.65, 0.70, 0.75))
    labels = ''.join(f'<text class="mono" x="{x:.1f}" y="{cy1 + 22}" text-anchor="middle" font-size="11" '
                     f'fill="var(--hero_ink2)" fill-opacity="0.8">{v}</text>'
                     for x, (v, _, _) in zip(xs, PROGRESSION))
    seg = [0.0]
    for k in range(1, n):
        seg.append(seg[-1] + ((xs[k] - xs[k - 1]) ** 2 + (ys[k] - ys[k - 1]) ** 2) ** .5)
    dur, d0 = 3.0, 0.5
    dots, css = '', [f'#pl{{stroke-dasharray:1;stroke-dashoffset:0;animation:draw {dur}s linear {d0}s both}}',
                     f'#ar{{animation:fade 1.2s ease {d0 + 1.0}s both}}', '.pd{transform-box:fill-box;transform-origin:center}',
                     once_keyframes('pop', 'opacity:0;transform:scale(0)', 'opacity:1;transform:scale(1)')]
    for k in range(n):
        t = d0 + dur * seg[k] / seg[-1]
        r = 5 if k in (0, n - 1) else 3
        dots += f'<circle class="pd q{k}" cx="{xs[k]:.1f}" cy="{ys[k]:.1f}" r="{r}" fill="var(--hero_fc)"/>'
        css.append(f'.q{k}{{animation:pop .35s {EASE} {t:.2f}s both}}')
    css.append(f'#endl{{animation:fade .5s ease {d0 + dur:.2f}s both}}#startl{{animation:fade .5s ease {d0:.2f}s both}}')
    body = f"""<g class="r3">
<text x="{CX0}" y="338" font-size="13" fill="var(--hero_ink2)">Mean public score after every upload that set a new peak · 31 versions, Wed Sep 23 → Wed Sep 30</text>
{grid}{labels}
</g>
<polygon id="ar" points="{area}" fill="var(--hero_fc)" fill-opacity="0.10"/>
<polyline id="pl" pathLength="1" points="{poly(xs, ys)}" fill="none" stroke="var(--hero_fc)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
{dots}
<text id="startl" x="{xs[0] + 10:.1f}" y="{ys[0] - 12:.1f}" font-size="15" font-weight="600" fill="var(--hero_ink2)">0.597</text>
<text id="endl" x="{xs[-1] - 10:.1f}" y="{ys[-1] - 16:.1f}" text-anchor="end" font-size="22" font-weight="700" fill="var(--hero_ink)">0.767</text>"""
    return body, ''.join(css)


def _chart_multi():
    """Three systems with very different dynamics, each forecast open-loop."""
    traces = json.loads((OUT / 'data' / 'hero_multi.json').read_text())
    gap = 40
    pw = (CX1 - CX0 - 2 * gap) / 3
    cy0, cy1 = 384, 512
    body, css = [f'<g class="r3"><text x="{CX0}" y="338" font-size="13" fill="var(--hero_ink2)">Three of the ten systems · recorded 800-step runs · final models, open-loop from step 0</text>'
                 + _legend(1040, 338, [('readings', 'var(--hero_ink)', 1, 0.75), ('forecast', 'var(--hero_fc)', 2.5, 1)])
                 + '</g>'], []
    for k, tr in enumerate(traces):
        x0 = CX0 + k * (pw + gap)
        lo, hi = _tight(tr['readings'] + tr['forecast'], 0.05)
        n = len(tr['forecast'])
        X = lambda i: x0 + i / (n - 1) * pw  # noqa: E731
        Y = lambda v: cy1 - (v - lo) / (hi - lo) * (cy1 - cy0)  # noqa: E731
        xs = [X(i) for i in range(n)]
        body.append(f"""<g class="r3">
<text x="{x0}" y="370" font-size="14" font-weight="600" fill="var(--hero_ink)">{tr['label']}</text>
<text class="mono" x="{x0 + pw}" y="370" text-anchor="end" font-size="12" fill="var(--hero_ink2)">score {tr['proxy_score']:.2f}</text>
<line x1="{x0}" y1="{cy1 + 4}" x2="{x0 + pw}" y2="{cy1 + 4}" stroke="var(--hero_ink)" stroke-opacity="0.15"/>
<text x="{x0}" y="{cy1 + 22}" font-size="11" fill="var(--hero_ink2)" fill-opacity="0.8">0</text>
<text x="{x0 + pw}" y="{cy1 + 22}" text-anchor="end" font-size="11" fill="var(--hero_ink2)" fill-opacity="0.8">800 steps</text>
</g>
<polyline class="mf" id="mf{k}" pathLength="1" points="{poly(xs, [Y(v) for v in tr['forecast']])}" fill="none" stroke="var(--hero_fc)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
<polyline class="r3" points="{poly(xs, [Y(v) for v in tr['readings']])}" fill="none" stroke="var(--hero_ink)" stroke-opacity="0.75" stroke-width="0.7" stroke-linejoin="round"/>""")
        css.append(f'#mf{k}{{stroke-dasharray:1;stroke-dashoffset:0;animation:draw 2.6s {EASE} {0.5 + 0.35 * k:.2f}s both}}')
    return ''.join(body), ''.join(css)


HERO_DESC = {
    'current': 'A forecast of reservoir water level draws over 800 steps of noisy recorded readings.',
    'reference': 'A forecast of reservoir water level draws under 800 steps of noisy recorded readings.',
    'progression': 'A line traces the peak mean public score across the week, from 0.597 to 0.767.',
    'multi': ('Three panels, epidemic daily cases, wildlife prey and power-grid load, each show a '
              'forecast drawing itself under 800 steps of recorded readings.'),
}
HERO_CHARTS = {'current': _chart_current, 'reference': _chart_reference,
               'progression': _chart_progression, 'multi': _chart_multi}


def hero(chart=None):
    chart = chart or HERO_CHART
    body, chart_css = HERO_CHARTS[chart]()
    css = (once_keyframes('draw', 'stroke-dashoffset:1', 'stroke-dashoffset:0')
           + once_keyframes('fade', 'opacity:0', 'opacity:1')
           + once_keyframes('rise', 'opacity:0;transform:translateY(10px)', 'opacity:1;transform:none')
           + f'.r1{{animation:rise .7s {EASE} .05s both}}.r2{{animation:rise .7s {EASE} .2s both}}'
           + f'.r3{{animation:rise .7s {EASE} .35s both}}' + chart_css)
    return svg(HERO_W, HERO_H, _hero_header() + body, 'Ground Truth: forecasting ten hidden simulators',
               f'Banner. {PLACEMENT}. Mean public score rose from 0.597 to 0.767 across ten simulated systems. '
               + HERO_DESC[chart],
               css=css, bg=False)


# ---------------------------------------------------------------- dumbbell
def score_by_system():
    w, row = 960, 40
    top, left, right = 92, 190, 150
    h = top + row * len(SYSTEMS) + 64
    lo, hi = 0.40, 0.95

    def X(v):
        return left + (v - lo) / (hi - lo) * (w - left - right)

    css = [keyframes('grow', 'stroke-dashoffset:1', 'stroke-dashoffset:0'),
           keyframes('pop', 'opacity:0', 'opacity:1', active=0.06)]
    parts = [f'<text x="32" y="40" font-size="20" font-weight="600" fill="var(--ink)">Public score by system, first upload → final model</text>',
             f'<text x="32" y="64" font-size="14" fill="var(--ink2)">Sorted by final score. Score per tick = 1 / (1 + |error| / σ), averaged over 40 × 4,000-step hidden episodes.</text>']
    lx = w - 330
    parts.append(f'<circle cx="{lx}" cy="{top - 14}" r="6" fill="var(--base)"/>'
                 f'<text x="{lx + 12}" y="{top - 9}" font-size="13" fill="var(--ink2)">v1 (Wed, first model)</text>'
                 f'<circle cx="{lx + 170}" cy="{top - 14}" r="6" fill="var(--accent)"/>'
                 f'<text x="{lx + 182}" y="{top - 9}" font-size="13" fill="var(--ink2)">final (v31)</text>'
                 f'<text x="{w - 32}" y="{top - 9}" text-anchor="end" font-size="13" fill="var(--muted)">gain</text>')
    for t in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        x = X(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top + 6}" x2="{x:.1f}" y2="{top + row * len(SYSTEMS)}" '
                     f'stroke="var(--grid)" stroke-width="1"/>'
                     f'<text x="{x:.1f}" y="{top + row * len(SYSTEMS) + 22}" text-anchor="middle" '
                     f'font-size="12" fill="var(--muted)">{t:.1f}</text>')
    for i, (name, a, b) in enumerate(SYSTEMS):
        y = top + row * i + row / 2 + 6
        d = 0.3 + 0.12 * i
        dx = X(a) - X(b)
        css.append(keyframes(f'slide{i}', f'transform:translateX({dx:.1f}px)', 'transform:none'))
        css.append(f'.g{i}{{{chart_anim("grow", d)}}}.s{i}{{{chart_anim(f"slide{i}", d)}}}'
                   f'.l{i}{{{chart_anim("pop", d + (CYCLE * 0.22 if LOOP_CHARTS else 1.6) * 0.9, 0.5)}}}')
        parts.append(f'<text x="{left - 20}" y="{y + 5}" text-anchor="end" font-size="14" fill="var(--ink)">{name}</text>'
                     f'<line class="g{i}" pathLength="1" stroke-dasharray="1" x1="{X(a):.1f}" y1="{y}" x2="{X(b):.1f}" y2="{y}" '
                     f'stroke="var(--accent)" stroke-opacity="0.35" stroke-width="4" stroke-linecap="round"/>'
                     f'<circle cx="{X(a):.1f}" cy="{y}" r="6" fill="var(--base)" stroke="var(--surface)" stroke-width="2"/>'
                     f'<circle class="s{i}" cx="{X(b):.1f}" cy="{y}" r="7" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>'
                     f'<g class="l{i}"><text x="{X(b) + 14:.1f}" y="{y + 5}" font-size="13" font-weight="600" fill="var(--ink)">{b:.3f}</text>'
                     f'<text class="mono" x="{w - 32}" y="{y + 5}" text-anchor="end" font-size="13" fill="var(--ink2)">+{b - a:.3f}</text></g>')
    yb = top + row * len(SYSTEMS) + 50
    parts.append(f'<text x="32" y="{yb}" font-size="13" fill="var(--ink2)">Mean of all 10: '
                 f'<tspan font-weight="600" fill="var(--ink)">{MEAN_V1:.3f} → {MEAN_FINAL:.3f}</tspan> '
                 f'(+{MEAN_FINAL - MEAN_V1:.3f}). Source: public leaderboard, gt/LOG.md.</text>')
    return svg(w, h, ''.join(parts), 'Public score by system',
               'Dumbbell chart: each system\'s v1 and final public score. '
               + '; '.join(f'{n} {a:.3f} to {b:.3f}' for n, a, b in SYSTEMS),
               css=''.join(css))


# ---------------------------------------------------------------- progression
def progression():
    w, h = 960, 430
    left, right, top, bottom = 76, 40, 92, 84
    lo, hi = 0.58, 0.78
    n = len(PROGRESSION)

    def X(i):
        return left + i / (n - 1) * (w - left - right)

    def Y(v):
        return top + (hi - v) / (hi - lo) * (h - top - bottom)

    draw_t = 2.4   # seconds for the line to cross the chart
    css = [keyframes('draw', 'stroke-dashoffset:1', 'stroke-dashoffset:0'),
           keyframes('pop', 'opacity:0;transform:scale(0)', 'opacity:1;transform:none', active=0.04),
           keyframes('fade', 'opacity:0', 'opacity:1', active=0.06)]
    # the loop's draw phase is 22% of CYCLE; scale it to draw_t when playing once
    span = CYCLE * 0.22 if LOOP_CHARTS else draw_t
    css.append(f'#line{{stroke-dasharray:1;{chart_anim("draw", 0.3, draw_t)}}}'
               f'#area{{{chart_anim("fade", 0.3 + span * 0.6, 0.8)}}}'
               f'.pt{{transform-box:fill-box;transform-origin:center}}')
    parts = [f'<text x="32" y="40" font-size="20" font-weight="600" fill="var(--ink)">Mean public score across the week</text>',
             f'<text x="32" y="64" font-size="14" fill="var(--ink2)">Best-of-each-system mean after each upload that set a new peak (Wed Sep 23 → Wed Sep 30).</text>']
    for t in [0.60, 0.65, 0.70, 0.75]:
        y = Y(t)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="var(--grid)"/>'
                     f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="var(--muted)">{t:.2f}</text>')
    pts = [(X(i), Y(v)) for i, (_, _, v) in enumerate(PROGRESSION)]
    path = 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    area = path + f' L{pts[-1][0]:.1f},{Y(lo):.1f} L{pts[0][0]:.1f},{Y(lo):.1f} Z'
    parts.append(f'<path id="area" d="{area}" fill="var(--accent)" fill-opacity="0.08"/>'
                 f'<path id="line" pathLength="1" d="{path}" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-linejoin="round"/>')
    # cumulative path length -> when the line reaches each point
    seg = [0.0]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        seg.append(seg[-1] + ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
    label_above = {0, 2, 3, 5, 8, 10}
    for i, ((ver, day, v), (x, y)) in enumerate(zip(PROGRESSION, pts)):
        d = 0.3 + span * seg[i] / seg[-1]
        css.append(f'.p{i}{{{chart_anim("pop", d, 0.35)}}}.v{i}{{{chart_anim("fade", d + 0.1, 0.4)}}}')
        dy = -14 if i in label_above else 22
        anchor = 'start' if i == 0 else ('end' if i == n - 1 else 'middle')
        parts.append(f'<circle class="pt p{i}" cx="{x:.1f}" cy="{y:.1f}" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>'
                     f'<text class="v{i}" x="{x:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" font-size="12" '
                     f'font-weight="600" fill="var(--ink)">{v:.3f}</text>'
                     f'<text class="mono" x="{x:.1f}" y="{h - bottom + 24}" text-anchor="middle" font-size="12" fill="var(--ink)">{ver}</text>'
                     f'<text x="{x:.1f}" y="{h - bottom + 42}" text-anchor="middle" font-size="11" fill="var(--muted)">{day}</text>')
    parts.append(f'<text x="32" y="{h - 14}" font-size="13" fill="var(--ink2)">Largest steps: v2 (epidemic grey-box, +0.051), v3 (ad-auction grey-box, +0.037), '
                 f'v14 (supply grey-box + teacher GRUs, +0.023).</text>')
    return svg(w, h, ''.join(parts), 'Mean public score across the week',
               'Line chart of the peak mean public score: '
               + ', '.join(f'{v} {s:.4f}' for v, _, s in PROGRESSION),
               css=''.join(css))


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == '--banner-options':
        dest = Path(sys.argv[2])
        dest.mkdir(parents=True, exist_ok=True)
        for k in HERO_CHARTS:
            (dest / f'hero_{k}.svg').write_text(hero(k))
            print('wrote', dest / f'hero_{k}.svg')
        raise SystemExit
    for name, fn in [('hero.svg', hero), ('score_by_system.svg', score_by_system),
                     ('score_progression.svg', progression)]:
        (OUT / name).write_text(fn())
        print('wrote', OUT / name)
