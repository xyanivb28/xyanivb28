"""What every section of the profile README is drawn with: the page's sizes, its two inks per theme, and the small
helpers that turn text, rules and bool grids into SVG. A section is one self-contained SVG: fonts inlined, CSS
keyframes inside, no outside requests, on a transparent ground. `__THEME__` in it is filled in per theme by `themed`.
"""
import base64, html, os, pathlib, re
import numpy as np

PIX = float(os.environ.get("PIX", "1"))  # ink square inside each cell
HP = float(os.environ.get("HP", "2"))   # the hero picture's own cell
HS = float(os.environ.get("HS", "2"))   # and its ink square

HERE = pathlib.Path(__file__).parent

W, PW, RAIL = 846, 340, 212  # desktop width, phone width, where the desktop content column starts

FONT_FILES = {"G": "geist-latin.woff2", "M": "geist-mono-latin.woff2", "D": "doto-var-latin.woff2"}
_fonts = {}  # read when first used, so a section needs only the fonts it sets
THEMES = {"dark": "--ink:#f2f1ec;--bg:#0d1117;--acc:#ff5f2e;--od:.66;--ol:.58;--of:.3;--oh:.18;--dk:inline;--lt:none",
          "light": "--ink:#14140f;--bg:#ffffff;--acc:#cf3d0a;--od:.74;--ol:.7;--of:.34;--oh:.17;--dk:none;--lt:inline"}
BASE = ("text{font-family:G,system-ui,sans-serif;fill:var(--ink)}.m{font-family:M,ui-monospace,monospace}.x{font-family:D,M,monospace}"
        ".d{fill-opacity:var(--od)}.l{fill-opacity:var(--ol)}.f{fill-opacity:var(--of)}.a{fill:var(--acc)}.k{fill:var(--bg)}"
        ".i{fill:var(--ink)}.h{stroke:var(--ink);stroke-opacity:var(--oh);fill:none}.s{stroke:var(--ink);fill:none}"
        ".od{display:var(--dk)}.ol{display:var(--lt)}.px{stroke:var(--ink);fill:none}.pa{stroke:var(--acc);fill:none}.pf{stroke:var(--ink);stroke-opacity:var(--oh);fill:none}")
RM = "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
PULSE = ("@keyframes pu{0%{transform:scale(1);opacity:.85}100%{transform:scale(3.2);opacity:0}}"
         ".pu{transform-box:fill-box;transform-origin:center;animation:pu 2.2s ease-out infinite;opacity:0}")
MARCH = "@keyframes mr{to{stroke-dashoffset:-12}}.mr{animation:mr 1.6s linear infinite}"
# scattered dots dim and return, out of step with each other. sh and sh3 start at full strength; sh2 starts part-way through.
SHIMMER = ("@keyframes sh{0%,100%{opacity:1}50%{opacity:.15}}.sh{animation:sh 5.5s ease-in-out infinite}.sh2{animation-duration:7.5s;animation-delay:-3s}"
           ".sh3{animation-duration:7.5s;animation-delay:2.4s}")
CK = '<defs><pattern id="ck" width="4" height="4" patternUnits="userSpaceOnUse"><path class="i" d="M0 0h2v2H0zM2 2h2v2H2z"/></pattern></defs>'


def fmt(v):
    s = f"{float(v):.2f}".rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def face(k):
    if k not in _fonts:
        _fonts[k] = base64.b64encode((HERE / "fonts" / FONT_FILES[k]).read_bytes()).decode()
    return f"@font-face{{font-family:{k};src:url(data:font/woff2;base64,{_fonts[k]}) format('woff2');font-weight:100 900}}"


def svg(w, h, body, label, css="", fonts="GM", lift=0):
    if lift:  # pull the content up under the section's top rule
        top = hl(0, .5, w)
        body = top + f'<g transform="translate(0 {-lift})">{body.replace(top, "", 1)}</g>'
        h -= lift
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {fmt(w)} {fmt(h)}" width="{fmt(w)}" height="{fmt(h)}" role="img" '
            f'aria-label="{html.escape(label)}" style="__THEME__"><style>{"".join(face(k) for k in fonts)}{BASE}{css}{RM}</style>{body}</svg>')


def T(x, y, s, size=13.5, wt=400, cls="", anchor=None, ls=None, extra=""):
    a = f' text-anchor="{anchor}"' if anchor else ""
    sp = f' letter-spacing="{ls}"' if ls else ""
    c = f' class="{cls}"' if cls else ""
    return f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{fmt(size)}" font-weight="{wt}"{c}{a}{sp}{extra}>{s if "<tspan" in s else html.escape(s)}</text>'


def K(x, y, s, size=11, cls="m l", anchor=None, wt=500):
    """A small uppercase key in mono."""
    return T(x, y, s.upper(), size, wt, cls, anchor, 0.8)


def mw(s, size=11, ls=0.8):
    return len(s) * (0.6 * size + ls)


def hl(x1, y, x2):
    return f'<path class="h" d="M{fmt(x1)} {fmt(y)}H{fmt(x2)}"/>'


def vl(x, y1, y2):
    return f'<path class="h" d="M{fmt(x)} {fmt(y1)}V{fmt(y2)}"/>'


def dots(ink, x0, y0, p=1.0, s=None, cls="px", extra=""):
    """A bool grid as one path: each row's runs are dashed strokes, one dash per cell."""
    s = min(PIX, p) if s is None else s
    H, _ = ink.shape
    off, d = (p - s) / 2, []
    for r in range(H):
        cols = np.flatnonzero(ink[r])
        if not len(cols):
            continue
        br = np.flatnonzero(np.diff(cols) > 1)
        starts = np.concatenate([[cols[0]], cols[br + 1]])
        ends = np.concatenate([cols[br], [cols[-1]]])
        prev = None
        for a, b in zip(starts, ends):
            ln = fmt((b - a) * p + s)
            if prev is None:
                d.append(f"M{fmt(x0 + a * p + off)} {fmt(y0 + r * p + p / 2)}h{ln}")
            else:
                d.append(f"m{fmt((a - prev) * p - s)} 0h{ln}")
            prev = b
    dash = f' stroke-dasharray="{fmt(s)} {fmt(p - s)}"' if p - s > 0.01 else ""
    return f'<path class="{cls}" stroke-width="{fmt(s)}"{dash} d="{"".join(d)}"{extra}/>'


def live_dot(x, y, r=3):
    q = f'x="{fmt(x - r)}" y="{fmt(y - r)}" width="{fmt(2 * r)}" height="{fmt(2 * r)}"'
    return f'<rect class="a pu" {q}/><rect class="a" {q}/>'


def tri(x, y, right=True, cls="i"):
    return f'<path class="{cls}" d="M{fmt(x)} {fmt(y)}l{-6 if right else 6} -3.5v7z"/>'


def ticks(x, y, w, h, n=7):
    """Crop marks at the four corners of a plate."""
    return (f'<path class="s" stroke-width="1" stroke-opacity=".5" d="M{fmt(x)} {fmt(y + n)}V{fmt(y)}h{n}M{fmt(x + w - n)} {fmt(y)}h{n}v{n}'
            f'M{fmt(x + w)} {fmt(y + h - n)}v{n}h{-n}M{fmt(x + n)} {fmt(y + h)}h{-n}v{-n}"/>')


OTHER = {"dark": "ol", "light": "od"}


def themed(svg_text, th):
    """A section in one theme: the other theme's own dot groups dropped, the inks filled in."""
    return re.sub(rf'<g class="{OTHER[th]}">.*?</g>', "", svg_text, flags=re.S).replace("__THEME__", THEMES[th])
