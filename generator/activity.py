"""The last 12 months: a year of daily GitHub contributions as halftone terrain, with today marked on its own line.
build.py draws it with every other section. Run on its own it redraws just this one, which is what the profile
repository's scheduled job does:

    python activity.py <contribution calendar .json> <assets folder>
"""
import datetime, json, pathlib, sys
import numpy as np
import art
from kit import MARCH, PULSE, PW, RAIL, THEMES, W, K, T, dots, fmt, hl, live_dot, svg, themed

SWEEP_BANDS, SWEEP_STEP, SWEEP_FILL = 16, 0.2, 0.6   # how many strips the band of light is cut into, the delay between them, how much it fills in
SWEEP = "@keyframes sw{0%,22%,100%{opacity:0}11%{opacity:1}}.sw{opacity:0;animation:sw 6.4s linear infinite}"


def log_data(path):
    """The contribution calendar as GitHub's GraphQL API returns it, asked as `viewer` or as `user(login:)`."""
    data = json.loads(pathlib.Path(path).read_text())["data"]
    cal = (data.get("viewer") or data["user"])["contributionsCollection"]["contributionCalendar"]
    weeks = [w["contributionDays"] for w in cal["weeks"] if w["contributionDays"]]
    wk = [sum(d["contributionCount"] for d in w) for w in weeks]
    best = cur = 0
    for d in (d for w in weeks for d in w):
        cur = cur + 1 if d["contributionCount"] else 0
        best = max(best, cur)
    months, last = [], None
    for i, w in enumerate(weeks):
        first = datetime.date.fromisoformat(w[0]["date"])
        if first.strftime("%b") != last and first.day <= 7:
            months.append((i, first.strftime("%b")))
            last = first.strftime("%b")
    # The newest week is usually part-way through. A weekday that has not come yet has no day in it: its line stops a
    # week short (`stop`), and the gap is filled with its last real day only so the smoothing has something to lean on.
    today = len(weeks[-1]) - 1
    C = [[(w[d] if d < len(w) else weeks[i - 1][d])["contributionCount"] for i, w in enumerate(weeks)] for d in range(7)]
    stop = [len(weeks) if d <= today else len(weeks) - 1 for d in range(7)]
    return dict(total=cal["totalContributions"], wk=wk, best=best, months=months, C=C, stop=stop, today=today,
                logged=datetime.date.today().strftime("%-d %b %Y"))


def readout(D, short=False):
    gap = 10 if short else 16
    return (f'<tspan class="l">TOTAL </tspan><tspan font-weight="600">{D["total"]:,}</tspan><tspan class="l" dx="{gap}">PEAK </tspan>'
            f'<tspan font-weight="600">{max(D["wk"])}/WK</tspan><tspan class="l" dx="{gap}">{"STREAK" if short else "BEST STREAK"} </tspan>'
            f'<tspan font-weight="600">{D["best"]} {"D" if short else "DAYS"}</tspan>')


def land(o, D, x, y, wc, hc, **kw):
    """The terrain, with NOW on it: today's own point, at the end of today's weekday line, tied to its label on the
    month axis by a dotted drop. Returns the x of any week along the front line, the axis's y, and NOW's x."""
    ink, yb, nx, ends, line, slope = art.terrain(D["C"], wc, hc, stop=D["stop"], **kw)
    o.append(dots(ink, x, y))  # the chart itself: whole on the very first frame, and it never changes
    # A band of light crosses the mountains from the oldest month to today, then rests. It is made of extra dots that
    # fill in the slopes where the band is, so the slopes brighten as it passes; the weekday lines, which carry the
    # data, are untouched. The extra dots are hidden at rest and are the same on every run.
    fill = slope & ~ink & (np.random.default_rng(7).random(ink.shape) < SWEEP_FILL)
    xx = np.arange(ink.shape[1])[None, :]
    edges = np.linspace(0, ink.shape[1], SWEEP_BANDS + 1)
    for k in range(SWEEP_BANDS):
        band = fill & (xx >= edges[k]) & (xx < edges[k + 1])
        if band.any():
            o.append(dots(band, x, y, cls="px sw", extra=f' style="animation-delay:{k * SWEEP_STEP:.2f}s"'))
    ex, ey = ends[D["today"]]
    mx, my, ay = x + ex + 4, y + ey, y + yb + 20
    if ay - 11 - (my + 6) > 4:
        # drawn from the label up to the point, so its dots climb toward today
        o.append(f'<path class="pa mr" stroke-width="1" stroke-dasharray="1 3" d="M{fmt(mx)} {fmt(ay - 11)}V{fmt(my + 6)}"/>')
    o += [live_dot(mx, my, 2.5), T(mx + 4, ay, "NOW", 11, 600, "m a", "end", .9)]
    wx = lambda i: x + 1 + i / (len(D["wk"]) - 1) * (nx - 1)
    return wx, y + yb, mx


LOG_LABEL = lambda D: (f"The last 12 months on GitHub: {D['total']} contributions, peak week {max(D['wk'])}, longest streak {D['best']} days. "
                       f"Drawn as terrain: weeks left to right, one ridge line per weekday, with today marked on its own line. Logged {D['logged']}.")


def monitor(path):
    D = log_data(path)
    o = [hl(0, .5, W), T(0, 44, "The last", 22, 600, ls=-.2), T(0, 70, "12 months", 22, 600, ls=-.2),
         T(RAIL, 42, readout(D), 11, 500, "m", None, .9)]
    wx, yb, now = land(o, D, RAIL, 52, W - RAIL - 12, 124, depth=44, skew=64, hs=74)
    o += [K(wx(i), yb + 20, m) for i, m in D["months"] if wx(i) + 30 < now - 30]
    return svg(W, yb + 30, "".join(o), LOG_LABEL(D), PULSE + MARCH + SWEEP, lift=6)


def monitor_phone(path):
    D = log_data(path)
    o = [hl(0, .5, PW), T(0, 40, "The last 12 months", 21, 600, ls=-.2), T(0, 66, readout(D, True), 11, 500, "m", None, .7)]
    wx, yb, now = land(o, D, 0, 78, PW - 12, 116, depth=36, skew=36, hs=70, smooth=4)
    o += [K(wx(i), yb + 20, m) for j, (i, m) in enumerate(D["months"]) if j % 2 == 0 and wx(i) + 30 < now - 30]
    return svg(PW, yb + 32, "".join(o), LOG_LABEL(D), PULSE + MARCH + SWEEP)


def write(path, assets):
    """The section's four files (desktop and phone, dark and light ink) into `assets`. Returns their names."""
    assets = pathlib.Path(assets)
    assets.mkdir(parents=True, exist_ok=True)
    names = []
    for name, part in (("log", monitor(path)), ("log-phone", monitor_phone(path))):
        for th in THEMES:
            (assets / f"{name}-{th}.svg").write_text(themed(part, th))
            names.append(f"{name}-{th}.svg")
    return names


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print("redrawn:", ", ".join(write(sys.argv[1], sys.argv[2])))
