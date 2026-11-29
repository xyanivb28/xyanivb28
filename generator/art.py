"""1-bit art for the Bitmap copy, drawn from scratch in code and Atkinson-dithered.
Every picture here is original: lit height fields and plain geometry, no outside image.
Each function returns a bool array (True = ink) on a square cell grid.
"""
import math
import numpy as np


def atkinson(lum):
    a = [list(map(float, r)) for r in np.clip(lum, 0, 1)]
    H, W = len(a), len(a[0])
    out = np.zeros((H, W), bool)
    for y in range(H):
        row = a[y]
        r1 = a[y + 1] if y + 1 < H else None
        r2 = a[y + 2] if y + 2 < H else None
        for x in range(W):
            old = row[x]
            new = 1.0 if old >= 0.5 else 0.0
            if new:
                out[y, x] = True
            e = (old - new) / 8.0
            if e:
                if x + 1 < W: row[x + 1] += e
                if x + 2 < W: row[x + 2] += e
                if r1 is not None:
                    if x > 0: r1[x - 1] += e
                    r1[x] += e
                    if x + 1 < W: r1[x + 1] += e
                if r2 is not None: r2[x] += e
    return out


BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0 + 1 / 32


def bayer(lum):
    H, W = lum.shape
    t = np.tile(BAYER4, (H // 4 + 1, W // 4 + 1))[:H, :W]
    return lum > t


def blur(a, r, n=2):
    a = a.astype(np.float64)
    for _ in range(n):
        c = np.cumsum(np.pad(a, ((r + 1, r), (0, 0)), mode="edge"), axis=0)
        a = (c[2 * r + 1:] - c[:-2 * r - 1]) / (2 * r + 1)
        c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r)), mode="edge"), axis=1)
        a = (c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) / (2 * r + 1)
    return a


def plume(W, H, nozzle, ctrl, base, r0, r1, seed=3, spread=2.4, lumps=1.0, power=2.0, u=1.0):
    """A rocket's smoke column as a lit height field built from overlapping domes.
    Coordinates in cells. Returns (ink, axis points, luminance)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    ts = np.linspace(0, 1, 260)
    P0, P1, P2 = (np.array(p, float) for p in (nozzle, ctrl, base))
    pts = ((1 - ts) ** 2)[:, None] * P0 + (2 * (1 - ts) * ts)[:, None] * P1 + (ts ** 2)[:, None] * P2
    rad = r0 + (r1 - r0) * ts ** power
    Z = np.full((H, W), -1e6)

    def dome(cx, cy, R, zc):
        x0, x1 = max(0, int(cx - R)), min(W, int(cx + R) + 2)
        y0, y1 = max(0, int(cy - R)), min(H, int(cy + R) + 2)
        if x0 >= x1 or y0 >= y1:
            return
        dx = xx[y0:y1, x0:x1] - cx
        dy = yy[y0:y1, x0:x1] - cy
        d2 = dx * dx + dy * dy
        z = zc + np.sqrt(np.maximum(R * R - d2, 0))
        zv = Z[y0:y1, x0:x1]
        upd = (d2 < R * R) & (z > zv)
        zv[upd] = z[upd]

    def at(cx, cy):
        ix, iy = int(round(cx)), int(round(cy))
        if 0 <= ix < W and 0 <= iy < H and Z[iy, ix] > -1e5:
            return Z[iy, ix]
        return None

    def pick(tmin, bias):
        t = tmin + (1 - tmin) * rng.random() ** bias
        i = min(len(ts) - 1, int(t * (len(ts) - 1)))
        return pts[i], rad[i]

    for i in range(0, len(ts), 2):  # the column itself, so the trail never breaks
        dome(pts[i][0], pts[i][1], rad[i] * 0.78, 0)
    for _ in range(int(90 * lumps)):  # big billows, more of them low down
        p, r = pick(0.12, 0.6)
        a, off = rng.random() * 6.283, r * 0.62 * math.sqrt(rng.random())
        R = r * rng.uniform(0.42, 0.78)
        dome(p[0] + math.cos(a) * off, p[1] + math.sin(a) * off, R, rng.uniform(-0.25, 0.2) * R)
    for _ in range(int(40 * lumps)):  # the cloud bank along the ground
        R = r1 * rng.uniform(0.2, 0.5)
        lo, hi = spread if isinstance(spread, tuple) else (-spread, spread)
        dome(P2[0] + r1 * rng.uniform(lo, hi), H + R * rng.uniform(0.0, 0.5), R, rng.uniform(-0.3, 0.1) * R)
    for count, lo, hi, k, sink in ((int(380 * lumps), 0.16, 0.34, 1.5 * u, 0.55), (int(900 * lumps), 0.06, 0.13, 1.0 * u, 0.5),
                                   (int(1600 * lumps * (u - 1)), 0.028, 0.06, 0.8 * u, 0.5)):
        for _ in range(count):  # smaller domes sit on whatever is already there
            p, r = pick(0.04, 0.7)
            a, off = rng.random() * 6.283, r * 1.02 * math.sqrt(rng.random())
            cx, cy = p[0] + math.cos(a) * off, p[1] + math.sin(a) * off
            R = r * rng.uniform(lo, hi) + k
            zc = at(cx, cy)
            dome(cx, cy, R, (zc if zc is not None else -0.1 * R) - sink * R)
    for _ in range(int(420 * lumps)):
        cx, cy = rng.uniform(0, W), rng.uniform(H - r1 * 0.8, H)
        zc = at(cx, cy)
        if zc is not None:
            R = rng.uniform(1.6, 6.0) * u
            dome(cx, cy, R, zc - 0.5 * R)

    M = Z > -1e5
    Zs = blur(np.where(M, Z, 0), int(u), 1)
    gy, gx = np.gradient(Zs)
    nl = np.sqrt(gx * gx + gy * gy + 1)
    N = np.dstack([-gx / nl, -gy / nl, 1 / nl])
    Ld = np.array([0.42, -0.78, 0.46])
    Ld /= np.linalg.norm(Ld)
    diff = np.clip((N * Ld).sum(-1), 0, 1)
    F = np.array([pts[14][0], pts[14][1], 12.0 * u])
    vx, vy, vz = F[0] - xx, F[1] - yy, F[2] - Zs
    d = np.sqrt(vx * vx + vy * vy + vz * vz) + 1e-6
    pl = np.clip((N[..., 0] * vx + N[..., 1] * vy + N[..., 2] * vz) / d, 0, 1) / (1 + (d / (0.7 * r1)) ** 2)
    ao = np.clip(1 + (Zs - blur(Zs, int(4 * u))) / (4.0 * u), 0.35, 1.25)
    fall = 1 - 0.55 * np.clip((yy - P0[1]) / max(1, H - P0[1]), 0, 1) ** 1.3
    lum = np.where(M, (0.13 + 0.9 * diff ** 1.1 * fall + 1.5 * pl) * ao, 0)
    B = blur(M.astype(float), int(4 * u))  # loose particles round the edge
    lum += np.where(M, 0, 0.55 * B ** 1.5)
    nfl = int(0.3 * len(ts))  # the flame: a white streak under the nozzle that widens into the smoke
    for i in range(nfl):
        t = i / nfl
        w = (0.8 + 3.4 * t) * u
        dd = np.hypot(xx - pts[i][0], yy - pts[i][1])
        lum = np.maximum(lum, np.clip(1.5 - dd / w, 0, 1.3) * (1 - 0.6 * t))
    lum += 0.45 * np.exp(-np.hypot(xx - pts[3][0], yy - pts[3][1]) / (5.0 * u))
    lum = np.clip(lum, 0, 1) ** 0.9
    lum += rng.normal(0, 0.02, lum.shape) * (lum > 0.03)
    return atkinson(lum), pts, lum, M


LIGHT = np.array([-0.45, -0.62, 0.64]) / np.linalg.norm([-0.45, -0.62, 0.64])


def prim(kind, n=28):
    """Shaded primitives for the diagrams, n x n cells, ordered dither."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    c = (n - 1) / 2
    t = max(1.0, n / 36)
    lum = np.zeros((n, n))
    if kind == "sphere":
        R = n * 0.46
        dx, dy = (xx - c) / R, (yy - c) / R
        r2 = dx * dx + dy * dy
        nz = np.sqrt(np.clip(1 - r2, 0, 1))
        lum = np.where(r2 < 1, np.clip(dx * LIGHT[0] + dy * LIGHT[1] + nz * LIGHT[2], 0, 1) ** 1.5, 0)
        lum = np.where(lum < 0.07, 0, lum)
        lum = np.maximum(lum, np.where((r2 < 1) & (r2 > (1 - 1.4 * t / R) ** 2), 0.3, 0))
    elif kind == "cylinder":
        rx, ry = n * 0.44, n * 0.14
        top, bot = n * 0.2, n * 0.8
        nx = (xx - c) / rx
        nz = np.sqrt(np.clip(1 - nx * nx, 0, 1))
        curve = ry * nz
        side = (np.abs(nx) < 1) & (yy >= top) & (yy <= bot + curve)
        lum = np.where(side, 0.1 + 0.55 * np.clip(-0.8 * nx + 0.45 * nz, 0, 1), 0)
        for g in (0.36, 0.68):  # the grooves between the disks
            lum = np.where(side & (np.abs(yy - (top + (bot - top) * g + curve)) < 0.6 * t), 0, lum)
        cap = nx ** 2 + ((yy - top) / ry) ** 2 < 1
        lum = np.where(side & ~cap & (yy < top + curve + 1.0 * t), 0.0, lum)
        lum = np.where(cap, 1.0, lum)
    elif kind == "cube":
        s = n * 0.44
        h = s * 0.5
        e = n * 0.46
        topc = n * 0.07 + h
        u, v = (xx - c) / s, (yy - topc) / h
        top = np.abs(u) + np.abs(v) < 1
        low = topc + h * (1 - np.abs(u))
        body = (np.abs(u) < 1) & (yy >= low) & (yy <= low + e)
        lum = np.where(top, 1.0, lum)
        lum = np.where(body & (u < 0), 0.5, lum)
        lum = np.where(body & (u >= 0), 0.2, lum)
        lum = np.where(body & (np.abs(yy - low) < 0.6 * t), 0.0, lum)
        lum = np.where(body & (np.abs(xx - c) < 0.5 * t), 0.0, lum)
    elif kind == "stack":
        s, h, e = n * 0.47, n * 0.2, n * 0.11
        for k in range(3):  # bottom slab first
            topc = n * 0.68 - k * n * 0.2
            u, v = (xx - c) / s, (yy - topc) / h
            top = np.abs(u) + np.abs(v) < 1
            low = topc + h * (1 - np.abs(u))
            body = (np.abs(u) < 1) & (yy >= low) & (yy <= low + e)
            sil = top | body
            for d in range(1, int(round(t)) + 1):
                sil = sil | np.roll(top | body, d, 0) | np.roll(top | body, -d, 0)
            lum = np.where(sil, 0, lum)
            lum = np.where(top, 1.0, lum)
            lum = np.where(body & (u < 0), 0.5, lum)
            lum = np.where(body & (u >= 0), 0.2, lum)
            lum = np.where(body & (np.abs(yy - low) < 0.6 * t), 0.0, lum)
    elif kind == "screen":
        x0, x1, y0, y1 = n * 0.04, n * 0.96, n * 0.14, n * 0.86
        inside = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        lum = np.where(inside, 0.2, 0)
        bar = inside & (yy < y0 + n * 0.14)
        lum = np.where(bar, 1.0, lum)
        lum = np.where(inside & ((xx < x0 + t) | (xx > x1 - t) | (yy > y1 - t)), 1.0, lum)
        for k in range(3):  # the window's three buttons
            lum = np.where(bar & (np.abs(xx - (x0 + (2.5 + 2.4 * k) * t)) < 0.6 * t) & (np.abs(yy - (y0 + n * 0.07)) < 0.6 * t), 0, lum)
        for k, wd in enumerate((0.55, 0.38, 0.62, 0.3)):  # lines of content
            ly = y0 + n * (0.26 + 0.11 * k)
            lum = np.where(inside & (np.abs(yy - ly) < 0.6 * t) & (xx > x0 + 3 * t) & (xx < x0 + 3 * t + (x1 - x0 - 6 * t) * wd), 1.0, lum)
    return bayer(lum)


def screenshot(path, box, W, H, fade=0):
    """A real screen capture as 1-bit. Dark things take ink; coloured marks keep a tone of their own, so
    falling candles print solid and rising ones as a half tone. The same ink reads right in both themes."""
    from PIL import Image, ImageFilter
    im = Image.open(path).convert("RGB").crop(box)
    im = im.resize((W, round(W * im.height / im.width)), Image.LANCZOS).filter(ImageFilter.UnsharpMask(1.2, 170, 2))
    a = np.asarray(im, float) / 255
    luma = a @ np.array([0.299, 0.587, 0.114])
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    d = np.clip((1 - luma - 0.06) * 1.6, 0, 1) ** 0.85
    d = np.maximum(d, np.where(sat > 0.45, np.where(a[..., 0] > a[..., 1], 0.97, 0.5), 0))[:H]
    if fade:
        d[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return atkinson(d)


def _noise(H, W, cell, rng):
    g = rng.random((H // cell + 3, W // cell + 3))
    ys, xs = np.arange(H) / cell, np.arange(W) / cell
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    return (g[y0][:, x0] * (1 - fx) * (1 - fy) + g[y0][:, x0 + 1] * fx * (1 - fy)
            + g[y0 + 1][:, x0] * (1 - fx) * fy + g[y0 + 1][:, x0 + 1] * fx * fy)


def idea(kind, W, H, seed=2):
    """One small diagram per working principle."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    out = np.zeros((H, W), bool)
    if kind == "end":  # database, service, screen: one line through all three
        n = H - 6
        xs = [2, (W - n) // 2, W - n - 2]
        for x, k in zip(xs, ("cylinder", "cube", "screen")):
            out[3:3 + n, x:x + n] = prim(k, n)
        y = H // 2
        for a, b in ((xs[0] + n + 5, xs[1] - 5), (xs[1] + n + 5, xs[2] - 5)):
            out[y:y + 2, a:b - 5] = True
            for dx in range(8):
                hh = int(round(dx * 0.6))
                out[y - hh:y + 2 + hh, b - dx] = True
    elif kind == "steady":  # a level line through rising noise
        nz = 0.6 * _noise(H, W, 9, rng) + 0.4 * _noise(H, W, 4, rng)
        env = (0.2 + 0.8 * xx / W) * np.clip(np.abs(yy - H / 2) / (H / 2), 0, 1) ** 0.5
        out = atkinson(np.clip((nz - 0.25) * 1.8 * env, 0, 0.9))
        mid = H // 2
        out[mid - 5:mid + 6, :] = False
        out[mid - 1:mid + 1, 2:W - 8] = True
        out[mid - 3:mid + 3, W - 8:W - 2] = True
    elif kind == "learn":  # a steep curve with the ground it covers
        f = lambda x: (H - 5) - (H - 14) / (1 + np.exp(-(x / (W - 1) - 0.42) * 11))
        yc = f(xx)
        depth = np.clip((yy - yc) / np.maximum(H - yc, 1), 0, 1)
        out = atkinson(np.where(yy > yc + 3, 0.68 * (1 - depth) ** 1.2, 0))
        slope = np.gradient(f(np.arange(W, dtype=float)))[None, :]
        out |= np.abs(yy - yc) < 1.1 * np.sqrt(1 + slope * slope)
        out[H - 2, ::3] = True
        ex, ey = W - 7, int(f(W - 4))
        out[max(0, ey - 3):ey + 3, ex:ex + 6] = True
    return out


def hops(W, H, xs, done, base, part=0.0, head=8):
    """The path as hops between stops: an arc for every leg already travelled, each over a dithered glow, on a dotted ground line.
    `part` is how far along the next leg the traveller is (0 to 1): that much of its arc is drawn too, its glow thinning toward them.
    Returns (ink, the arc of any leg as a function of x)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    top = base - head  # how high a hop rises; `head` cells stay free above it

    def arc(i):
        a, b = xs[i], xs[i + 1]
        return lambda x: base - top * 4 * np.clip((np.asarray(x, float) - a) / (b - a), 0, 1) * (1 - np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))

    tone = np.zeros((H, W))
    line = np.zeros((H, W), bool)
    for i in range(done + (1 if part > 0 else 0)):
        a, b = xs[i], xs[i + 1]
        end = b if i < done else a + part * (b - a)
        yc = arc(i)(xx)
        inside = (xx >= a) & (xx <= end)
        depth = np.clip((yy - yc) / np.maximum(base - yc, 1), 0, 1)
        thin = 1.0 if i < done else np.clip((end - xx) / (0.75 * (end - a)), 0, 1)
        tone = np.where(inside & (yy > yc + 3) & (yy < base - 1), 0.62 * (1 - depth) ** 1.3 * thin, tone)
        slope = np.gradient(arc(i)(np.arange(W, dtype=float)))[None, :]
        line |= inside & (np.abs(yy - yc) < 1.1 * np.sqrt(1 + slope * slope))
    out = atkinson(tone) | line
    out[int(base) + 1, ::3] = True
    return out, arc


def terrain(C, wc, hc, depth=44, skew=64, hs=74, sub=2, smooth=6, stop=None):
    """A year of daily counts as an oblique height field: weeks run left to right, weekdays front to back.
    C is (7, weeks). Each weekday is a drawn ridge line, with a lighter dotted line between each pair; the body
    carries a dithered tone, heavier on slopes that face the light.
    `stop` is how many weeks each weekday really has (the newest week is usually part-way through): a weekday's line
    ends at its own last day, so the lines of days still to come stop one week short.
    Returns (ink, y of the front line, columns on the front line, where each weekday's line ends, the drawn lines alone, every cell of a slope)."""
    C = np.asarray(C, float)
    R, n = C.shape
    J = (R - 1) * sub + 1
    nx = wc - skew - 2
    xi = np.linspace(0, n - 1, nx)
    Cx = np.stack([np.interp(xi, np.arange(n), C[r]) for r in range(R)])
    ker = np.ones(2 * smooth + 1) / (2 * smooth + 1)
    Cx = np.stack([np.convolve(np.pad(r, smooth, mode="edge"), ker, "valid") for r in Cx])
    Cp = np.pad(Cx, ((1, 1), (0, 0)), mode="edge")
    Cx = 0.25 * Cp[:-2] + 0.5 * Cp[1:-1] + 0.25 * Cp[2:]  # neighbouring weekdays lean on each other, so ridges hold together
    ji = np.linspace(0, R - 1, J)
    last = np.full(R, nx - 1.0) if stop is None else (np.asarray(stop, float) - 1) / (n - 1) * (nx - 1)
    last = np.round(np.interp(ji, np.arange(R), last)).astype(int)  # the rows between two weekdays end between them
    Hf = np.stack([np.interp(ji, np.arange(R), Cx[:, i]) for i in range(nx)], axis=1)
    Hf = Hf / Hf.max() * hs
    gz, gx = np.gradient(Hf)
    lit = np.maximum(np.clip(1.1 * gx - 0.3 * gz, 0, 0.74), np.where(Hf > hs * 0.08, 0.16, 0))
    lum = np.zeros((hc, wc))
    line = np.zeros((hc, wc), bool)
    ends = []
    for j in range(J):  # back to front, so nearer rows cover farther ones
        k = (J - 1 - j) / (J - 1)
        ox, base = 1 + k * skew, hc - 3 - k * depth
        day = j % sub == 0
        prev = None
        for i in range(last[j] + 1):
            x = int(round(ox + i))
            y0, y1 = max(1, int(round(base - Hf[j, i]))), int(round(base))
            lum[y0:y1 + 1, x] = lit[j, i]
            line[y0 - 1:y1 + 1, x] = False
            a, b = (y0, y0) if prev is None else (min(y0, prev), max(y0, prev))
            flat = a == b and Hf[j, i] < hs * 0.05
            if day and (not flat or (x + j) % 4 == 0):
                line[a - 1:b + 1, x] = True
            elif not day and not flat and (x + j) % 2 == 0:
                line[a:b + 1, x] = True
            prev = y0
        if day:
            ends.append((x, prev))
    return atkinson(lum) | line, hc - 3, nx, ends, line, lum > 0


BASE_TONE = 0.19


def layers(W, H, cx, cys, s, h, e, kinds, guides=True):
    """The stack for Tools I use: one plate per layer (top plate first in `cys`), seen from above its front corner.
    Each plate is a rhombus top (half-width s, half-height h) with thickness e, and its top face carries a small
    picture of what the layer is. Dotted guides join the side corners of neighbouring plates, as in an exploded view."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    lum = np.zeros((H, W))
    hard = np.zeros((H, W), bool)  # cells drawn solid, outside the dither
    if guides:
        for a, b in zip(cys, cys[1:]):
            for gx in (cx - s, cx + s):
                for y in range(int(a + e + 4), int(b - 2), 3):
                    hard[y, int(round(gx))] = True
    k_edge = s * h / math.hypot(s, h)  # turns the rhombus's own distance into cells
    for cy, kind in reversed(list(zip(cys, kinds))):  # the bottom plate first, so the ones above cover it
        u, v = (xx - cx) / s, (yy - cy) / h
        r = np.abs(u) + np.abs(v)
        top = r <= 1
        low = cy + h * (1 - np.abs(u))
        body = (np.abs(u) <= 1) & (yy > low) & (yy <= low + e)
        sil = top | body
        halo = sil | np.roll(sil, -1, 0) | np.roll(sil, -2, 0) | np.roll(sil, -3, 0)
        lum[halo] = 0
        hard[halo] = False
        p, q = (u + v) / 2, (u - v) / 2  # the top face as a square: p runs back-left to front-right, q front-left to back-right
        t = np.full((H, W), BASE_TONE)  # a sparse dot ground; the layer's sign is drawn solid on it
        m = np.zeros((H, W), bool)
        if kind == "screen":  # a window: title bar along the back edge with its three buttons, lines of content
            m = q > 0.27
            for k in range(3):
                m &= ~((np.abs(q - 0.385) < 0.045) & (np.abs(p - (-0.39 + 0.1 * k)) < 0.028))
            for k, wd in enumerate((0.7, 0.45, 0.6)):
                m |= (np.abs(q - (0.11 - 0.19 * k)) < 0.036) & (p > -0.4) & (p < -0.4 + 0.8 * wd)
        elif kind == "cube":  # services: a grid of blocks
            P, Q = (p + 0.5) * 3 % 1, (q + 0.5) * 3 % 1
            m = (P > 0.2) & (P < 0.8) & (Q > 0.2) & (Q < 0.8)
        elif kind == "cylinder":  # records: a header and the rows under it
            Q = (q + 0.5) * 5
            m = ((Q % 1 > 0.34) & (Q % 1 < 0.66) & (np.abs(p) < 0.4) & (Q < 4)) | ((Q > 4.15) & (Q < 4.8) & (np.abs(p) < 0.4))
        elif kind == "sphere":  # delivery: rings out from the centre, a pad to launch from
            m = (((r * 3.3) % 1 > 0.72) & (r < 0.92)) | (r < 0.11)
        lum = np.where(top, t, lum)
        hard |= top & m
        hard |= top & ((1 - r) * k_edge < 1.0)
        lum = np.where(body & (u < 0), 0.5, lum)
        lum = np.where(body & (u >= 0), 0.19, lum)
        lum = np.where(body & (yy - low <= 1.0), 0.0, lum)
        lum = np.where(body & (np.abs(xx - cx) < 0.6), 0.0, lum)
        hard &= ~(body & (yy - low <= 1.0))
        hard |= body & (yy > low + e - 1.0) & (np.abs(xx - cx) >= 0.6)
    return (bayer(lum) & ~hard) | hard


def _seg(yy, xx, x0, y0, x1, y1, t=1.0):
    """Cells within t/2 of the segment (x0, y0)-(x1, y1)."""
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy or 1.0
    k = np.clip(((xx - x0) * dx + (yy - y0) * dy) / L2, 0, 1)
    return np.hypot(xx - (x0 + k * dx), yy - (y0 + k * dy)) <= t / 2


def decision(kind, W, H):
    """One small diagram per real working decision (the fact-based How I work)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    lum = np.zeros((H, W))
    hard = np.zeros((H, W), bool)
    clear = np.zeros((H, W), bool)  # tone removed under the line work
    cut = np.zeros((H, W), bool)    # cells forced empty, on top of everything
    mid = H // 2
    box = lambda x0, y0, x1, y1: (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    frame = lambda x0, y0, x1, y1, t=1: box(x0, y0, x1, y1) & ~box(x0 + t, y0 + t, x1 - t, y1 - t)
    if kind == "mock":  # a wireframe on the left, the built screen on the right
        w = min((W - 44) // 2, int((H - 6) * 1.5))
        y0, y1 = 3, H - 4
        bar = max(7, (y1 - y0) // 7)
        lx, rx = 2, W - w - 2
        pad = 6
        # the wireframe: outline only, a crossed placeholder, dotted lines of text
        hard |= frame(lx, y0, lx + w, y1) | (box(lx, y0 + bar, lx + w, y0 + bar))
        px0, py0, px1, py1 = lx + pad, y0 + bar + pad, lx + int(w * 0.44), y1 - pad
        hard |= frame(px0, py0, px1, py1) | (box(px0, py0, px1, py1) & (_seg(yy, xx, px0, py0, px1, py1) | _seg(yy, xx, px0, py1, px1, py0)))
        tx0 = px1 + pad
        for k, wd in enumerate((1.0, 0.7, 0.85, 0.5)):
            ly = py0 + 2 + k * max(6, (py1 - py0 - 4) // 3)
            if ly <= py1:
                hard |= box(tx0, ly, tx0 + (lx + w - pad - tx0) * wd, ly) & (xx % 3 < 1.5)
        # the built screen: solid bar with its buttons, a toned picture, solid text
        lum = np.where(box(rx, y0, rx + w, y1), 0.19, lum)
        hard |= frame(rx, y0, rx + w, y1) | box(rx, y0, rx + w, y0 + bar)
        for k in range(3):
            cut |= box(rx + 4 + k * 5, y0 + bar // 2 - 1, rx + 5 + k * 5, y0 + bar // 2)
        qx0, qx1 = rx + pad, rx + int(w * 0.44)
        lum = np.where(box(qx0, py0, qx1, py1), 0.2 + 0.7 * np.clip((yy - py0) / max(py1 - py0, 1) * 0.6 + (xx - qx0) / max(qx1 - qx0, 1) * 0.5, 0, 1), lum)
        hard |= frame(qx0, py0, qx1, py1)
        ux0 = qx1 + pad
        for k, wd in enumerate((1.0, 0.7, 0.85, 0.5)):
            ly = py0 + 2 + k * max(6, (py1 - py0 - 4) // 3)
            if ly <= py1:
                hard |= box(ux0, ly - 1, ux0 + (rx + w - pad - ux0) * wd, ly)
        # the arrow between them
        a, b = lx + w + 8, rx - 8
        hard |= box(a, mid - 1, b - 6, mid)
        hard |= (xx <= b) & (xx >= b - 7) & (np.abs(yy - mid + 0.5) <= (b - xx) * 0.62 + 0.5)
    elif kind == "checks":  # a change passes four checks before it merges; the ground firms up after each one
        n, g = 4, 15
        xs = [int(W * (0.16 + 0.2 * i)) for i in range(n)]
        end = W - 9
        h2 = g // 2
        band = np.abs(yy - mid + 0.5) <= H * 0.3
        stage = sum((xx > x).astype(float) for x in xs)
        lum = np.where(band & (xx >= 3) & (xx <= end), 0.07 + 0.15 * stage, lum)
        clear |= np.abs(yy - mid + 0.5) <= 4
        hard |= box(3, mid - 1, xs[0], mid) & (xx % 4 < 2)            # unchecked: a dashed line
        hard |= box(xs[0], mid - 1, end, mid)                         # checked: a solid one
        for x in xs:
            clear |= box(x - h2 - 3, mid - h2 - 3, x + h2 + 2, mid + h2 + 2)
            hard |= box(x - h2, mid - h2, x + h2 - 1, mid + h2 - 1)
            tick = _seg(yy, xx, x - 4, mid, x - 1.5, mid + 2.6, 2.0) | _seg(yy, xx, x - 1.5, mid + 2.6, x + 3.5, mid - 3.4, 2.0)
            cut |= tick & box(x - h2 + 1, mid - h2 + 1, x + h2 - 2, mid + h2 - 2)
        clear |= np.abs(xx - end) + np.abs(yy - mid + 0.5) <= 9
        hard |= np.abs(xx - end) + np.abs(yy - mid + 0.5) <= 6         # merged
    elif kind == "gate":  # every feature's call bends into one gate, and one line goes on to the model
        n = min(H - 8, 48)
        sx = W - n - 2
        gx = int(W * 0.5)
        ys = np.linspace(7, H - 8, 5)
        for y in ys:
            hard |= _seg(yy, xx, 3, y, W * 0.2, y, 1.6) | _seg(yy, xx, W * 0.2, y, gx - 9, mid - 0.5 + (y - mid) * 0.12, 1.6)
            hard |= box(3, y - 2, 7, y + 2)
        gate = box(gx - 6, 5, gx + 6, H - 6)
        lum = np.where(gate, 0.5, lum)
        hard &= ~box(gx - 9, 0, gx + 9, H)
        hard |= frame(gx - 6, 5, gx + 6, H - 6)
        cut |= box(gx - 5, mid - 5, gx + 5, mid + 4)                  # the one opening
        hard |= box(gx - 9, mid - 1, sx - 4, mid)
        for k in range(1, 4):                                         # the meter: ticks on the line out
            hard |= box(gx + 6 + k * (sx - gx - 12) // 4, mid - 4, gx + 6 + k * (sx - gx - 12) // 4, mid + 3)
        lum[3:3 + n, sx:sx + n] = 0
        ball = prim("sphere", n)
        out = (bayer(lum) & ~hard) | hard
        out &= ~cut
        out |= box(gx - 9, mid - 1, gx + 9, mid)
        out[(H - n) // 2:(H - n) // 2 + n, sx:sx + n] = ball
        return out
    return ((bayer(lum) & ~clear) | hard) & ~cut
