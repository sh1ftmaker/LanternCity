"""Straight street section for the city layout: building line to building line, x in [-length/2, +length/2].
The paving itself is NOT modelled stone by stone: the cambered carriageway, the dished sett gutters, the flag
pavements, edge courses and the kennel channel of a shared surface are continuous height-field strips (vertex
spacing 0.35-0.5 m so the baked lantern light keeps its pools) carrying the library materials with metre UVs -
carriageway courses run across the street, gutter setts and flags along it. Geometry goes where the silhouette
and the close-up need it: individually cut granite kerb stones (lofted bull-nosed profile with eased ends,
seeded length / misalignment / settlement, recessed mortar joints), cast-iron gully grates, manhole and
coal-hole covers, a sunk flag and a cement repair cut into the flag field, wet puddles standing in settled dips
and in the gutter, and fallen leaves along the kerb foot and the walls. Optional raised crossing tables ramp the
carriageway up to pavement level at either end. A skirt closes the slab down to z = -0.35 on all four sides.
Levels: z = 0 is the pavement at the building line; the gutter line at the kerb foot is z = -kerb.
"""
from tk import *
import math
import numpy as np

META = {"name": "Street section", "class": "ground", "mount": "ground", "allow_below_ground": True,
        # ~250 tris per metre at width 10: an 80 m avenue (width 14) comes to ~22k, the widest possible
        # section (80 m x 20 m, 6 m pavements) to ~28k.
        "tri_budget": 30000,
        "focus": [0.0, 2.75, -0.08]}

PARAMS = {
    "length": {"default": 20.0, "min": 2.0, "max": 80.0, "desc": "section length along X (m); spans exactly x = -length/2 .. +length/2"},
    "width": {"default": 10.0, "min": 3.0, "max": 20.0, "desc": "building line to building line (m); spans exactly y = -width/2 .. +width/2"},
    "walk_l": {"default": 2.25, "min": 0.0, "max": 6.0, "desc": "pavement width on the +Y side incl. kerb (m, 0 = none: flush edge course)"},
    "walk_r": {"default": 2.25, "min": 0.0, "max": 6.0, "desc": "pavement width on the -Y side incl. kerb (m, 0 = none)"},
    "kerb": {"default": 0.12, "min": 0.08, "max": 0.2, "desc": "kerb upstand: the gutter line at the kerb foot lies at z = -kerb"},
    "kerb_width": {"default": 0.26, "min": 0.18, "max": 0.34, "desc": "granite kerb stone width, face to back (m)"},
    "gutter_width": {"default": 0.32, "min": 0.22, "max": 0.45, "desc": "width of the dished sett gutter in front of the kerb (m)"},
    "crown": {"default": 0.06, "min": 0.0, "max": 0.12, "desc": "camber: rise of the carriageway centre line above its edges (m)"},
    "fall": {"default": 0.015, "min": 0.0, "max": 0.03, "desc": "cross-fall of the pavements towards the kerb (1.5 % = 0.015)"},
    "channel_depth": {"default": 0.05, "min": 0.02, "max": 0.1, "desc": "shared surface (no pavements): depth of the central kennel below the walls (m)"},
    "carriage": {"default": "sett_basalt", "choices": ["sett_basalt", "cobble_granite", "flagstone_york"], "desc": "carriageway paving"},
    "pavement": {"default": "flagstone_york", "choices": ["flagstone_york", "sett_basalt", "cobble_granite"], "desc": "pavement paving"},
    "end_a": {"default": "butt", "choices": ["butt", "table"], "desc": "-X end: butt cut or raised crossing table (carriageway ramps to z = 0)"},
    "end_b": {"default": "butt", "choices": ["butt", "table"], "desc": "+X end: butt cut or raised crossing table"},
    "table_len": {"default": 2.5, "min": 1.2, "max": 4.0, "desc": "length of a crossing table incl. its ramp (m; at most 45 % of the section)"},
    "end_band": {"default": True, "desc": "0.35 m band of contrasting setts across the carriageway at each butt end"},
    "gullies": {"default": True, "desc": "cast-iron gully grates in the gutters (staggered) or in the kennel"},
    "gully_spacing": {"default": 18.0, "min": 6.0, "max": 40.0, "desc": "gully spacing along each gutter (m)"},
    "covers": {"default": 1, "min": 0, "max": 4, "desc": "number of manhole / coal-hole covers, placed from the seed"},
    "wet": {"default": 0.5, "min": 0.0, "max": 1.0, "desc": "rain: wet sheen on the setts, puddles in the gutters, dips and sunk flags"},
    "wear": {"default": 0.5, "min": 0.0, "max": 1.0, "desc": "age: wheel-polished tracks, settlement, sunk flags, kerb misalignment"},
    "moss": {"default": 0.4, "min": 0.0, "max": 1.0, "desc": "moss along the kerb foot, in flag joints by the walls"},
    "leaves": {"default": 0.4, "min": 0.0, "max": 1.0, "desc": "fallen leaves along the kerb foot, at gullies and walls"},
    "granite": {"default": "#a29f99", "desc": "kerb granite colour"},
    "cement": {"default": "#8b877f", "desc": "joint mortar / cement repair colour"},
    "leaf_tint": {"default": "#8a5a2b", "desc": "leaf colour"},
}

VARIANTS = {
    "street": {"seed": 3},
    "avenue": {"width": 14.0, "walk_l": 3.5, "walk_r": 3.5, "length": 30.0, "kerb": 0.14, "crown": 0.08,
               "covers": 2, "granite": "#a8a49c", "seed": 12},
    "lane": {"width": 6.0, "walk_l": 0.0, "walk_r": 0.0, "length": 16.0, "carriage": "cobble_granite",
             "gully_spacing": 12.0, "wear": 0.6, "leaves": 0.5, "seed": 21},
    "alley": {"width": 3.5, "walk_l": 0.0, "walk_r": 0.0, "length": 10.0, "moss": 0.95, "wet": 0.9, "wear": 0.7,
              "leaves": 0.7, "channel_depth": 0.04, "gully_spacing": 8.0, "covers": 1, "seed": 34},
    "avenue_table": {"width": 14.0, "walk_l": 3.5, "walk_r": 3.5, "length": 12.0, "kerb": 0.14, "crown": 0.08,
                     "end_b": "table", "covers": 0, "seed": 45},
    "quay_side": {"width": 9.0, "walk_l": 3.0, "walk_r": 0.0, "length": 20.0, "carriage": "cobble_granite",
                  "wet": 0.7, "moss": 0.5, "leaves": 0.25, "seed": 56},
}

WET_LIBS = ("sett_basalt", "cobble_granite", "gravel", "soil")
CELL = 0.5                      # target vertex spacing on walkable surfaces (m)
SKIRT = -0.35


# ----------------------------------------------------------------------------------------------- helpers
def _noise(seed, octaves=3):
    """Smooth pseudo noise (sum of sines) -> about -1..1: f(points (N,3), feature size m)."""
    r = np.random.RandomState(int(seed) & 0x7fffffff)
    D = r.normal(size=(octaves * 3, 3))
    D[:, 2] *= 0.3
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    PH = r.uniform(0.0, 6.283, octaves * 3)

    def f(P, scale):
        P = np.asarray(P, dtype=float).reshape(-1, 3)
        out = np.zeros(len(P))
        amp, tot = 1.0, 0.0
        for o in range(octaves):
            for k in range(3):
                i = o * 3 + k
                out += amp * np.sin((P @ D[i]) * (6.283 / scale) * (2 ** o) + PH[i])
            tot += amp * 1.8
            amp *= 0.5
        return out / tot
    return f


def _sstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=float) - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fill(breaks, step):
    """Sorted unique breaks, every gap split into equal pieces no longer than step."""
    b = sorted(set(round(float(v), 6) for v in breaks))
    out = [b[0]]
    for a, c in zip(b[:-1], b[1:]):
        if c - a < 1e-4:
            continue
        n = max(1, int(math.ceil((c - a) / step - 1e-6)))
        for k in range(1, n + 1):
            out.append(a + (c - a) * k / n)
    return np.array(out)


class _Acc:
    """Many pieces -> one mesh: per-vertex masks (grime, wear, special), UVs per vertex or projected per face."""

    def __init__(self, name, seed=0):
        self.name = name
        self.V, self.F, self.UV, self.M, self.n = [], [], [], [], 0
        self.r = np.random.RandomState((int(seed) * 7919 + len(name) * 104729) & 0x7fffffff)

    def add(self, verts, faces, M=(0.0, 0.0, 0.0), uv=None, off=None):
        V = np.asarray(verts, dtype=float).reshape(-1, 3)
        n = len(V)
        Mv = np.zeros((n, 3))
        Mv[:] = np.asarray(M, dtype=float) if np.ndim(M) == 1 else np.asarray(M, dtype=float).reshape(n, 3)
        if off is None:
            off = self.r.uniform(0.0, 4.0, 2)
        UVv = None if uv is None else np.asarray(uv, dtype=float).reshape(n, 2)
        for f in faces:
            f = tuple(int(i) for i in f)
            self.F.append(tuple(self.n + i for i in f))
            if UVv is not None:
                self.UV.append(UVv[list(f)])
                continue
            Pf = V[list(f)]
            nrm = np.zeros(3)
            for i in range(len(Pf)):
                a, b = Pf[i], Pf[(i + 1) % len(Pf)]
                nrm[0] += (a[1] - b[1]) * (a[2] + b[2])
                nrm[1] += (a[2] - b[2]) * (a[0] + b[0])
                nrm[2] += (a[0] - b[0]) * (a[1] + b[1])
            an = np.abs(nrm)
            if an[2] >= an[0] and an[2] >= an[1]:
                q = Pf[:, [0, 1]]
            elif an[1] >= an[0]:
                q = Pf[:, [0, 2]]
            else:
                q = Pf[:, [1, 2]]
            self.UV.append(q + off)
        self.V.append(V)
        self.M.append(Mv)
        self.n += n

    def tris(self):
        return sum(len(f) - 2 for f in self.F)

    def build(self, material, angle=50.0):
        if self.n == 0 or not self.F:
            return None
        V = np.vstack(self.V)
        M = np.clip(np.vstack(self.M), 0.0, 1.0)
        obj = mesh_object(self.name, V.tolist(), self.F)
        me = obj.data
        uv = np.vstack(self.UV)
        if len(me.loops) == len(uv):
            layer = me.uv_layers.new(name="UVMap")
            layer.data.foreach_set("uv", uv.astype(np.float32).ravel())
            uv_keep(obj)
        else:
            print("DBG uv fallback", self.name, len(me.loops), len(uv))
            uv_box(obj)
        assign(obj, material)

        def col(i):
            def fn(co, nrm):
                if len(co) == len(M):
                    return M[:, i]
                return np.full(len(co), float(M[:, i].mean()))
            return fn
        paint(obj, grime=col(0), wear=col(1), special=col(2), mode="set")
        if angle:
            smooth(obj, angle)
        else:
            flat(obj)
        return obj


def _newell(P):
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n[0] += (a[1] - b[1]) * (a[2] + b[2])
        n[1] += (a[2] - b[2]) * (a[0] + b[0])
        n[2] += (a[0] - b[0]) * (a[1] + b[1])
    return n


def _face(P, idx, want):
    """Face (vertex indices) oriented so that its normal points along `want`."""
    return tuple(idx) if float(np.dot(_newell(P[list(idx)]), want)) >= 0.0 else tuple(reversed(idx))


# ----------------------------------------------------------------------------------------------- strips
class _Strip:
    """A height-field band of the section: X stations (shared by all strips) x its own Y stations."""

    def __init__(self, kind, side, Y, X, zfn):
        self.kind, self.side = kind, side
        self.X, self.Y = np.asarray(X, float), np.asarray(Y, float)
        XX, YY = np.meshgrid(self.X, self.Y, indexing="ij")
        self.XX, self.YY = XX, YY
        self.Z = zfn(XX.ravel(), YY.ravel()).reshape(XX.shape)
        self.y0, self.y1 = float(self.Y[0]), float(self.Y[-1])

    def h(self, x, y):
        """Height of the triangulated mesh (diagonal (i,j)-(i+1,j+1)) at points (x, y)."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        i = np.clip(np.searchsorted(self.X, x) - 1, 0, len(self.X) - 2)
        j = np.clip(np.searchsorted(self.Y, y) - 1, 0, len(self.Y) - 2)
        s = np.clip((x - self.X[i]) / (self.X[i + 1] - self.X[i]), 0.0, 1.0)
        t = np.clip((y - self.Y[j]) / (self.Y[j + 1] - self.Y[j]), 0.0, 1.0)
        Z = self.Z
        z00, z10, z11, z01 = Z[i, j], Z[i + 1, j], Z[i + 1, j + 1], Z[i, j + 1]
        a = z00 + s * (z10 - z00) + t * (z11 - z10)
        b = z00 + t * (z01 - z00) + s * (z11 - z01)
        return np.where(s >= t, a, b)


# ----------------------------------------------------------------------------------------------- build
def build(p, rng):
    seed = int(p.seed)
    L, W = float(p.length), float(p.width)
    hx, hy = 0.5 * L, 0.5 * W
    kerb, crown, cd, fall = float(p.kerb), float(p.crown), float(p.channel_depth), float(p.fall)
    wet, wear, mossy, leafy = float(p.wet), float(p.wear), float(p.moss), float(p.leaves)

    # ---- cross-section layout --------------------------------------------------------------------
    wl, wr = float(p.walk_l), float(p.walk_r)
    wl = 0.0 if wl < 0.05 else max(wl, 0.45)
    wr = 0.0 if wr < 0.05 else max(wr, 0.45)
    maxtot = W - 2.0
    if wl + wr > maxtot:
        f = maxtot / (wl + wr)
        wl = 0.0 if wl == 0 else max(0.45, wl * f)
        wr = 0.0 if wr == 0 else max(0.45, wr * f)
        print("DBG pavements scaled to %.2f / %.2f to keep a 2 m carriageway" % (wl, wr))
    shared = wl == 0.0 and wr == 0.0
    walk = {1: wl, -1: wr}
    kws = {s: min(float(p.kerb_width), 0.45 * walk[s]) for s in (1, -1)}
    nk = (wl > 0) + (wr > 0)
    gw = float(p.gutter_width)
    if nk:
        gw = min(gw, max(0.2, (W - wl - wr - 1.2) / nk))
    grise = 0.018
    ew = min(0.28, 0.07 * W)              # flush edge course along a wall without pavement
    cw = 0.33                             # kennel: three rows of 0.11 m setts
    yf = {s: s * (hy - walk[s]) for s in (1, -1)}          # kerb face lines
    ykb = {s: yf[s] + s * kws[s] for s in (1, -1)}          # kerb back lines

    # road band limits and edge levels
    def road_edge(s):
        if walk[s] > 0:
            return yf[s] - s * gw, -kerb + grise
        return s * (hy - ew), -0.006
    if not shared:
        (yhi, zhi), (ylo, zlo) = road_edge(1), road_edge(-1)
        crown_eff = crown if nk == 2 else 0.5 * crown

    # ---- ends: tables and bands ----------------------------------------------------------------------
    ends = {-1: p.end_a, 1: p.end_b}
    ntab = sum(1 for e in ends.values() if e == "table")
    tl = min(float(p.table_len), (0.45 if ntab == 2 else 0.6) * L)
    pl = 0.45 * tl
    band_w = 0.35 if L >= 3.0 else 0.25

    def R(x):
        x = np.asarray(x, float)
        r = np.zeros_like(x)
        for e, kind in ends.items():
            if kind == "table":
                r = np.maximum(r, _sstep(hx - tl, hx - pl, e * x))
        return r

    xbreaks = [-hx, hx]
    for e, kind in ends.items():
        if kind == "table":
            xbreaks += [e * (hx - tl), e * (hx - pl)]
        elif p.end_band:
            xbreaks += [e * (hx - band_w)]
    X = _fill(xbreaks, CELL)

    def zone(xc):
        """'ramp' / 'plateau' / 'band' / None for a cell centre x."""
        for e, kind in ends.items():
            d = hx - e * xc
            if kind == "table":
                if d < pl:
                    return "plateau"
                if d < tl:
                    return "ramp"
            elif p.end_band and d < band_w:
                return "band"
        return None

    # ---- seeded features: gullies, covers, dips ---------------------------------------------------
    rg = rng.fork("features")
    free_x = lambda x, m=0.8: (abs(x) < hx - m) and zone(x) is None and zone(x - 0.3) is None and zone(x + 0.3) is None
    gullies = []                                           # (x, side) side 0 = kennel
    if p.gullies:
        sp = float(p.gully_spacing)
        x0 = -hx + rg.u(0.2, 0.4) * min(sp, L)
        sides = [1, -1] if not shared else [0]
        sides = [s for s in sides if s == 0 or walk[s] > 0]
        for k, s in enumerate(sides):
            x = x0 + k * 0.5 * sp
            while x < hx:
                if free_x(x):
                    gullies.append((x, s))
                x += sp
    covers = []                                            # (x, y, radius, kind)
    for k in range(int(p.covers)):
        for _try in range(30):
            x = rg.u(-hx + 1.0, hx - 1.0)
            pav_sides = [s for s in (1, -1) if walk[s] - kws[s] > 0.9]
            if pav_sides and rg.chance(0.5):
                s = rg.pick(pav_sides)
                y = s * (hy - rg.u(0.4, 0.6))
                r, kind = 0.17, "coal"
            else:
                if shared:
                    y = rg.pick([1, -1]) * rg.u(0.55, max(0.6, hy - ew - 0.45))
                    if hy - ew - 0.45 < 0.6:
                        y = 0.0
                else:
                    yc = 0.5 * (yhi + ylo)
                    y = yc + rg.u(-0.25, 0.25) * (yhi - ylo - 1.4)
                r, kind = 0.31, "manhole"
                if hy < 2.2:
                    r = 0.26
            if L < 2.0 * r + 1.6:
                break
            if not free_x(x, 0.5 + r):
                continue
            if any(abs(x - gx) < 1.2 for gx, _ in gullies) or any(math.hypot(x - cx, y - cy) < 1.5 for cx, cy, _, _ in covers):
                continue
            covers.append((x, y, r, kind))
            break

    def far_from_things(x, y, m=0.9):
        return all(abs(x - gx) > m for gx, _ in gullies) and all(math.hypot(x - cx, y - cy) > m + cr for cx, cy, cr, _ in covers)

    dips = []                                              # (cx, cy, rx, ry, depth, kind)
    nd = max(1, int(round(L / 9.0)))
    gut_lines = [(s, yf[s]) for s in (1, -1) if walk[s] > 0] if not shared else [(0, 0.0)]
    for s, yl in gut_lines:
        for k in range(nd):
            for _try in range(12):
                x = rg.u(-hx + 1.2, hx - 1.2)
                if L > 2.6 and free_x(x, 1.2) and far_from_things(x, yl, 1.0) and all(abs(x - d[0]) > 2.0 for d in dips if d[5] == s):
                    dips.append((x, yl, rg.u(0.7, 1.5), 0.35 if s else 0.28, rg.u(0.008, 0.016) * (0.6 + 0.6 * wear), s))
                    break
    if not shared:
        nroad = max(0, int(round(L / 14.0 * (0.4 + wear))))
        for k in range(nroad):
            for _try in range(12):
                x = rg.u(-hx + 1.5, hx - 1.5)
                y = rg.u(ylo + 0.8, yhi - 0.8) if yhi - ylo > 1.8 else 0.5 * (yhi + ylo)
                if free_x(x, 1.5) and far_from_things(x, y, 1.0):
                    dips.append((x, y, rg.u(0.7, 1.2), rg.u(0.5, 0.9), rg.u(0.006, 0.014) * (0.6 + 0.6 * wear), 9))
                    break
    else:
        for k in range(max(0, int(round(L / 12.0)))):
            x = rg.u(-hx + 1.2, hx - 1.2)
            y = rg.pick([1, -1]) * rg.u(0.4, max(0.45, hy - ew - 0.4))
            if free_x(x, 1.2) and far_from_things(x, y, 1.0):
                dips.append((x, y, rg.u(0.6, 1.0), rg.u(0.4, 0.7), rg.u(0.005, 0.01), 9))

    DIPS = np.array([d[:5] for d in dips]) if dips else np.zeros((0, 5))

    def dipf(x, y):
        out = np.zeros(len(x))
        for cx, cy, rx, ry, d in DIPS:
            out += np.exp(-((x - cx) / rx) ** 2 - ((y - cy) / ry) ** 2)
        return np.clip(out, 0.0, 1.0)

    def dipz(x, y):
        out = np.zeros(len(x))
        for cx, cy, rx, ry, d in DIPS:
            out -= d * np.exp(-((x - cx) / rx) ** 2 - ((y - cy) / ry) ** 2)
        return out

    # ---- height function ----------------------------------------------------------------------------
    nz = _noise(seed * 31 + 7)
    nzm = _noise(seed * 31 + 11)
    amp = 0.003 + 0.009 * wear

    def settle(x, y):
        P = np.column_stack([x, y, np.zeros(len(x))])
        s = amp * nz(P, 3.2) + 0.35 * amp * nz(P * 1.0 + np.array([17.3, 5.1, 0.0]), 0.9) + dipz(x, y)
        tx = _sstep(0.0, 0.7, hx - np.abs(x))
        ty = _sstep(0.0, 0.6, hy - np.abs(y))
        return s * tx * ty

    def zfn(kind, s):
        def f(x, y):
            if kind == "pav":
                d_bl = hy - s * y
                z0 = -fall * d_bl
                d_in = np.maximum(s * (y - ykb[s]), 0.0)
                S = 0.6 * settle(x, y) * _sstep(0.0, 0.35, d_in)
            elif kind == "gut":
                t = np.clip(s * (yf[s] - y) / gw, 0.0, 1.0)
                z0 = -kerb + grise * t ** 1.4
                S = settle(x, y)
            elif kind == "edge":
                z0 = (-0.004 if shared else -0.006) * np.clip((hy - s * y) / ew, 0.0, 1.0)
                S = settle(x, y)
            elif kind == "chan":
                z0 = -cd * (0.7 + 0.3 * (1.0 - np.clip(np.abs(y) / (0.5 * cw), 0.0, 1.0)))
                S = settle(x, y)
            else:                                            # road
                if shared:
                    t = np.clip((s * y - 0.5 * cw) / (hy - ew - 0.5 * cw), 0.0, 1.0)
                    z0 = -0.7 * cd + (0.7 * cd - 0.004) * t - 0.12 * cd * 4.0 * t * (1.0 - t)
                else:
                    t = np.clip((y - ylo) / (yhi - ylo), 0.0, 1.0)
                    z0 = zlo + (zhi - zlo) * t + crown_eff * 4.0 * t * (1.0 - t)
                S = settle(x, y)
            return (z0 + S) * (1.0 - R(x))
        return f

    # ---- strips (ordered +Y -> -Y) -----------------------------------------------------------------
    strips = []

    def add_strip(kind, s, ya, yb, breaks=()):
        lo, hi = min(ya, yb), max(ya, yb)
        Y = _fill([lo, hi] + [b for b in breaks if lo < b < hi], CELL)
        strips.append(_Strip(kind, s, Y, X, zfn(kind, s)))

    track_lines = []
    if shared:
        for s in (1, -1):
            add_strip("edge", s, s * hy, s * (hy - ew))
            if s == 1:
                tr = [y for y in (0.72, ) if 0.5 * cw + 0.15 < y < hy - ew - 0.15]
                track_lines += tr + [-y for y in tr]
        add_strip("road", 1, hy - ew, 0.5 * cw, track_lines)
        strips.append(_Strip("chan", 0, np.array([-0.5 * cw, 0.0, 0.5 * cw]), X, zfn("chan", 0)))
        add_strip("road", -1, -0.5 * cw, -(hy - ew), track_lines)
    else:
        rw = yhi - ylo
        yc = 0.5 * (yhi + ylo)
        lanes = [yc - 0.25 * rw, yc + 0.25 * rw] if rw > 5.5 else [yc]
        track_lines = [l + d for l in lanes for d in (-0.72, 0.72) if ylo + 0.25 < l + d < yhi - 0.25]
        for s in (1, -1):
            if walk[s] > 0:
                if walk[s] - kws[s] > 0.02:
                    add_strip("pav", s, s * hy, ykb[s] - s * 0.03)
                g = gw
                strips.append(_Strip("gut", s, np.sort([yf[s] + s * 0.02, yf[s] - s * 0.45 * g, yf[s] - s * g]), X, zfn("gut", s)))
            else:
                add_strip("edge", s, s * hy, s * (hy - ew))
        add_strip("road", 0, ylo, yhi, track_lines)

    def H(x, y):
        """Mesh height at points (x, y): from the strip that contains y (paving below the kerb if none)."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        out = np.full(len(x), np.nan)
        for st in strips:
            m = (y >= st.y0 - 1e-6) & (y <= st.y1 + 1e-6) & np.isnan(out)
            if m.any():
                out[m] = st.h(x[m], y[m])
        return out

    def strip_at(y):
        for st in strips:
            if st.y0 - 1e-6 <= y <= st.y1 + 1e-6:
                return st
        return None

    # ---- materials ---------------------------------------------------------------------------------------
    car_lib = p.carriage
    band_lib = "cobble_granite" if car_lib == "sett_basalt" else "sett_basalt"
    gut_lib = "sett_basalt"
    chan_lib = band_lib if car_lib == "sett_basalt" else "sett_basalt"
    pav_lib = p.pavement
    mats = {}

    def M(lib):
        if lib not in mats:
            if lib in WET_LIBS:
                mats[lib] = mat(lib)
            else:
                mats[lib] = mat(lib, rough=lerp(1.0, 0.55, wet))
        return mats[lib]
    kerb_mat = mat("stone_rough", p.granite, rough=lerp(1.0, 0.6, wet))
    mortar_mat = mat("mortar", p.cement)
    iron_mat = mat("iron_wrought", rough=lerp(1.0, 0.6, wet))
    water_mat = mat("glass_clear", "#2a3134", opacity=0.78, rough=0.02)
    leaf_mat = mat("leaf", p.leaf_tint)

    # key -> (lib, uv direction)
    KEYS = {"car": (car_lib, "across"), "band": (band_lib, "across"), "gut": (gut_lib, "along"),
            "edge": (band_lib, "along"), "chan": (chan_lib, "along"), "pav": (pav_lib, "along"),
            "plat": (pav_lib, "along"), "cem": ("mortar", "along")}
    accs = {}

    def acc(key):
        if key not in accs:
            accs[key] = _Acc("st_" + key, seed)
        return accs[key]
    ruv = rng.fork("uv")
    uvoff = {k: (ruv.u(0, 8), ruv.u(0, 8)) for k in KEYS}

    # ---- sunk flags and cement repairs (pavement cells) ----------------------------------------------
    rs = rng.fork("flags")
    special_cells = {}                                     # (strip idx, i, j) -> "sunk" | "cem"
    for si, st in enumerate(strips):
        if st.kind != "pav" or len(st.Y) < 4:
            continue
        ncell = len(X) - 1
        nsunk = int(rs.u(0, 1) < 0.5 + 0.5 * wear) + int(L > 25 and rs.chance(0.5 * wear))
        npatch = int(rs.chance(0.35 + 0.4 * wear)) + int(L > 30 and rs.chance(0.5))
        for kind, cnt in (("sunk", nsunk), ("cem", npatch)):
            for _ in range(cnt):
                for _try in range(20):
                    i = int(rs.u(1, ncell - 1))
                    j = int(rs.u(1, len(st.Y) - 2))
                    xc = 0.5 * (X[i] + X[i + 1])
                    yc = 0.5 * (st.Y[j] + st.Y[j + 1])
                    if zone(xc) is not None or abs(xc) > hx - 1.0 or not far_from_things(xc, yc, 0.7):
                        continue
                    span = 1 if kind == "sunk" else int(rs.u(1, 3))
                    cells = [(si, i + k, j) for k in range(span) if i + k < ncell - 1]
                    if any(c in special_cells for c in cells):
                        continue
                    for c in cells:
                        special_cells[c] = kind
                    break

    # ---- per-vertex masks for strips --------------------------------------------------------------------
    tl_arr = np.array(track_lines) if track_lines else np.zeros(0)

    def strip_masks(st, key, x, y, z):
        P = np.column_stack([x, y, z])
        nm = 0.5 + 0.5 * nzm(P, 1.7)
        df = dipf(x, y)
        lib = KEYS[key][0]
        wetm = wet * (0.38 + 0.25 * nm + 0.55 * df)
        mossm = np.zeros(len(x))
        if st.kind == "pav":
            d_bl = hy - np.abs(y)
            d_kb = np.abs(y - ykb[st.side])
            edge = np.maximum(_sstep(0.5, 0.0, d_bl), _sstep(0.45, 0.0, d_kb))
            mossm = mossy * (0.15 + 0.85 * edge) * (0.35 + 0.65 * nm)
            grime = 0.15 + 0.45 * _sstep(0.6, 0.0, d_bl) + 0.2 * _sstep(0.3, 0.0, d_kb)
            mid = 0.5 * (hy + abs(ykb[st.side]))
            wearm = wear * 0.45 * np.exp(-((np.abs(y) - mid) / 0.6) ** 2)
            wetm = wet * (0.3 + 0.3 * nm) + wet * 0.4 * _sstep(0.4, 0.0, d_kb)
        elif st.kind in ("gut", "chan"):
            grime = 0.35 + 0.35 * df
            wearm = np.full(len(x), 0.08 * wear)
            wetm = wet * (0.72 + 0.28 * nm + 0.3 * df)
            mossm = mossy * 0.5 * nm
        elif st.kind == "edge":
            grime = 0.25 + 0.4 * _sstep(0.3, 0.0, hy - np.abs(y))
            wearm = np.full(len(x), 0.1 * wear)
            wetm = wet * (0.45 + 0.3 * nm)
            mossm = mossy * (0.3 + 0.7 * nm) * _sstep(0.3, 0.0, hy - np.abs(y))
        else:
            tr = np.zeros(len(x))
            for t in tl_arr:
                tr = np.maximum(tr, np.exp(-((y - t) / 0.3) ** 2))
            wearm = wear * (0.1 + 0.42 * tr)
            grime = 0.12 + 0.3 * df + 0.15 * nm
            wetm = wetm + 0.15 * wet * tr                 # polished tracks hold a sheen
        sp = wetm if lib in WET_LIBS else mossm
        return np.column_stack([np.clip(grime, 0, 1), np.clip(wearm, 0, 1), np.clip(sp, 0, 1)])

    def uv_of(key, x, y):
        ou, ov = uvoff[key]
        # the library paving textures lay their courses along U: courses across the street -> U along Y
        if KEYS[key][1] == "across":
            return np.column_stack([y + ou, x + ov])
        return np.column_stack([x + ou, y + ov])

    def cell_key(st, si, i, j, xc):
        if (si, i, j) in special_cells:
            return None if special_cells[(si, i, j)] == "sunk" else "cem"
        zn = zone(xc)
        if st.kind == "pav":
            return "pav"
        if zn == "plateau":
            return "plat"
        if zn in ("ramp", "band"):
            return "band"
        return {"road": "car", "gut": "gut", "edge": "edge", "chan": "chan"}[st.kind]

    for si, st in enumerate(strips):
        nX, nY = len(st.X), len(st.Y)
        groups = {}
        for i in range(nX - 1):
            xc = 0.5 * (st.X[i] + st.X[i + 1])
            for j in range(nY - 1):
                k = cell_key(st, si, i, j, xc)
                if k is None:
                    continue
                a, b, c, d = i * nY + j, (i + 1) * nY + j, (i + 1) * nY + j + 1, i * nY + j + 1
                groups.setdefault(k, []).extend([(a, b, c), (a, c, d)])
        PX, PY, PZ = st.XX.ravel(), st.YY.ravel(), st.Z.ravel()
        for k, tris in groups.items():
            T = np.array(tris)
            used = np.unique(T)
            remap = np.full(nX * nY, -1)
            remap[used] = np.arange(len(used))
            V = np.column_stack([PX[used], PY[used], PZ[used]])
            Mk = strip_masks(st, k, V[:, 0], V[:, 1], V[:, 2])
            acc(k).add(V, remap[T].tolist(), M=Mk, uv=uv_of(k, V[:, 0], V[:, 1]))

    # sunk flags: dropped cell with four reveal walls; rain water standing in them
    water = _Acc("puddles", seed)
    for (si, i, j), kind in special_cells.items():
        if kind != "sunk":
            continue
        st = strips[si]
        cx = [st.X[i], st.X[i + 1], st.X[i + 1], st.X[i]]
        cy = [st.Y[j], st.Y[j], st.Y[j + 1], st.Y[j + 1]]
        cz = [st.Z[i, j], st.Z[i + 1, j], st.Z[i + 1, j + 1], st.Z[i, j + 1]]
        dz = 0.008 + 0.01 * wear
        top = np.column_stack([cx, cy, cz])
        bot = top + np.array([0.0, 0.0, -dz])
        V = np.vstack([top, bot])
        F = [(4, 5, 6, 7)]
        ctr = top.mean(axis=0)
        for e in range(4):
            a, b = e, (e + 1) % 4
            q = (a, b, b + 4, a + 4)
            mid = 0.5 * (top[a] + top[b])
            F.append(_face(V, q, ctr - mid))
        Mk = strip_masks(st, "pav", V[:, 0], V[:, 1], V[:, 2])
        Mk[4:, 0] = np.maximum(Mk[4:, 0], 0.55)
        Mk[4:, 2] = np.maximum(Mk[4:, 2], 0.6 * mossy) if pav_lib not in WET_LIBS else np.maximum(Mk[4:, 2], wet)
        acc("pav").add(V, F, M=Mk, uv=uv_of("pav", V[:, 0], V[:, 1]))
        if wet > 0.3:
            zw = min(cz) - 0.003
            ins = 0.004
            wv = [(cx[0] + ins, cy[0] + ins, zw), (cx[1] - ins, cy[1] + ins, zw),
                  (cx[2] - ins, cy[2] - ins, zw), (cx[3] + ins, cy[3] - ins, zw)]
            water.add(wv, [(0, 1, 2, 3)], M=(0.0, 0.0, 0.0))

    # ---- skirts ---------------------------------------------------------------------------------------
    skirt = _Acc("skirt", seed)
    kerb_bottom_at = {}                                    # (side, end) -> z of the kerb stone bottom at the cut

    def kerb_zb(x, s):
        zg = float(H([x], [yf[s]])[0])
        return zg - 0.045

    for e in (-1, 1):
        xe = e * hx
        prof = []                                          # (y, z) from +Y to -Y along the top of the cut
        order = sorted(strips, key=lambda st: -st.y1)
        for st in order:
            ys = st.Y[::-1]
            zs = st.h(np.full(len(ys), xe), ys)
            if st.kind == "pav":
                s = st.side
                keep = [(y, z) for y, z in zip(ys, zs) if s * (y - ykb[s]) >= -1e-6]
                zk = float(st.h([xe], [ykb[s]])[0])
                if s == 1:
                    prof += keep + [(ykb[s], zk)]
                else:
                    prof += [(ykb[s], zk)] + keep
            elif st.kind == "gut":
                s = st.side
                keep = [(y, z) for y, z in zip(ys, zs) if s * (yf[s] - y) >= -1e-6]
                zg = float(st.h([xe], [yf[s]])[0])
                zb = zg - 0.045
                if s == 1:
                    prof += [(ykb[s], zb), (yf[s], zb), (yf[s], zg)] + keep
                else:
                    prof += keep + [(yf[s], zg), (yf[s], zb), (ykb[s], zb)]
            else:
                prof += list(zip(ys, zs))
        V, F = [], []
        for (ya, za), (yb, zb_) in zip(prof[:-1], prof[1:]):
            if abs(ya - yb) < 1e-5:
                continue
            n0 = len(V)
            V += [(xe, ya, za), (xe, yb, zb_), (xe, yb, SKIRT), (xe, ya, SKIRT)]
            F.append(_face(np.array(V), (n0, n0 + 1, n0 + 2, n0 + 3), (e, 0, 0)))
        skirt.add(V, F, M=(0.6, 0.0, 0.0))
    for s in (1, -1):
        V, F = [], []
        for i in range(len(X) - 1):
            n0 = len(V)
            V += [(X[i], s * hy, 0.0), (X[i + 1], s * hy, 0.0), (X[i + 1], s * hy, SKIRT), (X[i], s * hy, SKIRT)]
            F.append(_face(np.array(V), (n0, n0 + 1, n0 + 2, n0 + 3), (0, s, 0)))
        skirt.add(V, F, M=(0.6, 0.0, 0.0))

    # ---- kerb stones -------------------------------------------------------------------------------------
    kerbs = _Acc("kerbs", seed)
    joints = _Acc("joints", seed)
    rk = rng.fork("kerbs")
    for s in (1, -1):
        if walk[s] <= 0:
            continue
        kw = kws[s]
        n = max(1, int(round(L / 0.9)))
        lens = np.array([rk.u(0.7, 1.1) for _ in range(n)])
        lens *= L / lens.sum()
        xs = np.concatenate([[-hx], -hx + np.cumsum(lens)])
        xs[-1] = hx
        prev = None
        for k in range(n):
            gap = 0.004 + rk.u(0.0, 0.003)
            x0 = xs[k] + (gap if k > 0 else 0.0)
            x1 = xs[k + 1] - (gap if k < n - 1 else 0.0)
            du0, du1 = rk.u(-0.004, 0.004) * (0.4 + wear), rk.u(-0.004, 0.004) * (0.4 + wear)
            dz0, dz1 = rk.u(0.0015, 0.004 + 0.006 * wear), rk.u(0.0015, 0.004 + 0.006 * wear)
            e0 = 0.0 if k == 0 else 0.009
            e1 = 0.0 if k == n - 1 else 0.009
            rx = [x0]
            ins = [0.0 if k == 0 else 1.0]
            if e0:
                rx.append(x0 + e0); ins.append(0.0)
            inner = max(1, int(math.ceil((x1 - e1 - (x0 + e0)) / 0.55)))
            for q in range(1, inner):
                rx.append(x0 + e0 + (x1 - e1 - x0 - e0) * q / inner); ins.append(0.0)
            if e1:
                rx.append(x1 - e1); ins.append(0.0)
            rx.append(x1); ins.append(0.0 if k == n - 1 else 1.0)
            rx = np.array(rx)
            tpar = (rx - x0) / (x1 - x0)
            zp = H(rx, np.full(len(rx), ykb[s] - s * 0.015))          # pavement edge under the kerb back
            zg = H(rx, np.full(len(rx), yf[s]))
            rings = []
            for r_i, (x, t) in enumerate(zip(rx, tpar)):
                zt = float(zp[r_i]) + dz0 + (dz1 - dz0) * t
                zb = float(zg[r_i]) - 0.045
                du = du0 + (du1 - du0) * t
                a = 0.006 * ins[r_i]
                prof = [(du + a, zb), (du + 0.007 + a, zt - 0.028 - a * 0.5), (du + 0.013 + a, zt - 0.008 - a),
                        (du + 0.03 + a, zt - a), (kw - 0.012 - a, zt - a), (kw - 0.001, zt - 0.013 - a)]
                rings.append([(x, yf[s] + s * u, z) for u, z in prof])
            V = np.array([v for r in rings for v in r])
            m = len(rings[0])
            F = []
            for ri in range(len(rings) - 1):
                for pi in range(m - 1):
                    a0, a1 = ri * m + pi, ri * m + pi + 1
                    b0, b1 = a0 + m, a1 + m
                    q = (a0, b0, b1, a1) if s == 1 else (a0, a1, b1, b0)
                    F.append(q)
            # end caps; at the butt cuts the cap runs down the back to the stone bottom (skirt meets it)
            capV = []
            for ci, (ri, want) in enumerate(((0, (-1, 0, 0)), (len(rings) - 1, (1, 0, 0)))):
                idx = list(range(ri * m, ri * m + m))
                cut = (ci == 0 and k == 0) or (ci == 1 and k == n - 1)
                if cut:
                    bx, by, bz = V[ri * m + m - 1]
                    capV.append((bx, yf[s] + s * kws[s], V[ri * m][2]))
                    idx = idx + [len(V) + len(capV) - 1]
                Vt = np.vstack([V, np.array(capV)]) if capV else V
                F.append(_face(Vt, idx, want))
            if capV:
                V = np.vstack([V, np.array(capV)])
            z_rel = V[:, 2]
            foot = _sstep(0.07, 0.0, z_rel - (np.interp(V[:, 0], rx, zg)))
            Pn = 0.5 + 0.5 * nzm(V, 0.5)
            g = 0.15 + 0.55 * foot
            wv = np.zeros(len(V))
            wv[np.arange(len(V)) % m == 2] = 0.55 * wear
            wv[np.arange(len(V)) % m == 3] = 0.45 * wear
            ends_m = np.zeros(len(V))
            ends_m[:m] = 0.6
            ends_m[-m:] = 0.6
            sp = mossy * np.clip(foot * (0.4 + 0.8 * Pn) + 0.5 * ends_m * foot, 0, 1)
            kerbs.add(V, F, M=np.column_stack([g, wv, sp]))
            # recessed mortar joint behind the gap to the previous stone
            if prev is not None:
                xa, xb = prev - 0.004, x0 + 0.004
                zt = float(H([x0], [ykb[s] - s * 0.015])[0]) - 0.012
                zb = float(H([x0], [yf[s]])[0]) - 0.04
                uf, ub = 0.02, kw - 0.006
                JV = np.array([(xa, yf[s] + s * uf, zb), (xb, yf[s] + s * uf, zb), (xb, yf[s] + s * uf, zt), (xa, yf[s] + s * uf, zt),
                               (xa, yf[s] + s * ub, zt), (xb, yf[s] + s * ub, zt)])
                JF = [_face(JV, (0, 1, 2, 3), (0, -s, 0)), _face(JV, (3, 2, 5, 4), (0, 0, 1))]
                joints.add(JV, JF, M=(0.7, 0.0, 0.7 * mossy))
            prev = x1

    # ---- gullies -------------------------------------------------------------------------------------
    iron = _Acc("iron", seed)

    def fit_plane(xs_, ys_):
        zs_ = H(xs_, ys_)
        A = np.column_stack([np.ones(len(xs_)), xs_, ys_])
        c, *_ = np.linalg.lstsq(A, zs_, rcond=None)
        res = zs_ - A @ c
        return c, float(res.max())

    def pz(c, x, y):
        return c[0] + c[1] * x + c[2] * y

    def gully(gx, s):
        A_, B_ = 0.5, (gw - 0.04 if s else cw - 0.03)
        if s:
            yc = yf[s] - s * (0.012 + 0.5 * B_)
        else:
            yc = 0.0
        gxs, gys = np.meshgrid(np.linspace(gx - 0.5 * A_, gx + 0.5 * A_, 5), np.linspace(yc - 0.5 * B_, yc + 0.5 * B_, 4))
        c, rmax = fit_plane(gxs.ravel(), gys.ravel())
        base = rmax + 0.003
        top = base + 0.011

        def P(x, y, h):
            return (x, y, pz(c, x, y) + h)
        ao, bo, ai, bi = 0.5 * A_, 0.5 * B_, 0.5 * A_ - 0.04, 0.5 * B_ - 0.035
        V, F, Mv = [], [], []

        def quad(pts, want, m):
            n0 = len(V)
            V.extend(pts)
            Mv.extend([m] * len(pts))
            F.append(_face(np.array(V), tuple(range(n0, n0 + len(pts))), want))
        corners_o = [(-ao, -bo), (ao, -bo), (ao, bo), (-ao, bo)]
        corners_i = [(-ai, -bi), (ai, -bi), (ai, bi), (-ai, bi)]
        for e in range(4):
            (oa, ob), (ob_a, ob_b) = corners_o[e], corners_o[(e + 1) % 4]
            (ia, ib), (ib_a, ib_b) = corners_i[e], corners_i[(e + 1) % 4]
            # frame top
            quad([P(gx + oa, yc + ob, top), P(gx + ob_a, yc + ob_b, top), P(gx + ib_a, yc + ib_b, top), P(gx + ia, yc + ib, top)],
                 (0, 0, 1), (0.3, 0.7 * wear, 0.25))
            # outer skirt into the paving
            mx, my = 0.5 * (oa + ob_a), 0.5 * (ob + ob_b)
            quad([P(gx + oa, yc + ob, top), P(gx + ob_a, yc + ob_b, top), P(gx + ob_a, yc + ob_b, base - 0.03), P(gx + oa, yc + ob, base - 0.03)],
                 (mx, my, 0), (0.6, 0.2, 0.5))
            # inner reveal
            quad([P(gx + ia, yc + ib, top), P(gx + ib_a, yc + ib_b, top), P(gx + ib_a, yc + ib_b, base), P(gx + ia, yc + ib, base)],
                 (-mx, -my, 0), (0.9, 0.0, 0.5))
        # the dark pit seen through the bars
        quad([P(gx - ai, yc - bi, base), P(gx + ai, yc - bi, base), P(gx + ai, yc + bi, base), P(gx - ai, yc + bi, base)],
             (0, 0, 1), (1.0, 0.0, 0.7))
        nb = 7
        bw = 0.018
        for b in range(nb):
            bxc = -ai + (2 * ai) * (b + 0.5) / nb
            x0_, x1_ = gx + bxc - 0.5 * bw, gx + bxc + 0.5 * bw
            ht = top - 0.0015
            quad([P(x0_, yc - bi, ht), P(x1_, yc - bi, ht), P(x1_, yc + bi, ht), P(x0_, yc + bi, ht)], (0, 0, 1), (0.25, 0.85 * wear, 0.2))
            quad([P(x0_, yc - bi, ht), P(x0_, yc + bi, ht), P(x0_, yc + bi, base), P(x0_, yc - bi, base)], (-1, 0, 0), (0.7, 0.1, 0.5))
            quad([P(x1_, yc - bi, ht), P(x1_, yc + bi, ht), P(x1_, yc + bi, base), P(x1_, yc - bi, base)], (1, 0, 0), (0.7, 0.1, 0.5))
        iron.add(V, F, M=np.array(Mv))
        return yc

    gully_spots = []
    for gx, s in gullies:
        yc = gully(gx, s)
        gully_spots.append((gx, yc, s))

    # ---- covers -------------------------------------------------------------------------------------
    def cover(cx, cy, r, kind):
        n = 16 if kind == "manhole" else 12
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        sx = cx + np.outer([1.0, 0.7, 0.35], r * np.cos(ang)).ravel()
        sy = cy + np.outer([1.0, 0.7, 0.35], r * np.sin(ang)).ravel()
        c, rmax = fit_plane(np.append(sx, cx), np.append(sy, cy))
        base = rmax + 0.003
        if kind == "manhole":
            prof = [(r, -0.03), (r, 0.0), (r - 0.007, 0.004), (r - 0.032, 0.004), (r - 0.036, -0.002), (r - 0.042, 0.003),
                    (0.58 * r, 0.003), (0.53 * r, 0.007), (0.24 * r, 0.007), (0.0, 0.004)]
        else:
            prof = [(r, -0.03), (r, 0.0), (r - 0.006, 0.003), (r - 0.02, 0.003), (r - 0.024, -0.002), (r - 0.029, 0.002),
                    (0.4 * r, 0.004), (0.0, 0.005)]
        V, Mv = [], []
        for k, (rr, h) in enumerate(prof):
            for a in ang:
                x, y = cx + rr * math.cos(a), cy + rr * math.sin(a)
                V.append((x, y, pz(c, x, y) + base + h))
                top_w = 0.75 * wear if (h > 0.0035 and k > 1) else 0.25 * wear
                Mv.append((0.35 if h > -0.001 else 0.9, top_w, 0.35 + (0.4 if h < 0 else 0.0)))
            if rr == 0.0:
                break
        V = np.array(V)
        F = []
        nr = len(prof)
        for k in range(nr - 1):
            for i in range(n):
                i2 = (i + 1) % n
                a0, a1 = k * n + i, k * n + i2
                if k == nr - 2 and prof[-1][0] == 0.0:
                    pass
                b0, b1 = a0 + n, a1 + n
                F.append(_face(V, (a0, a1, b1, b0), (0, 0, 1) if prof[k + 1][1] >= prof[k][1] - 0.02 else (0, 0, 1)))
        # collapse the centre ring to a fan (all its points are identical): replace last band by triangles
        last = (nr - 1) * n
        F = F[:-(n)] + [_face(V, ((nr - 2) * n + i, (nr - 2) * n + (i + 1) % n, last), (0, 0, 1)) for i in range(n)]
        # fix orientation of the outer skirt band (vertical): it must face outwards
        for i in range(n):
            i2 = (i + 1) % n
            q = (i, i2, n + i2, n + i)
            mid = 0.5 * (V[i] + V[i2])
            F[i] = _face(V, q, (mid[0] - cx, mid[1] - cy, 0.0))
        iron.add(V, F, M=np.array(Mv))

    for cx, cy, r, kind in covers:
        cover(cx, cy, r, kind)

    # ---- puddles in the settled dips and the gutters ---------------------------------------------------
    rp = rng.fork("puddles")
    if wet > 0.2:
        for (cx, cy, rx, ry, d, s) in dips:
            if not rp.chance(0.35 + 0.65 * wet):
                continue
            if s in (1, -1):
                y_c = yf[s] - s * 0.04
                ylim = (yf[s] - s * 0.6, yf[s] + s * 0.012)
            elif s == 0:
                y_c = 0.0
                ylim = (-0.5 * cw - 0.3, 0.5 * cw + 0.3)
            else:
                y_c = cy
                ylim = (cy - 2.0, cy + 2.0)
            ylo_, yhi_ = min(ylim), max(ylim)
            z0 = float(np.nanmin(H(cx + np.linspace(-0.3, 0.3, 7), np.full(7, y_c))))
            zw = z0 + d * (0.25 + 0.5 * wet)
            n = 16
            pts = [(cx, y_c, zw)]
            for i in range(n):
                a = 2 * math.pi * i / n
                ca, sa = math.cos(a), math.sin(a)
                rr = 0.0
                r_end = 0.0
                while rr < 2.8 * max(rx, ry):
                    rr += 0.02
                    x, y = cx + rr * ca, y_c + rr * sa
                    if y < ylo_ or y > yhi_ or abs(x) > hx - 0.05:
                        break
                    hz = H([x], [y])[0]
                    if not np.isfinite(hz) or hz > zw:
                        break
                    r_end = rr
                pts.append((cx + r_end * ca, y_c + r_end * sa, zw))
            span = np.array(pts)[1:, :2]
            if np.ptp(span[:, 0]) < 0.15 or np.ptp(span[:, 1]) < 0.06:
                continue
            water.add(pts, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], M=(0.0, 0.0, 0.0))

    # ---- leaves -------------------------------------------------------------------------------------
    leaves = _Acc("leaves", seed)
    rl = rng.fork("leaves")
    spots = []                                             # (x, y)
    if leafy > 0.01:
        if not shared:
            for s in (1, -1):
                if walk[s] > 0:
                    for _ in range(int(leafy * L * 1.6)):
                        spots.append((rl.u(-hx, hx), yf[s] - s * (0.015 + rl.u(0, 1) ** 2 * 0.2)))
                    if walk[s] - kws[s] > 0.4:
                        for _ in range(int(leafy * L * 0.5)):
                            spots.append((rl.u(-hx, hx), s * (hy - 0.04 - rl.u(0, 1) ** 2 * 0.5)))
                        for _ in range(int(leafy * L * 0.25)):
                            spots.append((rl.u(-hx, hx), rl.u(ykb[s], s * hy) if s > 0 else rl.u(s * hy, ykb[s])))
                else:
                    for _ in range(int(leafy * L * 0.8)):
                        spots.append((rl.u(-hx, hx), s * (hy - 0.04 - rl.u(0, 1) ** 2 * 0.35)))
            for _ in range(int(leafy * L * 0.3)):
                spots.append((rl.u(-hx, hx), rl.u(ylo, yhi)))
        else:
            for _ in range(int(leafy * L * 1.4)):
                spots.append((rl.u(-hx, hx), rl.u(-0.5, 0.5) * cw * 1.3))
            for s in (1, -1):
                for _ in range(int(leafy * L * 0.8)):
                    spots.append((rl.u(-hx, hx), s * (hy - 0.04 - rl.u(0, 1) ** 2 * 0.4)))
        for gx, gy, s in gully_spots:
            for _ in range(int(2 + 7 * leafy)):
                spots.append((gx + rl.u(-0.45, 0.45), gy + rl.u(-0.12, 0.12)))
        LV, LF, LM, LUV = [], [], [], []
        for (x, y) in spots:
            ln = rl.u(0.06, 0.11)
            wd = ln * rl.u(0.45, 0.65)
            yaw = rl.u(0, 2 * math.pi)
            ca, sa = math.cos(yaw), math.sin(yaw)
            x = float(np.clip(x, -hx + 0.08, hx - 0.08))
            y = float(np.clip(y, -hy + 0.07, hy - 0.07))
            curl = rl.u(0.002, 0.008)
            loc = [(-0.5 * ln, 0.0, 0.0), (0.5 * ln, 0.0, 0.002), (-0.05 * ln, 0.5 * wd, curl), (-0.05 * ln, -0.5 * wd, curl)]
            pts = []
            for (a, b, c) in loc:
                px, py = x + a * ca - b * sa, y + a * sa + b * ca
                pts.append([px, py, c])
            pts = np.array(pts)
            hz = H(pts[:, 0], pts[:, 1])
            if not np.all(np.isfinite(hz)):
                continue
            # on top of whatever is there (kerb top, grate frame): lift over the highest of paving / iron
            lift = 0.004
            for gx, gy, _s in gully_spots:
                if abs(x - gx) < 0.3 and abs(y - gy) < 0.2:
                    lift = 0.02
            for cx_, cy_, cr_, _k in covers:
                if math.hypot(x - cx_, y - cy_) < cr_ + 0.06:
                    lift = 0.016
            pts[:, 2] += float(np.max(hz)) + lift
            n0 = len(LV)
            LV.extend(pts.tolist())
            LF += [(n0, n0 + 3, n0 + 1), (n0, n0 + 1, n0 + 2)]
            dark = rl.u(0.1, 0.7)
            LM += [(dark, 0.0, 0.0)] * 4
            LUV += [(0.0, 0.125), (0.25, 0.125), (0.11, 0.25), (0.11, 0.0)]
        if LV:
            leaves.add(LV, LF, M=np.array(LM), uv=np.array(LUV))

    # ---- realise ------------------------------------------------------------------------------------
    total = 0
    for key, a in accs.items():
        total += a.tris()
        lib = KEYS[key][0]
        a.build(mortar_mat if lib == "mortar" else M(lib), 55.0)
    for a, m_, ang in ((skirt, mortar_mat, 0), (kerbs, kerb_mat, 50.0), (joints, mortar_mat, 0), (iron, iron_mat, 35.0),
                       (water, water_mat, 0), (leaves, leaf_mat, 60.0)):
        total += a.tris()
        a.build(m_, ang)
    print("DBG tris %d  (%.0f / m)  gullies %d covers %d dips %d" % (total, total / L, len(gullies), len(covers), len(dips)))
