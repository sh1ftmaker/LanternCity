"""Floor of a round / polygonal city plaza: one large paved plate whose paving pattern draws the plan of the
place. The outline is a regular N-gon (vertices at `radius`, vertex 0 on +Y, counted counter-clockwise) or a
circle; avenue mouths truncate the chosen vertices with straight cuts exactly `mouth` wide. The plan is built in
2D first: every course line (outline, edge-course line, mitres, walk and border edges, ring bands, the court
circles, inlay figures, drain holes) is a constraint of one constrained Delaunay triangulation filled with a
~0.6 m lattice, so every triangle lies in exactly one paving region. Each region becomes its own continuous mesh
(field cobbles, fine concentric court setts, light flag walks with dark sett border courses, contrasting ring
bands, a dished dark edge course along the building fronts, inlaid star / compass halves) at its own few-mm
level above a gentle drainage dome, and the level differences are closed by small vertical risers, so the
dressed courses catch the lantern light. Stones are modelled individually only where they are real masonry:
the dressed kerb ring round the centre court, the circular steps and the jointed dais (landmark plinth). Cast-iron
gully grates sit in holes of the edge course; bronze strips outline the inlay; moss strips grow at the foot of
the north-facing fronts and leaves collect in the gutters. Closed downward by a skirt to z = -0.35.
"""
from tk import *
import bpy
import numpy as np
from math import sin, cos, tan, pi, radians, sqrt, atan2, ceil, floor, asin
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from mathutils.kdtree import KDTree

# tri_budget: ~30k at the default (radius 30); radius 48 with 16-24 sides reaches ~55k. The plate must stay
# at <= 0.8 m edges for the vertex-colour light bake, so a big plaza cannot be cheaper than that.
META = {"name": "Round plaza floor", "class": "ground", "mount": "ground", "allow_below_ground": True,
        "tri_budget": 60000, "focus": [0.0, -7.5, 0.1]}
PARAMS = {
    "radius": {"default": 30.0, "min": 8.0, "max": 48.0, "desc": "distance centre -> outline vertices (m)"},
    "sides": {"default": 8, "min": 0, "max": 24, "desc": "outline polygon sides (0 = circle of 72 segments; 1-2 -> 3)"},
    "mouth": {"default": 14.0, "min": 0.0, "max": 30.0, "desc": "avenue mouth width at truncated vertices (m, 0 = sharp corners); clamped to 0.85 * radius * sin(360/sides)"},
    "mouths": {"default": "all", "desc": "'all' or comma list of vertex indices (0 = +Y vertex, counted counter-clockwise) that get a mouth"},
    "centre_radius": {"default": 6.0, "min": 2.0, "max": 12.0, "desc": "radius of the centre court (inner face of the kerb ring, m)"},
    "kerb_width": {"default": 0.35, "min": 0.25, "max": 0.6, "desc": "width of the dressed kerb ring round the court (m)"},
    "centre": {"default": "steps", "choices": ["plain", "steps"], "desc": "court centre: plain setts or circular steps to a dais"},
    "dais_radius": {"default": 3.5, "min": 1.0, "max": 6.0, "desc": "radius of the dais top (m)"},
    "steps": {"default": 3, "min": 1, "max": 3, "desc": "number of 0.15 m risers up to the dais"},
    "step_depth": {"default": 0.45, "min": 0.4, "max": 0.8, "desc": "tread depth of each step (m)"},
    "walk_width": {"default": 3.2, "min": 1.6, "max": 6.0, "desc": "width of the flagged radial walks (m), without borders"},
    "walk_border": {"default": 0.32, "min": 0.2, "max": 0.5, "desc": "width of the dark sett border course each side of a walk (m)"},
    "walks": {"default": "mouths", "choices": ["mouths", "all", "none"], "desc": "walks to the selected (mouth) vertices, to all vertices, or none"},
    "circle_walks": {"default": 4, "min": 0, "max": 12, "desc": "number of walks on a circular plaza (first on +Y)"},
    "rings": {"default": 2, "min": 0, "max": 3, "desc": "number of concentric ring bands"},
    "band_width": {"default": 0.75, "min": 0.5, "max": 1.0, "desc": "ring band width (m)"},
    "edge_width": {"default": 1.5, "min": 0.8, "max": 2.5, "desc": "width of the dark edge course along the building fronts and mouths (m)"},
    "field": {"default": "cobble_granite", "choices": ["cobble_granite", "sett_basalt"], "desc": "field paving"},
    "walk": {"default": "flagstone_york", "choices": ["flagstone_york", "cobble_granite"], "desc": "walk paving"},
    "band": {"default": "auto", "choices": ["auto", "sett_basalt", "cobble_granite", "flagstone_york"], "desc": "ring band paving (auto = contrast to the field)"},
    "court": {"default": "cobble_granite", "choices": ["cobble_granite", "sett_basalt"], "desc": "fine concentric setts of the centre court"},
    "inlay": {"default": "none", "choices": ["none", "compass", "star"], "desc": "inlaid figure: compass rose in the court or star between the walks"},
    "dome": {"default": 0.25, "min": 0.0, "max": 0.4, "desc": "rise of the plate from edge to court (m); limited to a 1.2 % fall"},
    "drains": {"default": 1, "min": 0, "max": 3, "desc": "gully grates per edge in the edge course"},
    "wet": {"default": 0.5, "min": 0.0, "max": 1.0, "desc": "puddles in field low spots and the edge gutter"},
    "wear": {"default": 0.5, "min": 0.0, "max": 1.0, "desc": "foot polish along the walks and the court"},
    "moss": {"default": 0.4, "min": 0.0, "max": 1.0, "desc": "moss at the foot of the north-facing fronts"},
    "leaves": {"default": 0.3, "min": 0.0, "max": 1.0, "desc": "fallen leaves in the gutters and round the court"},
    "stone_tint": {"default": "#a7a094", "desc": "kerb ring, steps and dais stone"},
    "leaf_tint": {"default": "#8f5f2a", "desc": "leaf colour"},
}
VARIANTS = {
    "court_small": {"radius": 9.0, "sides": 0, "mouth": 0.0, "centre": "plain", "centre_radius": 2.6, "rings": 1,
                    "inlay": "compass", "walks": "all", "circle_walks": 4, "walk_width": 1.8, "edge_width": 1.0,
                    "leaves": 0.6, "moss": 0.6, "seed": 5},
    "hex_market": {"radius": 18.0, "sides": 6, "mouth": 10.0, "centre": "plain", "centre_radius": 4.0, "field": "sett_basalt",
                   "walk_width": 2.6, "wet": 0.8, "seed": 12},
    "grand_star": {"radius": 40.0, "sides": 8, "mouth": 14.0, "inlay": "star", "rings": 3, "walks": "all",
                   "centre_radius": 7.0, "dais_radius": 4.0, "wear": 0.8, "seed": 21},
    "square_four": {"radius": 20.0, "sides": 4, "mouth": 10.0, "centre_radius": 4.5, "dais_radius": 2.4, "steps": 2,
                    "step_depth": 0.5, "walk_width": 2.8, "moss": 0.7, "leaves": 0.5, "seed": 33},
}

SKIRT = -0.35
HOLE_D = 0.12
FIELD, COURT, WALK, BORDER, BAND, EDGE, INL_L, INL_D = range(8)
HOLE, OUTSIDE = -1, -2
SAMPLE = 0.5         # constraint polyline spacing (m)


# ----------------------------------------------------------------------------------------------- small helpers
def _noise_fn(seed, octaves=3):
    r = np.random.RandomState(int(seed) & 0x7fffffff)
    D = r.normal(size=(octaves * 3, 2))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    PH = r.uniform(0.0, 6.283, octaves * 3)

    def f(P, scale):
        P = np.asarray(P, dtype=float)[:, :2]
        out = np.zeros(len(P))
        amp, tot = 1.0, 0.0
        for o in range(octaves):
            for k in range(3):
                i = o * 3 + k
                out += amp * np.sin((P @ D[i]) * (6.283 / scale) * (2 ** o) + PH[i])
            tot += amp * 1.7
            amp *= 0.5
        return np.clip(out / tot, -1.0, 1.0)
    return f


def _densify(pts, closed, step=SAMPLE):
    out = []
    n = len(pts)
    m = n if closed else n - 1
    for i in range(m):
        a, b = np.asarray(pts[i], float), np.asarray(pts[(i + 1) % n], float)
        k = max(1, int(ceil(np.linalg.norm(b - a) / step)))
        for j in range(k):
            out.append(a + (b - a) * (j / k))
    if not closed:
        out.append(np.asarray(pts[-1], float))
    return out


def _circle(r, a0=pi / 2, step=SAMPLE, nmin=24):
    n = max(nmin, int(ceil(2 * pi * r / step)))
    return np.array([(r * cos(a0 + 2 * pi * i / n), r * sin(a0 + 2 * pi * i / n)) for i in range(n)])


def _clip_halfplanes(lines, off=0.0, big=500.0):
    """Convex polygon {p: n.p <= h - off for every line}, CCW."""
    poly = [np.array(v, float) for v in ((-big, -big), (big, -big), (big, big), (-big, big))]
    for (n, h, _k, _i) in lines:
        hh = h - off
        out = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            da, db = n @ a - hh, n @ b - hh
            if da <= 0:
                out.append(a)
            if (da < 0) != (db < 0) and abs(da - db) > 1e-12:
                t = da / (da - db)
                out.append(a + (b - a) * t)
        poly = out
    return np.array(poly)


def _pip(P, poly):
    """Even-odd point in polygon, chunked."""
    res = np.zeros(len(P), bool)
    xa, ya = poly[:, 0][None, :], poly[:, 1][None, :]
    xb, yb = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    for s in range(0, len(P), 4000):
        x, y = P[s:s + 4000, 0][:, None], P[s:s + 4000, 1][:, None]
        c = ((ya > y) != (yb > y)) & (x < (xb - xa) * (y - ya) / np.where(yb == ya, 1e-30, yb - ya) + xa)
        res[s:s + 4000] = (c.sum(1) % 2) == 1
    return res


def _in_circle(P, poly, r):
    rr = np.hypot(P[:, 0], P[:, 1])
    n = len(poly)
    res = rr < r * cos(pi / n) - 1e-6
    band = (~res) & (rr <= r + 1e-6)
    if band.any():
        res[band] = _pip(P[band], poly)
    return res


def _in_convex(P, poly, eps=1e-9):
    a = poly
    b = np.roll(poly, -1, axis=0)
    e = b - a
    cr = e[None, :, 0] * (P[:, None, 1] - a[None, :, 1]) - e[None, :, 1] * (P[:, None, 0] - a[None, :, 0])
    return np.all(cr >= -eps, axis=1)


def _wrap(a):
    return (a + pi) % (2 * pi) - pi


# ----------------------------------------------------------------------------------------------- the plan
class Plan:
    def __init__(self, p, rng):
        self.p = p
        R = p.radius
        N = int(p.sides)
        if 0 < N < 3:
            N = 3
        self.circle = N == 0
        self.N = 72 if self.circle else N
        Nn = self.N
        self.R = R
        self.alpha = [pi / 2 + 2 * pi * i / Nn for i in range(Nn)]          # vertex angles, CCW from +Y
        # mouths
        sel = set()
        if not self.circle and p.mouth > 0:
            txt = str(p.mouths).strip().lower()
            if txt in ("all", ""):
                sel = set(range(Nn))
            else:
                for t in txt.replace(";", ",").split(","):
                    t = t.strip()
                    if t.lstrip("-").isdigit():
                        sel.add(int(t) % Nn)
        self.mouth = 0.0
        if sel:
            self.mouth = min(p.mouth, 0.85 * R * sin(2 * pi / Nn))
        self.mouth_set = sel if self.mouth > 0 else set()
        apo = R * cos(pi / Nn)
        self.apo = apo
        self.d_mouth = R - 0.5 * self.mouth * tan(pi / Nn)
        lines = []                                    # (normal, distance, kind, index)
        for i in range(Nn):
            if i in self.mouth_set:
                a = self.alpha[i]
                lines.append((np.array([cos(a), sin(a)]), self.d_mouth, "mouth", i))
            a = self.alpha[i] + pi / Nn
            lines.append((np.array([cos(a), sin(a)]), apo, "edge", i))
        self.lines = lines
        self.LN = np.array([l[0] for l in lines])
        self.LH = np.array([l[1] for l in lines])
        self.LM = np.array([l[2] == "mouth" for l in lines])
        self.ew = p.edge_width
        self.out_poly = _clip_halfplanes(lines)
        self.ein_poly = _clip_halfplanes(lines, self.ew)
        h_min = float(self.LH.min())
        self.rin = h_min - self.ew                       # inscribed radius of the inner edge-course line
        # centre court
        self.Rc = min(p.centre_radius, 0.4 * self.rin)
        self.kw = p.kerb_width
        self.Rk = self.Rc + self.kw
        self.steps = p.centre == "steps"
        self.nst = int(p.steps)
        self.dais = min(p.dais_radius, self.Rc - (self.nst - 1) * p.step_depth - 0.9)
        if self.steps and self.dais < 1.0:
            self.dais = 1.0
            self.nst = max(1, min(self.nst, int((self.Rc - 1.9) / p.step_depth) + 1))
        self.r_steps = self.dais + (self.nst - 1) * p.step_depth if self.steps else 0.0
        # dome: base(p) = min(dome * (1 - s), zc); slope limited to 1.2 %
        self.dome = min(p.dome, 0.012 * max(h_min - self.Rk, 1.0))
        self.zc = self.dome * (1.0 - self.Rk / h_min)
        # walks
        if p.walks == "none":
            self.walk_dirs = []
        elif self.circle:
            k = int(p.circle_walks)
            self.walk_dirs = [pi / 2 + 2 * pi * i / k for i in range(k)] if k > 0 else []
        elif p.walks == "all":
            self.walk_dirs = list(self.alpha)
        else:
            idx = sorted(self.mouth_set) if self.mouth_set else sorted(sel)
            self.walk_dirs = [self.alpha[i] for i in idx]
        ww = p.walk_width
        if self.mouth > 0:
            ww = min(ww, self.mouth - 2 * p.walk_border - 1.0)
        ww = min(ww, max(1.2, 0.3 * self.rin))
        self.ww = max(1.0, ww)
        self.wb = p.walk_border
        self.hb = 0.5 * self.ww + self.wb
        # where each walk starts: every walk at the kerb when they clear each other there, otherwise only every
        # 2nd / 4th one ("primary") and the others begin where they clear their neighbours (field end framed by
        # the border course)
        self.walk_r0 = [self.Rc + 0.08] * len(self.walk_dirs)
        nw = len(self.walk_dirs)
        if nw > 1:
            gap = min(abs(_wrap(b - a)) for a, b in zip(self.walk_dirs, self.walk_dirs[1:] + self.walk_dirs[:1]))
            need = self.hb + 0.3
            step = 1
            while step < nw and (self.Rk * sin(min(pi / 2, step * gap / 2)) < need or nw % step):
                step *= 2
            r_sec = need / sin(gap / 2)
            dirs, r0s = [], []
            for i, a in enumerate(self.walk_dirs):
                if i % step == 0:
                    dirs.append(a)
                    r0s.append(self.Rc + 0.08)
                elif r_sec < self.rin - 2.5:
                    dirs.append(a)
                    r0s.append(r_sec)
            self.walk_dirs, self.walk_r0 = dirs, r0s
        # ring bands (centre radius as fraction of rin)
        fr = {0: [], 1: [0.66], 2: [0.66, 0.88], 3: [0.42, 0.66, 0.88]}[int(p.rings)]
        bw = p.band_width
        self.bands = []
        for f in fr:
            rb = f * self.rin
            if rb - bw / 2 > self.Rk + 1.0 and rb + bw / 2 < self.rin - 0.6:
                self.bands.append(rb)
        self.bw = bw
        self.lamp_ring = None
        if self.bands:
            self.lamp_ring = min(self.bands, key=lambda r: abs(r - 0.6 * R))
        # court sub-annuli (UV courses follow the circle)
        r0 = self.r_steps if self.steps else 1.0
        n_sub = max(1, int(round((self.Rk - r0) / 1.1)))
        self.court_circles = [r0 + (self.Rk - r0) * i / n_sub for i in range(1, n_sub)]
        if not self.steps:
            self.court_circles = [1.0] + self.court_circles
        self.court_in = r0
        # inlay figures (list of (poly, rid))
        self.inlay_polys = []
        self.strips = []                               # bronze strip polylines (pts, closed)
        if p.inlay == "compass":
            rt = self.Rc - 0.2
            rv = 0.36 * rt
            for k in range(8):
                ph = pi / 2 + k * pi / 4
                L = rt if k % 2 == 0 else 0.62 * rt
                T = np.array([L * cos(ph), L * sin(ph)])
                VL = np.array([rv * cos(ph + pi / 8), rv * sin(ph + pi / 8)])
                VR = np.array([rv * cos(ph - pi / 8), rv * sin(ph - pi / 8)])
                O = np.zeros(2)
                self.inlay_polys.append((np.array([O, T, VL]), INL_L))
                self.inlay_polys.append((np.array([O, VR, T]), INL_D))
                self.strips.append(([VR, T, VL], False))
                self.strips.append(([O * 0 + T * (rv * 0.5 / L), T], False))
            self.strips.append((list(_circle(0.62 * rt * 0.93, step=0.35)), True))
        elif p.inlay == "star":
            ns = len(self.walk_dirs) if len(self.walk_dirs) >= 3 else (8 if self.circle else Nn)
            base_dirs = self.walk_dirs if len(self.walk_dirs) >= 3 else [pi / 2 + 2 * pi * i / ns for i in range(ns)]
            r_in = self.Rk + 0.6
            r_tip = (self.bands[0] - bw / 2 - 0.5) if self.bands else 0.62 * self.rin
            hb = self.hb + 0.35 if self.walk_dirs else 0.0
            if r_tip > r_in + 2.0:
                for i in range(ns):
                    a0 = base_dirs[i]
                    a1 = base_dirs[(i + 1) % ns]
                    ph = a0 + _wrap(a1 - a0) / 2
                    half = abs(_wrap(a1 - a0)) / 2
                    rs = r_in + 0.38 * (r_tip - r_in)
                    d = half - (asin(min(0.99, hb / rs)) if hb > 0 else 0.0) - 0.04
                    d = min(d, 0.45 * half)
                    if d <= 0.02:
                        continue
                    A = np.array([r_in * cos(ph), r_in * sin(ph)])
                    T = np.array([r_tip * cos(ph), r_tip * sin(ph)])
                    VL = np.array([rs * cos(ph + d), rs * sin(ph + d)])
                    VR = np.array([rs * cos(ph - d), rs * sin(ph - d)])
                    self.inlay_polys.append((np.array([A, T, VL]), INL_L))
                    self.inlay_polys.append((np.array([A, VR, T]), INL_D))
                    self.strips.append(([A, VR, T, VL], True))
                    self.strips.append(([A, T], False))
        # walk rectangles
        self.walk_rects, self.border_rects = [], []
        for a, r0w in zip(self.walk_dirs, self.walk_r0):
            u = np.array([cos(a), sin(a)])
            v = np.array([-u[1], u[0]])
            r1w = R + 0.5
            for half, lst, r0_ in ((0.5 * self.ww, self.walk_rects, r0w),
                                   (self.hb, self.border_rects, r0w - (self.wb if r0w > self.Rk else 0.0))):
                lst.append(np.array([u * r0_ - v * half, u * r1w - v * half, u * r1w + v * half, u * r0_ + v * half]))
        # drain grates in the edge course: (centre, along-dir, line index)
        self.grates = []
        if p.drains > 0:
            gl = 0.72
            for li, (n, h, kind, idx) in enumerate(lines):
                if kind != "edge":
                    continue
                if self.circle and idx % 18 != 9:
                    continue
                t = np.array([-n[1], n[0]])
                # segment of this line on the outline
                on = np.abs(self.out_poly @ n - h) < 1e-6
                pts = self.out_poly[on]
                if len(pts) < 2:
                    continue
                s = pts @ t
                s0, s1 = s.min(), s.max()
                k = 1 if self.circle else int(p.drains)
                if not self.circle and (s1 - s0) > 22 and k == 1:
                    k = 2
                for j in range(k):
                    sj = s0 + (s1 - s0) * (j + 1) / (k + 1)
                    c = n * (h - 0.55) + t * sj
                    self.grates.append((c, t, li))
        self.grate_size = (0.72, 0.44)

    # ---------------------------------------------------------------------- classification
    def nearest_line(self, P):
        D = self.LH[None, :] - P @ self.LN.T            # distance inward from every line
        i = np.argmin(D, axis=1)
        return i, D[np.arange(len(P)), i]

    def gauge(self, P):
        return np.max((P @ self.LN.T) / self.LH[None, :], axis=1)

    def base(self, P):
        return np.minimum(self.dome * (1.0 - self.gauge(P)), self.zc)

    def classify(self, P):
        n = len(P)
        rid = np.full(n, FIELD, int)
        aux = np.zeros(n, int)
        inside = _in_convex(P, self.out_poly)
        rid[~inside] = OUTSIDE
        todo = inside.copy()
        for (c, t, li) in self.grates:
            nrm = np.array([-t[1], t[0]])
            d = P - c[None, :]
            m = todo & (np.abs(d @ t) < self.grate_size[0] / 2) & (np.abs(d @ nrm) < self.grate_size[1] / 2)
            rid[m] = HOLE
            todo &= ~m
        ein = _in_convex(P, self.ein_poly)
        m = todo & ~ein
        rid[m] = EDGE
        if m.any():
            aux[m] = self.nearest_line(P[m])[0]
        todo &= ein
        incourt = todo & _in_circle(P, self.kerb_poly, self.Rk)
        rid[incourt] = COURT
        if incourt.any():
            sub = np.zeros(int(incourt.sum()), int)
            for ci, cpoly in enumerate(self.court_polys):
                sub += ~_in_circle(P[incourt], cpoly, self.court_circles[ci])
            aux[incourt] = sub
        todo &= ~incourt
        if self.p.inlay == "compass":
            for poly, r_ in self.inlay_polys:
                m = (rid == COURT) & _in_convex(P, poly)
                rid[m] = r_
        for wi, rect in enumerate(self.walk_rects):
            m = todo & _in_convex(P, rect)
            rid[m] = WALK
            aux[m] = wi
            todo &= ~m
        for wi, rect in enumerate(self.border_rects):
            m = todo & _in_convex(P, rect)
            rid[m] = BORDER
            aux[m] = wi
            todo &= ~m
        for bi, rb in enumerate(self.bands):
            m = todo & _in_circle(P, self.band_polys[bi][0], rb + self.bw / 2) & ~_in_circle(P, self.band_polys[bi][1], rb - self.bw / 2)
            rid[m] = BAND
            aux[m] = bi
            todo &= ~m
        if self.p.inlay == "star":
            for poly, r_ in self.inlay_polys:
                m = todo & _in_convex(P, poly)
                rid[m] = r_
                todo &= ~m
        return rid, aux

    # ---------------------------------------------------------------------- heights per region
    def height(self, rid, P, noise):
        z = self.base(P)
        if rid == FIELD:
            return z - 0.007 + 0.004 * noise(P, 3.2)
        if rid in (COURT, INL_L, INL_D):
            return z + 0.002
        if rid == WALK:
            return z + 0.011
        if rid == BORDER:
            return z + 0.017
        if rid == BAND:
            return z + 0.005
        if rid == EDGE:
            li, d = self.nearest_line(P)
            g = -0.02 * np.exp(-((d - 0.55) / 0.32) ** 2) * (1.0 - np.exp(-(d / 0.18) ** 2))
            g = np.where(self.LM[li], -0.002 * np.clip(d / self.ew, 0, 1), g)
            return z + g
        return z


# ----------------------------------------------------------------------------------------------- meshing
def _mesh_with_uv(name, V, F, UV):
    o = mesh_object(name, V, F)
    me = o.data
    if len(me.polygons) != len(F):
        print("DBG validate changed faces in", name, len(F), len(me.polygons))
    uvl = me.uv_layers.new(name="UVMap") if not me.uv_layers else me.uv_layers[0]
    flat = np.concatenate([np.asarray(u, float).reshape(-1, 2) for u in UV]).astype(np.float32).ravel()
    if len(flat) == len(uvl.data) * 2:
        uvl.data.foreach_set("uv", flat)
    else:
        print("DBG uv mismatch", name, len(flat) // 2, len(uvl.data))
    uv_keep(o)
    return o


def _ring_stones(name, specs, rng, seg_len=0.5):
    """specs: list of (r_in, r_out, a0, a1, z_top, z_bot, chamfer, closed_inner). Arc-segment stones, CCW."""
    V, F = [], []
    for (ri, ro, a0, a1, zt, zb, ch, closed) in specs:
        zt = zt + rng.jitter(0.0, 0.0025)
        tilt = rng.jitter(0.0, 0.002)
        if closed:
            prof = [(ro, zb), (ro, zt - ch), (ro - ch, zt), (ri + ch, zt), (ri, zt - ch), (ri, zb)]
            cap = prof
        else:
            prof = [(ro, zb), (ro, zt - ch), (ro - ch, zt), (ri, zt)]
            cap = prof + [(ri, zb)]
        m = max(1, int(ceil((a1 - a0) * ro / seg_len)))
        base = len(V)
        for s in range(m + 1):
            a = a0 + (a1 - a0) * s / m
            tt = (s / m - 0.5) * 2
            for (r, z) in prof:
                zz = z + (tilt * tt if z > zb + 1e-4 else 0.0)
                V.append((r * cos(a), r * sin(a), zz))
        np_ = len(prof)
        for s in range(m):
            for j in range(np_ - 1):
                a_ = base + s * np_ + j
                F.append((a_, a_ + np_, a_ + np_ + 1, a_ + 1))
        for (a, rev) in ((a0, False), (a1, True)):
            cb = len(V)
            for (r, z) in cap:
                V.append((r * cos(a), r * sin(a), z))
            idx = list(range(cb, cb + len(cap)))
            F.append(tuple(reversed(idx)) if rev else tuple(idx))
    o = mesh_object(name, V, F)
    return o


def _strip(name, pts, closed, zfn, w=0.035, h=0.007):
    P = np.array(_densify(pts, closed, 0.4))
    V, F = [], []
    n = len(P)
    m = n if closed else n - 1
    for i in range(m):
        a, b = P[i], P[(i + 1) % n]
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        t = d / L
        q = np.array([-t[1], t[0]]) * (w / 2)
        a = a - t * 0.01
        b = b + t * 0.01
        za, zb = zfn(np.array([a, b]))
        bi = len(V)
        for (pt, z) in ((a, za), (b, zb)):
            V += [(*(pt - q), z + 0.0015), (*(pt + q), z + 0.0015), (*(pt - q), z - h), (*(pt + q), z - h)]
        # top, sides
        F += [(bi, bi + 4, bi + 5, bi + 1), (bi + 2, bi + 6, bi + 4, bi), (bi + 1, bi + 5, bi + 7, bi + 3)]
    return mesh_object(name, V, F)


def _triangulate(pl, rng, sample, ls_lo, ls_hi, MAXE):
    R = pl.R
    # ------------------------------------------------------------------ constraint polylines
    polylines = []                                  # (pts, closed)
    polylines.append((list(pl.out_poly), True))
    polylines.append((list(pl.ein_poly), True))
    if not pl.circle:                               # mitres of the edge course
        for v in pl.ein_poly:
            act = np.where(np.abs(pl.LN @ v - (pl.LH - pl.ew)) < 1e-6)[0]
            if len(act) == 2:
                (n1, h1), (n2, h2) = (pl.LN[act[0]], pl.LH[act[0]]), (pl.LN[act[1]], pl.LH[act[1]])
                A = np.array([n1, n2])
                w = np.linalg.solve(A, np.array([h1, h2]))
                polylines.append(([v, w], False))
    pl.kerb_poly = _circle(pl.Rk, step=sample)
    polylines.append((list(pl.kerb_poly), True))
    pl.court_polys = []
    for rc in pl.court_circles:
        cp = _circle(rc, step=sample, nmin=12)
        pl.court_polys.append(cp)
        polylines.append((list(cp), True))
    if pl.steps:
        polylines.append((list(_circle(pl.r_steps, step=sample, nmin=12)), True))
    pl.band_polys = []
    for rb in pl.bands:
        po, pi_ = _circle(rb + pl.bw / 2, step=sample), _circle(rb - pl.bw / 2, step=sample)
        pl.band_polys.append((po, pi_))
        polylines += [(list(po), True), (list(pi_), True)]
    for rect in pl.walk_rects + pl.border_rects:
        polylines.append((list(rect), True))
    for poly, _r in pl.inlay_polys:
        polylines.append((list(poly), True))
    gs = pl.grate_size
    for (c, t, li) in pl.grates:
        nrm = np.array([-t[1], t[0]])
        corners = [c + t * sx * gs[0] / 2 + nrm * sy * gs[1] / 2 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        polylines.append((corners, True))

    verts, edges = [], []
    lim = R + 0.6
    for pts, closed in polylines:
        d = _densify(pts, closed, sample)
        keep = [np.abs(q).max() <= lim + 1.0 for q in d]
        b = len(verts)
        verts += d
        n = len(d)
        m = n if closed else n - 1
        for i in range(m):
            j = (i + 1) % n
            if keep[i] or keep[j]:
                edges.append((b + i, b + j))
    nb = len(verts)
    # lattice of Steiner points
    area = 0.5 * abs(np.cross(pl.out_poly, np.roll(pl.out_poly, -1, axis=0)).sum())
    ls = float(np.clip(sqrt(2 * area / (0.866 * 20000.0)), ls_lo, ls_hi))
    kd = KDTree(nb)
    for i, v in enumerate(verts):
        kd.insert((v[0], v[1], 0.0), i)
    kd.balance()
    lr = rng.fork("lattice")
    ys = np.arange(-R, R + ls, ls * 0.866)
    lat = []
    for j, y in enumerate(ys):
        for x in np.arange(-R + (ls / 2 if j % 2 else 0.0), R + ls, ls):
            lat.append((x + lr.u(-0.02, 0.02), y + lr.u(-0.02, 0.02)))
    lat = np.array(lat)
    lat = lat[_in_convex(lat, pl.out_poly, eps=-0.15)]
    for q in lat:
        if kd.find((q[0], q[1], 0.0))[2] > 0.6 * sample:
            verts.append(q)
    for it in range(4):                             # refine: split every edge longer than MAXE inside the outline
        vin = [Vector((float(v[0]), float(v[1]))) for v in verts]
        res = delaunay_2d_cdt(vin, edges, [], 0, 1e-5)
        CV = np.array([(v.x, v.y) for v in res[0]])
        tris = []
        for f in res[2]:
            for k in range(1, len(f) - 1):
                tris.append((f[0], f[k], f[k + 1]))
        T = np.array(tris, int)
        cen0 = CV[T].mean(axis=1)
        ins = _in_convex(cen0, pl.out_poly)
        Q = CV[T]
        e3 = np.stack([np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1), np.linalg.norm(Q[:, 2] - Q[:, 1], axis=1),
                       np.linalg.norm(Q[:, 0] - Q[:, 2], axis=1)], 1)
        ar = np.abs((Q[:, 1, 0] - Q[:, 0, 0]) * (Q[:, 2, 1] - Q[:, 0, 1]) - (Q[:, 1, 1] - Q[:, 0, 1]) * (Q[:, 2, 0] - Q[:, 0, 0]))
        ins &= ar / np.maximum(e3.max(1), 1e-9) > 0.002      # collinear slivers on constraint lines carry no area
        E = np.concatenate([T[ins][:, [0, 1]], T[ins][:, [1, 2]], T[ins][:, [2, 0]]])
        E = np.unique(np.sort(E, axis=1), axis=0)
        Ln = np.linalg.norm(CV[E[:, 0]] - CV[E[:, 1]], axis=1)
        long_ = E[Ln > MAXE]
        if it == 3 or len(long_) == 0:
            break
        verts = [q for q in CV]
        # constraint edges of the output (keep them as constraints for the next pass)
        edges = [tuple(e) for e, oe in zip(res[1], res[4]) if len(oe) > 0]
        mids = 0.5 * (CV[long_[:, 0]] + CV[long_[:, 1]])
        verts += list(mids)
    A = CV[T]
    area2 = (A[:, 1, 0] - A[:, 0, 0]) * (A[:, 2, 1] - A[:, 0, 1]) - (A[:, 1, 1] - A[:, 0, 1]) * (A[:, 2, 0] - A[:, 0, 0])
    T[area2 < 0] = T[area2 < 0][:, [0, 2, 1]]
    T = T[np.abs(area2) > 1e-9]
    cen = CV[T].mean(axis=1)
    rid, aux = pl.classify(cen)

    return CV, T, cen, rid, aux, ls


def build(p, rng):
    pl = Plan(p, rng)
    noise = _noise_fn(p.seed * 31 + 7)
    noise2 = _noise_fn(p.seed * 17 + 3)
    R = pl.R

    # ------------------------------------------------------------------ plan triangulation (coarser if over budget)
    STONE_EST = 6000
    for (smp, lo, hi, mx) in ((0.5, 0.66, 0.7, 0.78), (0.6, 0.78, 0.8, 0.9), (0.72, 0.9, 0.92, 1.05), (0.85, 1.05, 1.05, 1.2)):
        CV, T, cen, rid, aux, ls = _triangulate(pl, rng, smp, lo, hi, mx)
        keep = rid >= 0
        Ek = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        rk = np.concatenate([rid, rid, rid])
        key = np.sort(Ek, axis=1)
        key = key[:, 0].astype(np.int64) * (len(CV) + 1) + key[:, 1]
        o = np.argsort(key, kind="stable")
        ks, rs = key[o], rk[o]
        same = np.r_[ks[1:] == ks[:-1], False]
        diff_pairs = int(np.sum(same & (rs[:-0 or None] != np.r_[rs[1:], -9]) & ((rs >= 0) | (np.r_[rs[1:], -9] >= 0))))
        est = int(keep.sum()) + int(2 * 0.55 * diff_pairs)       # collinear risers are merged later (~1/2)
        print("DBG plan sample", smp, "lattice %.2f" % ls, "est plate+risers", est)
        if est + STONE_EST <= 0.9 * META["tri_budget"]:
            break
    gs = pl.grate_size

    # per-region vertex heights (each region its own copy of the vertices)
    zcache = {}

    def zv(r, vi):
        key = r
        if key not in zcache:
            zcache[key] = pl.height(r, CV, noise)
        return zcache[key][vi]

    # ------------------------------------------------------------------ materials
    band_lib = p.band
    if band_lib == "auto":
        band_lib = "cobble_granite" if p.field == "sett_basalt" else "sett_basalt"
    M = {
        FIELD: mat(p.field),
        COURT: mat(p.court, scale=1.7),
        WALK: mat(p.walk),
        BORDER: mat("sett_basalt"),
        BAND: mat(band_lib, scale=1.15) if band_lib != "sett_basalt" else mat("sett_basalt"),
        EDGE: mat("sett_basalt"),
        INL_L: mat("flagstone_york"),
        INL_D: mat("sett_basalt"),
    }
    tile = {"cobble_granite": 1.6, "sett_basalt": 1.2, "flagstone_york": 2.4}
    T_court = tile[p.court] / 1.7
    T_band = tile[band_lib] / (1.15 if band_lib != "sett_basalt" else 1.0)
    T_edge = 1.2

    def polar_uv(P3, cen2, r_mid, Tt):
        """P3: (k,3,2) triangle corners; U = arc at r_eff (wraps on a whole number of tiles), V = radius."""
        r_eff = max(1, round(2 * pi * r_mid / Tt)) * Tt / (2 * pi)
        thc = np.arctan2(cen2[:, 1], cen2[:, 0])[:, None]
        th = np.arctan2(P3[..., 1], P3[..., 0])
        th = thc + _wrap(th - thc)
        return np.stack([th * r_eff, np.hypot(P3[..., 0], P3[..., 1])], axis=-1)

    def face_uv(r, Ts, cs, ax):
        P3 = CV[Ts]
        if r == FIELD or r in (INL_L, INL_D):
            return P3.copy()
        if r == COURT:
            out = np.zeros(P3.shape)
            radii = ([pl.court_in] if pl.steps else [0.0]) + pl.court_circles + [pl.Rk]
            for k in np.unique(ax):
                m = ax == k
                k = min(int(k), len(radii) - 2)
                lo, hi = radii[k], radii[k + 1]
                if hi <= 1.0 + 1e-6 and not pl.steps:
                    out[m] = P3[m]
                else:
                    out[m] = polar_uv(P3[m], cs[m], 0.5 * (lo + hi), T_court)
            return out
        if r == BAND:
            out = np.zeros(P3.shape)
            for k in np.unique(ax):
                m = ax == k
                out[m] = polar_uv(P3[m], cs[m], pl.bands[k], T_band)
            return out
        if r in (WALK, BORDER):
            out = np.zeros(P3.shape)
            for k in np.unique(ax):
                m = ax == k
                a = pl.walk_dirs[k]
                u = np.array([cos(a), sin(a)])
                v = np.array([-u[1], u[0]])
                out[m] = np.stack([P3[m] @ u, P3[m] @ v], axis=-1)
            return out
        if r == EDGE:
            if pl.circle:
                return polar_uv(P3, cs, R - pl.ew / 2, T_edge)
            out = np.zeros(P3.shape)
            for k in np.unique(ax):
                m = ax == k
                n = pl.LN[k]
                t = np.array([-n[1], n[0]])
                out[m] = np.stack([P3[m] @ t, P3[m] @ n], axis=-1)
            return out
        return P3.copy()

    # edge adjacency
    edge_map = {}
    for ti, (a, b, c) in enumerate(T):
        for (x, y) in ((a, b), (b, c), (c, a)):
            k = (x, y) if x < y else (y, x)
            edge_map.setdefault(k, []).append((ti, x, y))

    regions = {}
    for r in (FIELD, COURT, WALK, BORDER, BAND, EDGE, INL_L, INL_D):
        sel = np.where(rid == r)[0]
        if len(sel) == 0:
            continue
        Ts = T[sel]
        uni, inv = np.unique(Ts.ravel(), return_inverse=True)
        z = zv(r, uni)
        Vr = [(CV[i, 0], CV[i, 1], z[j]) for j, i in enumerate(uni)]
        Fr = [tuple(f) for f in inv.reshape(-1, 3)]
        UVr = list(face_uv(r, Ts, cen[sel], aux[sel]).reshape(-1, 3, 2))
        regions[r] = [Vr, Fr, UVr]

    # risers, skirt and hole walls
    nr = 0
    cand = []
    for k, lst in edge_map.items():
        sides = [(rid[ti], x, y) for (ti, x, y) in lst]
        if len(sides) == 1:
            sides.append((OUTSIDE, None, None))
        (r1, a1, b1), (r2, a2, b2) = sides[0], sides[1]
        if r1 < 0 and r2 < 0:
            continue
        if r1 < 0:
            (r1, a1, b1), (r2, a2, b2) = (r2, a2, b2), (r1, a1, b1)
        a, b = a1, b1                                   # CCW in the region-1 triangle
        za_hi, zb_hi = zv(r1, a), zv(r1, b)
        if r2 == OUTSIDE:
            za_lo = zb_lo = SKIRT
            tgt = r1
        elif r2 == HOLE:
            za_lo, zb_lo = za_hi - HOLE_D, zb_hi - HOLE_D
            tgt = r1
        else:
            za2, zb2 = zv(r2, a), zv(r2, b)
            if max(abs(za2 - za_hi), abs(zb2 - zb_hi)) < 0.0006:
                continue
            if (za2 + zb2) > (za_hi + zb_hi):           # region 2 is the higher one: its edge runs b -> a
                tgt = r2
                z1a, z1b = za_hi, zb_hi
                a, b = b, a
                za_hi, zb_hi, za_lo, zb_lo = zb2, za2, z1b, z1a
            else:
                tgt = r1
                za_lo, zb_lo = za2, zb2
            za_lo, zb_lo = min(za_lo, za_hi), min(zb_lo, zb_hi)
        if a != b:
            cand.append((tgt, r2, a, b, za_hi, zb_hi, za_lo, zb_lo))

    # merge runs of collinear risers (straight course lines, the outline) into long quads: the top edge must
    # stay on the higher region's boundary (checked), the foot is lowered to stay below the lower surface
    start = {}
    for ci, c in enumerate(cand):
        start.setdefault((c[0], c[1], c[2]), []).append(ci)
    used = np.zeros(len(cand), bool)
    has_pred = set()
    for c in cand:
        has_pred.add((c[0], c[1], c[3]))

    def nxt(c):
        lst = start.get((c[0], c[1], c[3]), [])
        for j in lst:
            if not used[j]:
                return j
        return None

    def emit(run):
        tgt = run[0][0]
        Vr, Fr, UVr = regions[tgt]
        a, b = run[0][2], run[-1][3]
        pa, pb = CV[a], CV[b]
        d = pb - pa
        L = np.linalg.norm(d)
        if L < 1e-7:
            return 0
        t = d / L
        za_hi, zb_hi = run[0][4], run[-1][5]
        za_lo, zb_lo = run[0][6], run[-1][7]
        if len(run) > 1:
            dev = 0.0
            for c in run[1:]:
                f_ = (CV[c[2]] - pa) @ t / L
                dev = max(dev, za_lo + (zb_lo - za_lo) * f_ - c[6])
            za_lo -= dev + 0.002
            zb_lo -= dev + 0.002
            if run[0][1] == OUTSIDE:
                za_lo = zb_lo = SKIRT
        bi = len(Vr)
        Vr += [(pa[0], pa[1], za_hi), (pa[0], pa[1], za_lo), (pb[0], pb[1], zb_lo), (pb[0], pb[1], zb_hi)]
        Fr.append((bi, bi + 1, bi + 2, bi + 3))
        ua, ub = pa @ t, pb @ t
        UVr.append(np.array([(ua, za_hi), (ua, za_lo), (ub, zb_lo), (ub, zb_hi)]))
        return 1

    def can_join(run, c):
        p0 = CV[run[0][2]]
        p1 = CV[run[-1][3]]
        q = CV[c[3]]
        d0 = p1 - p0
        L0 = np.linalg.norm(d0)
        e = q - p1
        if L0 < 1e-9 or np.linalg.norm(e) < 1e-9:
            return False
        if abs(d0[0] * e[1] - d0[1] * e[0]) / (L0 * np.linalg.norm(e)) > 1e-5 or d0 @ e <= 0:
            return False
        if np.linalg.norm(q - p0) > 6.0 and c[1] != OUTSIDE:
            return False
        # top edge stays straight in 3D (constant offset over a linear dome)?
        Lq = np.linalg.norm(q - p0)
        zt0, ztq = run[0][4], c[5]
        for r_ in run + [c]:
            f_ = np.linalg.norm(CV[r_[3]] - p0) / Lq
            if abs(zt0 + (ztq - zt0) * f_ - r_[5]) > 0.0004:
                return False
        return True

    order = sorted(range(len(cand)), key=lambda i: (cand[i][0], cand[i][1], cand[i][2]) in has_pred)
    for ci in order:
        if used[ci]:
            continue
        used[ci] = True
        run = [cand[ci]]
        while True:
            j = nxt(run[-1])
            if j is None or not can_join(run, cand[j]):
                break
            used[j] = True
            run.append(cand[j])
            if len(run) > 40:
                break
        nr += emit(run)

    # ------------------------------------------------------------------ region objects + weathering
    def walk_across(co):
        if not pl.walk_dirs:
            return np.full(len(co), 99.0)
        best = np.full(len(co), 99.0)
        for a in pl.walk_dirs:
            u = np.array([cos(a), sin(a)])
            v = np.array([-u[1], u[0]])
            along = co[:, :2] @ u
            acr = np.abs(co[:, :2] @ v)
            best = np.where(along > 0, np.minimum(best, acr), best)
        return best

    def south(co):                                  # foot of north-facing fronts: outline lines facing -Y
        li, d = pl.nearest_line(co[:, :2])
        ny = pl.LN[li][:, 1]
        return np.clip((-ny - 0.25) / 0.6, 0, 1) * np.exp(-(d / 1.2) ** 2)

    names = {FIELD: "field", COURT: "court", WALK: "walks", BORDER: "walk_borders", BAND: "ring_bands",
             EDGE: "edge_course", INL_L: "inlay_light", INL_D: "inlay_dark"}
    tris_plate = 0
    longest = 0.0
    for r, (Vr, Fr, UVr) in regions.items():
        o = _mesh_with_uv(names[r], Vr, Fr, UVr)
        assign(o, M[r])
        smooth(o, 30)
        tris_plate += sum(len(f) - 2 for f in Fr)
        Va = np.array(Vr)[:, :2]
        F3 = np.array([f for f in Fr if len(f) == 3], int)
        if len(F3):
            A_, B_, C_ = Va[F3[:, 0]], Va[F3[:, 1]], Va[F3[:, 2]]
            L3 = np.stack([np.linalg.norm(B_ - A_, axis=1), np.linalg.norm(C_ - B_, axis=1), np.linalg.norm(A_ - C_, axis=1)], 1)
            ar = np.abs((B_ - A_)[:, 0] * (C_ - A_)[:, 1] - (B_ - A_)[:, 1] * (C_ - A_)[:, 0])
            hgt = ar / np.maximum(L3.max(1), 1e-9)
            ok = hgt > 0.002                           # collinear slivers along constraint lines carry no area
            if ok.any():
                longest = max(longest, float(L3[ok].max()))

        wet, wear, moss = p.wet, p.wear, p.moss
        if r == FIELD:
            paint(o, special=lambda co, n: wet * np.clip(0.2 + 1.6 * np.clip(-noise(co, 3.2) - 0.25, 0, 1)
                                                         + 0.35 * np.clip(-noise2(co, 1.1), 0, 1), 0, 1),
                  grime=lambda co, n: 0.25 * np.clip(-noise2(co, 5.0), 0, 1) + 0.5 * south(co))
        elif r == EDGE:
            def edge_wet(co, n):
                li, d = pl.nearest_line(co[:, :2])
                g = np.exp(-((d - 0.55) / 0.4) ** 2) * np.where(pl.LM[li], 0.25, 1.0)
                return wet * np.clip(0.25 + 0.9 * g * (0.6 + 0.5 * noise2(co, 2.5)), 0, 1)

            def edge_grime(co, n):
                li, d = pl.nearest_line(co[:, :2])
                return np.clip(0.55 * np.exp(-(d / 0.35) ** 2) + 0.4 * south(co), 0, 1)
            paint(o, special=edge_wet, grime=edge_grime)
        elif r == WALK:
            paint(o, wear=lambda co, n: wear * np.exp(-(walk_across(co) / (0.3 * pl.ww)) ** 2) * (0.6 + 0.4 * noise2(co, 4.0)),
                  special=lambda co, n: moss * np.clip(0.15 + 0.9 * south(co) + 0.2 * noise(co, 2.0), 0, 1))
        elif r == BORDER or r == BAND:
            paint(o, special=lambda co, n: wet * np.clip(0.3 + 0.4 * noise2(co, 1.7), 0, 1),
                  wear=lambda co, n: 0.5 * wear * np.clip(noise(co, 2.5), 0, 1))
        elif r == COURT:
            def court_wear(co, n):
                rr = np.hypot(co[:, 0], co[:, 1])
                ring = np.exp(-((rr - (pl.r_steps + 0.8 if pl.steps else 0.5 * pl.Rc)) / 0.8) ** 2)
                return wear * np.clip(0.7 * ring + 0.3 * np.exp(-(walk_across(co) / (0.4 * pl.ww)) ** 2), 0, 1)
            paint(o, wear=court_wear, special=lambda co, n: wet * np.clip(0.2 + 0.6 * np.clip(-noise(co, 1.5), 0, 1), 0, 1))
        else:
            paint(o, wear=lambda co, n: 0.6 * wear, special=lambda co, n: 0.3 * wet)
    print("DBG plate tris", tris_plate, "longest flat edge %.3f" % longest)

    def surf_z(P2):
        P2 = np.asarray(P2, float).reshape(-1, 2)
        rr, _ = pl.classify(P2)
        z = pl.base(P2)
        for r in np.unique(rr):
            if r >= 0:
                m = rr == r
                z[m] = pl.height(r, P2[m], noise)
        return z

    stone = mat("stone_smooth", p.stone_tint)
    sr = rng.fork("stones")
    # ------------------------------------------------------------------ kerb ring
    specs = []
    nk = max(12, int(round(2 * pi * (pl.Rc + pl.kw / 2) / 0.9)))
    gap = 0.005
    lens = np.array([sr.u(0.75, 1.25) for _ in range(nk)])
    cum = np.concatenate([[0.0], np.cumsum(lens)]) / lens.sum() * 2 * pi + sr.u(0, 2 * pi)
    for i in range(nk):
        a0, a1 = cum[i], cum[i + 1]
        specs.append((pl.Rc, pl.Rk, a0 + gap / pl.Rc, a1 - gap / pl.Rc, pl.zc + 0.026, pl.zc - 0.07, 0.012, True))
    kerb = _ring_stones("kerb_ring", specs, sr)
    assign(kerb, stone)
    uv_box(kerb)
    smooth(kerb, 35)
    paint(kerb, wear=lambda co, n: p.wear * 0.6 * facing((0, 0, 1))(co, n),
          special=lambda co, n: p.moss * 0.5 * np.clip(-co[:, 1] / pl.Rk, 0, 1) * (1 - facing((0, 0, 1))(co, n)))

    # ------------------------------------------------------------------ steps and dais
    z_dais = pl.zc
    if pl.steps:
        h = 0.15
        specs = []
        sd = p.step_depth
        for k in range(1, pl.nst):                      # treads, lowest first
            ro = pl.dais + (pl.nst - k) * sd
            ri = ro - sd - 0.08
            n_ = max(8, int(round(2 * pi * (ro - sd / 2) / 0.95)))
            o_ = sr.u(0, 2 * pi)
            for i in range(n_):
                a0, a1 = o_ + 2 * pi * i / n_, o_ + 2 * pi * (i + 1) / n_
                specs.append((ri, ro, a0 + gap / ro, a1 - gap / ro, pl.zc + k * h, pl.zc - 0.04, 0.014, False))
        z_dais = pl.zc + pl.nst * h
        r_out = pl.dais
        ring = 0
        while r_out > 0.75:
            w = 0.6 if ring == 0 else 0.55
            ri = max(0.45, r_out - w)
            if r_out - ri < 0.3:
                break
            n_ = max(6, int(round(2 * pi * (r_out - w / 2) / (0.95 if ring == 0 else 0.8))))
            o_ = sr.u(0, 2 * pi)
            for i in range(n_):
                a0, a1 = o_ + 2 * pi * i / n_, o_ + 2 * pi * (i + 1) / n_
                specs.append((ri, r_out, a0 + gap / r_out, a1 - gap / r_out, z_dais, pl.zc - 0.04,
                              0.016 if ring == 0 else 0.008, False))
            r_out = ri - 0.006
            ring += 1
        steps = _ring_stones("steps", specs, sr)
        cen_st = cylinder("dais_centre", radius=r_out, depth=z_dais - pl.zc + 0.04, loc=(0, 0, (z_dais + pl.zc - 0.04) / 2),
                          verts=16, bevel=0.006, segments=1)
        steps = join([steps, cen_st], name="steps")
        assign(steps, stone)
        uv_box(steps)
        smooth(steps, 35)

        def step_wear(co, n):
            up = facing((0, 0, 1))(co, n)
            rr = np.hypot(co[:, 0], co[:, 1])
            nose = np.zeros(len(co))
            for k in range(1, pl.nst + 1):
                ro = pl.dais + (pl.nst - k) * sd
                nose = np.maximum(nose, np.exp(-((rr - ro + 0.12) / 0.15) ** 2))
            return p.wear * np.clip(0.3 * up + 0.6 * nose * up, 0, 1)
        paint(steps, wear=step_wear, grime=lambda co, n: 0.35 * np.clip((pl.zc + 0.06 - co[:, 2]) / 0.06, 0, 1),
              special=lambda co, n: p.moss * 0.45 * np.clip(-co[:, 1] / pl.r_steps, 0, 1) * (1 - facing((0, 0, 1))(co, n)))

    # ------------------------------------------------------------------ bronze inlay strips
    if pl.strips:
        br = mat("bronze_aged")
        objs = [_strip(f"bronze_{i}", pts, cl, surf_z) for i, (pts, cl) in enumerate(pl.strips)]
        bronze = join(objs, name="bronze_strips")
        assign(bronze, br)
        uv_box(bronze)
        paint(bronze, wear=lambda co, n: 0.4 + 0.5 * p.wear)

    # ------------------------------------------------------------------ gully grates
    if pl.grates:
        iron = mat("iron_wrought")
        gobjs, sumps = [], []
        gl, gw = gs
        for gi, (c, t, li) in enumerate(pl.grates):
            z0 = float(surf_z(c[None, :])[0])
            ang = np.degrees(atan2(t[1], t[0]))
            fw = 0.045
            parts = [box("gf1", (gl, fw, 0.06), loc=(0, -(gw - fw) / 2, -0.03)),
                     box("gf2", (gl, fw, 0.06), loc=(0, (gw - fw) / 2, -0.03)),
                     box("gf3", (fw, gw - 2 * fw, 0.06), loc=(-(gl - fw) / 2, 0, -0.03)),
                     box("gf4", (fw, gw - 2 * fw, 0.06), loc=((gl - fw) / 2, 0, -0.03))]
            nbar = 7
            for b in range(nbar):
                x = -gl / 2 + fw + (gl - 2 * fw) * (b + 0.5) / nbar
                parts.append(box("gb", (0.022, gw - 2 * fw + 0.01, 0.045), loc=(x, 0, -0.0245)))
            parts.append(box("gbar", (gl - 2 * fw + 0.01, 0.03, 0.03), loc=(0, 0, -0.03)))
            g = join(parts, name=f"grate_{gi}")
            set_loc_rot(g, loc=(c[0], c[1], z0 + 0.001), rot=(0, 0, ang))
            gobjs.append(g)
            sp = box("sump", (gl, gw, 0.02), loc=(c[0], c[1], z0 - HOLE_D - 0.005), rot=(0, 0, ang))
            sumps.append(sp)
        grates = join(gobjs, name="grates")
        assign(grates, iron)
        uv_box(grates)
        paint(grates, special=0.5, grime=0.4)
        sump = join(sumps, name="sumps")
        assign(sump, M[EDGE])
        uv_box(sump)
        paint(sump, grime=1.0, special=1.0 * p.wet + 0.2)

    # ------------------------------------------------------------------ moss strips at north-facing fronts
    if p.moss > 0.05:
        mv, mf = [], []
        mr = rng.fork("moss")
        for li, (n, hh, kind, idx) in enumerate(pl.lines):
            if kind != "edge" or n[1] > -0.3:
                continue
            t = np.array([-n[1], n[0]])
            on = np.abs(pl.out_poly @ n - hh) < 1e-6
            pts = pl.out_poly[on]
            if len(pts) < 2:
                continue
            s = pts @ t
            s0, s1 = s.min() + 0.3, s.max() - 0.3
            if s1 - s0 < 1.0:
                continue
            k = int(ceil((s1 - s0) / 0.3))
            for j in range(k + 1):
                sj = s0 + (s1 - s0) * j / k
                pa = n * (hh - 0.005) + t * sj
                wv = p.moss * (0.06 + 0.22 * np.clip(0.5 + noise2(pa[None, :] * 1.0, 1.3)[0], 0, 1.2))
                pb = n * (hh - 0.005 - wv) + t * sj
                za, zb = surf_z(np.array([pa, pb]))
                bi = len(mv)
                mv += [(pa[0], pa[1], za + 0.004), (pb[0], pb[1], zb + 0.001)]
                if j > 0:
                    mf.append((bi - 2, bi, bi + 1, bi - 1))
        if mf:
            mo = mesh_object("moss_strip", mv, mf)
            recalc_normals(mo)
            assign(mo, mat("moss"))
            uv_planar(mo)

    # ------------------------------------------------------------------ leaves
    nlv = int(p.leaves * (2.0 * R * 2 * pi * 0.5 + 60))
    if nlv > 0:
        lrng = rng.fork("leaves")
        LP = []
        tries = 0
        while len(LP) < nlv and tries < nlv * 6:
            tries += 1
            kind = lrng.u()
            if kind < 0.55:                                  # gutter of the edge course
                li = int(lrng.u(0, len(pl.lines) - 1e-6))
                n, hh, kd_, _i = pl.lines[li]
                t = np.array([-n[1], n[0]])
                q = n * (hh - lrng.u(0.15, 0.95)) + t * lrng.u(-R, R)
            elif kind < 0.8:                                 # round the kerb ring / steps
                a = lrng.u(0, 2 * pi)
                rr = pl.Rk + lrng.u(0.0, 0.6) if lrng.chance(0.6) else (pl.r_steps + lrng.u(0.02, 0.3) if pl.steps else lrng.u(0.5, pl.Rc))
                q = np.array([rr * cos(a), rr * sin(a)])
            else:                                            # scattered on the lamp ring
                a = lrng.u(0, 2 * pi)
                rr = (pl.lamp_ring or 0.6 * R) + lrng.u(-0.6, 0.6)
                q = np.array([rr * cos(a), rr * sin(a)])
            LP.append(q)
        LP = np.array(LP)
        rr_, _ = pl.classify(LP)
        LP = LP[rr_ >= 0]
        zs = surf_z(LP)
        lv, lf, luv = [], [], []
        for q, z in zip(LP, zs):
            if pl.steps and np.hypot(*q) < pl.r_steps:
                continue
            s = lrng.u(0.06, 0.11)
            a = lrng.u(0, 2 * pi)
            u = np.array([cos(a), sin(a)]) * s
            v = np.array([-u[1], u[0]]) * 0.45
            curl = lrng.u(0.004, 0.012)
            bi = len(lv)
            z = z + 0.003
            lv += [(*(q - u), z + curl * 0.5), (*(q - v), z), (*(q + u), z + curl), (*(q + v), z), (*(q), z + curl * 0.8)]
            lf += [(bi, bi + 1, bi + 4), (bi + 1, bi + 2, bi + 4), (bi + 2, bi + 3, bi + 4), (bi + 3, bi, bi + 4)]
            U = [(0.125, 0.0), (0.0, 0.125), (0.125, 0.25), (0.25, 0.125), (0.125, 0.125)]
            for f in ((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)):
                luv.append(np.array([U[i] for i in f]))
        if lf:
            lo = _mesh_with_uv("leaves", lv, lf, luv)
            assign(lo, mat("leaf", p.leaf_tint))
            paint(lo, grime=0.3)

    # ------------------------------------------------------------------ sockets for the layout
    socket("landmark", "attach", (0, 0, z_dais), role="landmark", radius=round(pl.dais if pl.steps else pl.Rc, 3))
    for i, a in enumerate(pl.walk_dirs):
        u = np.array([cos(a), sin(a)])
        if pl.lamp_ring:
            v = np.array([-u[1], u[0]])
            for sgn in (-1, 1):
                q = u * pl.lamp_ring + v * sgn * (pl.hb + 0.7)
                socket(f"lamp_{i}_{'l' if sgn > 0 else 'r'}", "attach", (q[0], q[1], float(surf_z(q[None])[0])), role="lamp")
    if pl.lamp_ring:
        dirs = pl.walk_dirs if pl.walk_dirs else [pi / 2 + 2 * pi * i / 8 for i in range(8)]
        for i, a in enumerate(dirs):
            b = dirs[(i + 1) % len(dirs)]
            ph = a + _wrap(b - a) / 2 if len(dirs) > 1 else a + pi
            q = np.array([cos(ph), sin(ph)]) * pl.lamp_ring
            socket(f"bench_{i}", "attach", (q[0], q[1], float(surf_z(q[None])[0])), (0, 0, np.degrees(ph) - 90.0), role="bench")
    for i in sorted(pl.mouth_set):
        a = pl.alpha[i]
        q = np.array([cos(a), sin(a)]) * pl.d_mouth
        socket(f"avenue_{i}", "attach", (q[0], q[1], 0.0), (0, 0, np.degrees(a) + 90.0), role="avenue", width=round(pl.mouth, 3))
    print("DBG Rc %.2f Rk %.2f bands %s lamp %s dais %.2f r_steps %.2f zc %.3f z_dais %.3f d_mouth %.3f mouth %.2f walk %.2f"
          % (pl.Rc, pl.Rk, [round(b, 2) for b in pl.bands], pl.lamp_ring and round(pl.lamp_ring, 2), pl.dais,
             pl.r_steps, pl.zc, z_dais, pl.d_mouth, pl.mouth, pl.ww))
