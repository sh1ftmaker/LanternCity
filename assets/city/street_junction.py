"""Street junction plate: the piece of street surface where up to four streets (n / e / s / w arms) meet, for a
radial-concentric old town. The plate outline follows the building lines: every existing arm ends in a clean
vertical butt cut at its reach, and between two neighbouring arms the block corner is the intersection of their
facing building lines (a straight building line where the arms are opposite or nearly so). Inside, the outline
is split by constrained Delaunay triangulation into a cambered sett carriageway (cambers of the arms blended into
a flat crown in the middle, gutters at -kerb, shallow low spots at the gully grates), flagged pavements falling
1.5 % to the kerb, and shared-surface lanes paved wall to wall and dished to their centre line. Only the
kerbs carry modelled detail: individually cut granite stones with a bull nose, battered face and eased ends,
following the kerb line round each corner as radius stones; where a kerbed street meets a lane the kerb turns
into the lane mouth and dies flush, with a flush granite course across the mouth. Optional flag crossing bands
with granite borders, a radial sett rosette or a large cast-iron cover in the middle, cast-iron gully grates
over dark pits at the corners, wheel polish, puddles, moss and leaves in the kerb foot. The plate is closed by
a vertical skirt down to z = -0.35 (no bottom). z = 0 is the pavement at the building lines.
"""
from tk import *
import math
from collections import defaultdict
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

META = {"name": "Street junction plate", "class": "ground", "mount": "ground", "allow_below_ground": True,
        "tri_budget": 24000, "focus": [3.0, 3.0, -0.08]}

_GROUND = ["sett_basalt", "cobble_granite", "flagstone_york"]
PARAMS = {
    "sweep": {"default": 0.0, "min": 0.0, "max": 30.0, "desc": "deg: the e / w arms are swept back towards -Y (ring street bending at a radial avenue)"},
    "n_width": {"default": 10.0, "min": 0.0, "max": 20.0, "desc": "north arm (+Y): building line to building line (m), 0 = no arm"},
    "n_carriage": {"default": 5.5, "min": 2.0, "max": 20.0, "desc": "north arm carriageway width (m); >= width = shared-surface lane"},
    "n_reach": {"default": 0.0, "min": 0.0, "max": 40.0, "desc": "north arm cut distance from the origin (m), 0 = auto"},
    "e_width": {"default": 10.0, "min": 0.0, "max": 20.0, "desc": "east arm (cos t, -sin t): width (m), 0 = no arm"},
    "e_carriage": {"default": 5.5, "min": 2.0, "max": 20.0, "desc": "east arm carriageway width (m)"},
    "e_reach": {"default": 0.0, "min": 0.0, "max": 40.0, "desc": "east arm reach (m), 0 = auto"},
    "s_width": {"default": 10.0, "min": 0.0, "max": 20.0, "desc": "south arm (-Y): width (m), 0 = no arm"},
    "s_carriage": {"default": 5.5, "min": 2.0, "max": 20.0, "desc": "south arm carriageway width (m)"},
    "s_reach": {"default": 0.0, "min": 0.0, "max": 40.0, "desc": "south arm reach (m), 0 = auto"},
    "w_width": {"default": 10.0, "min": 0.0, "max": 20.0, "desc": "west arm (-cos t, -sin t): width (m), 0 = no arm"},
    "w_carriage": {"default": 5.5, "min": 2.0, "max": 20.0, "desc": "west arm carriageway width (m)"},
    "w_reach": {"default": 0.0, "min": 0.0, "max": 40.0, "desc": "west arm reach (m), 0 = auto"},
    "kerb": {"default": 0.12, "min": 0.06, "max": 0.25, "desc": "gutter depth below the building-line pavement level (m)"},
    "crown": {"default": 0.06, "min": 0.0, "max": 0.15, "desc": "carriageway camber rise at the centre line (m)"},
    "corner_radius": {"default": 1.5, "min": 0.3, "max": 6.0, "desc": "kerb fillet radius at the block corners (m, clamped to the pavements)"},
    "kerb_width": {"default": 0.25, "min": 0.15, "max": 0.4, "desc": "granite kerb stone width (m)"},
    "carriage": {"default": "sett_basalt", "choices": _GROUND, "desc": "carriageway / lane paving material"},
    "pavement": {"default": "flagstone_york", "choices": _GROUND, "desc": "pavement paving material"},
    "crossings": {"default": True, "desc": "flag crossing band with granite borders across each kerbed arm, just inside its cut"},
    "crossing_width": {"default": 2.0, "min": 1.0, "max": 4.0, "desc": "crossing band width (m)"},
    "centre": {"default": "none", "choices": ["none", "rosette", "cover"], "desc": "feature in the middle of the junction"},
    "gullies": {"default": True, "desc": "cast-iron gully grate at the low point of each kerbed corner"},
    "wet": {"default": 0.6, "min": 0.0, "max": 1.0, "desc": "rain: gloss and puddles in the low spots"},
    "wear": {"default": 0.5, "min": 0.0, "max": 1.0, "desc": "wheel polish, worn kerb noses"},
    "moss": {"default": 0.4, "min": 0.0, "max": 1.0, "desc": "moss in the kerb foot and pavement joints"},
    "leaves": {"default": 0.4, "min": 0.0, "max": 1.0, "desc": "fallen leaves in the kerb foot and at the gullies"},
    "granite": {"default": "#a19f9a", "desc": "kerb / accent granite tint"},
    "leaf_tint": {"default": "#8f5f2a", "desc": "leaf colour"},
}
VARIANTS = {
    "avenue_cross": {"n_width": 14.0, "n_carriage": 7.0, "s_width": 14.0, "s_carriage": 7.0, "centre": "rosette",
                     "n_reach": 10.0, "s_reach": 10.0, "e_reach": 9.5, "w_reach": 9.5, "wet": 0.85, "seed": 3},
    "tee_lane": {"e_width": 0.0, "w_width": 6.0, "w_carriage": 6.0, "n_reach": 8.0, "s_reach": 8.0, "w_reach": 7.0,
                 "moss": 0.7, "leaves": 0.7, "seed": 5},
    "ring_sweep": {"n_width": 14.0, "n_carriage": 7.0, "s_width": 14.0, "s_carriage": 7.0, "sweep": 22.5,
                   "centre": "cover", "n_reach": 10.0, "seed": 7},
    "ring_tee_sweep": {"n_width": 14.0, "n_carriage": 7.0, "s_width": 0.0, "sweep": 22.5, "n_reach": 10.0,
                       "e_reach": 10.0, "w_reach": 10.0, "corner_radius": 2.5, "wet": 0.4, "seed": 9},
    "lane_cross": {"n_width": 6.0, "n_carriage": 6.0, "e_width": 6.0, "e_carriage": 6.0, "s_width": 6.0,
                   "s_carriage": 6.0, "w_width": 6.0, "w_carriage": 6.0, "carriage": "cobble_granite",
                   "n_reach": 5.5, "e_reach": 5.5, "s_reach": 5.5, "w_reach": 5.5, "moss": 0.8, "seed": 11},
    "bend": {"s_width": 0.0, "w_width": 0.0, "n_reach": 9.0, "e_reach": 9.0, "corner_radius": 3.0,
             "leaves": 0.9, "wet": 0.3, "seed": 13},
}

FALL = 0.015        # pavement cross-fall towards the kerb
DISH = 0.05         # shared-surface lane: dish at the centre line
RAMP = 1.5          # carriageway rising to a lane mouth over this length (m)
GDEP = 0.018        # gully low spot depth (m)
SKIRT = -0.35
TAU = 2.0 * math.pi


# ----------------------------------------------------------------------------------------- small 2D helpers
class _Arm:
    pass


def _unit(v):
    n = float(math.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.zeros(2)


def _perp(v):
    return np.array([-v[1], v[0]], dtype=float)


def _rperp(v):
    return np.array([v[1], -v[0]], dtype=float)


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _isect(p, d, q, e):
    """p + s d = q + t e -> (s, t) or None."""
    det = d[0] * (-e[1]) + e[0] * d[1]
    if abs(det) < 1e-9:
        return None
    rx, ry = q[0] - p[0], q[1] - p[1]
    return (rx * (-e[1]) + e[0] * ry) / det, (d[0] * ry - d[1] * rx) / det


def _segdist(P, SA, SB):
    P = np.asarray(P, float).reshape(-1, 2)
    if len(SA) == 0:
        return np.full(len(P), 1e9)
    AB = SB - SA
    L2 = np.maximum((AB ** 2).sum(1), 1e-18)
    out = np.empty(len(P))
    for c in range(0, len(P), 1024):
        Q = P[c:c + 1024]
        t = np.clip(((Q[:, None, :] - SA[None]) * AB[None]).sum(2) / L2[None], 0.0, 1.0)
        C = SA[None] + t[..., None] * AB[None]
        out[c:c + 1024] = ((Q[:, None, :] - C) ** 2).sum(2).min(1)
    return np.sqrt(out)


def _pip(P, poly):
    P = np.asarray(P, float).reshape(-1, 2)
    x, y = P[:, 0], P[:, 1]
    V = np.asarray(poly, float)
    inside = np.zeros(len(P), bool)
    for i in range(len(V)):
        x1, y1 = V[i]
        x2, y2 = V[(i + 1) % len(V)]
        if y1 == y2:
            continue
        cond = (y1 > y) != (y2 > y)
        xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (x < xi)
    return inside


def _ss(e0, e1, x):
    if e1 - e0 < 1e-9:
        return (x >= e1).astype(float)
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _noise(seed):
    r = np.random.RandomState(int(seed) & 0x7fffffff)
    D = r.normal(size=(9, 2))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    PH = r.uniform(0, TAU, 9)

    def f(P, scale):
        P = np.asarray(P, float)[:, :2]
        out = np.zeros(len(P))
        tot = 0.0
        for o in range(3):
            for k in range(3):
                i = o * 3 + k
                amp = 0.5 ** o
                out += amp * np.sin((P @ D[i]) * (TAU / scale) * (2.03 ** o) + PH[i])
                tot += amp
        return np.clip(0.5 + 0.5 * out / (tot * 0.55), 0.0, 1.0)
    return f


def _segs(pts, closed):
    P = np.asarray(pts, float)
    if closed:
        return P, np.roll(P, -1, axis=0)
    return P[:-1], P[1:]


def _resample(pts, closed, step):
    P = [np.asarray(q, float) for q in pts]
    out = []
    m = len(P)
    for j in range(m if closed else m - 1):
        a, b = P[j], P[(j + 1) % m]
        st = step(j) if callable(step) else step
        k = max(1, int(math.ceil(float(np.hypot(*(b - a))) / st)))
        for q in range(k):
            out.append(a + (b - a) * (q / k))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def _fillet_chain(V, R, rmin_right=0.0, margin=0.05):
    """Polyline V with fillet radius R[i] at the interior vertices -> (dense points, arcs)."""
    V = [np.asarray(v, float) for v in V]
    n = len(V)
    tl, rad = [0.0] * n, [0.0] * n
    for i in range(1, n - 1):
        d1, d2 = _unit(V[i - 1] - V[i]), _unit(V[i + 1] - V[i])
        A = math.acos(max(-1.0, min(1.0, float(d1 @ d2))))
        if math.pi - A < math.radians(0.5) or R[i] <= 0:
            continue
        r = R[i]
        if _cross(V[i] - V[i - 1], V[i + 1] - V[i]) < 0:
            r = max(r, rmin_right)
        rad[i], tl[i] = r, r / math.tan(0.5 * A)
    for i in range(1, n - 1):
        if tl[i] <= 0:
            continue
        L1, L2 = float(np.hypot(*(V[i] - V[i - 1]))), float(np.hypot(*(V[i + 1] - V[i])))
        a1 = L1 - margin if i - 1 == 0 else 0.5 * L1
        a2 = L2 - margin if i + 1 == n - 1 else 0.5 * L2
        f = min(1.0, max(a1, 0.0) / tl[i], max(a2, 0.0) / tl[i])
        tl[i] *= f
        rad[i] *= f
    pts, arcs = [V[0]], []

    def add(q):
        if float(np.hypot(*(q - pts[-1]))) > 1e-7:
            pts.append(q)
    for i in range(1, n - 1):
        if tl[i] < 1e-5:
            add(V[i])
            continue
        d1, d2 = _unit(V[i - 1] - V[i]), _unit(V[i + 1] - V[i])
        A = math.acos(max(-1.0, min(1.0, float(d1 @ d2))))
        T1, T2 = V[i] + d1 * tl[i], V[i] + d2 * tl[i]
        C = V[i] + _unit(d1 + d2) * rad[i] / math.sin(0.5 * A)
        a0 = math.atan2(*(T1 - C)[::-1])
        a1 = math.atan2(*(T2 - C)[::-1])
        da = (a1 - a0 + math.pi) % TAU - math.pi
        k = max(2, int(math.ceil(abs(da) / math.radians(6.0))))
        add(T1)
        for j in range(1, k):
            ang = a0 + da * j / k
            add(C + rad[i] * np.array([math.cos(ang), math.sin(ang)]))
        add(T2)
        am = a0 + 0.5 * da
        arcs.append({"T1": T1, "T2": T2, "C": C, "R": rad[i], "da": da,
                     "turn": -1 if _cross(V[i] - V[i - 1], V[i + 1] - V[i]) < 0 else 1,
                     "mid": C + rad[i] * np.array([math.cos(am), math.sin(am)])})
    add(V[-1])
    return pts, arcs


def _densify(pts, step):
    out = [np.asarray(pts[0], float)]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(math.ceil(float(np.hypot(*(b - a))) / step)))
        for j in range(1, k + 1):
            out.append(a + (b - a) * (j / k))
    return np.array(out)


def _frame(P):
    """Arc length, right normals (with miter scale) of a polyline."""
    seg = P[1:] - P[:-1]
    L = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-12)
    T = seg / L[:, None]
    S = np.concatenate([[0.0], np.cumsum(L)])
    N = np.zeros_like(P)
    for i in range(len(P)):
        if i == 0:
            N[i] = _rperp(T[0])
        elif i == len(P) - 1:
            N[i] = _rperp(T[-1])
        else:
            t = _unit(T[i - 1] + T[i])
            nn = _rperp(t)
            N[i] = nn / max(0.35, float(nn @ _rperp(T[i - 1])))
    return S, N


def _at(ch, s):
    S, P, N = ch["S"], ch["P"], ch["N"]
    s = min(max(s, 0.0), S[-1])
    i = int(np.searchsorted(S, s, side="right"))
    i = min(max(i, 1), len(S) - 1)
    f = (s - S[i - 1]) / max(S[i] - S[i - 1], 1e-12)
    return P[i - 1] + (P[i] - P[i - 1]) * f, _unit(P[i] - P[i - 1]), N[i - 1] + (N[i] - N[i - 1]) * f


# ----------------------------------------------------------------------------------------- mesh accumulator
class _Acc:
    def __init__(self, name):
        self.name = name
        self.V, self.F, self.UV, self.n = [], [], [], 0

    def add(self, verts, faces, uvs):
        V = np.asarray(verts, float).reshape(-1, 3)
        for f, uv in zip(faces, uvs):
            self.F.append(tuple(int(i) + self.n for i in f))
            self.UV.append(np.asarray(uv, float).reshape(-1, 2))
        self.V.append(V)
        self.n += len(V)

    def tris(self):
        return sum(len(f) - 2 for f in self.F)

    def build(self, material, angle=45.0):
        if self.n == 0 or not self.F:
            return None
        V = np.vstack(self.V)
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
        if angle:
            smooth(obj, angle)
        else:
            flat(obj)
        return obj


def _strip(acc, path, W, DZ, zfun, ease=0.0, ease_dz=0.0, cut0=False, cut1=False, closed=False,
           uvoff=(0.0, 0.0), scale_fn=None):
    """Loft a cross-section (w across to the right of the path, dz above zfun) along a 2D path.
    Ends are capped (not for closed paths); `ease` insets the end rings (eased arrises)."""
    P = np.asarray(path, float)
    if closed:
        P = np.vstack([P, P[:1]])
    if len(P) < 2:
        return
    S, N = _frame(P)
    if closed:
        n0 = _rperp(_unit(_unit(P[1] - P[0]) + _unit(P[-1] - P[-2])))
        N[0] = N[-1] = n0
    Ltot = S[-1]
    if Ltot < 1e-4:
        return
    ch = {"S": S, "P": P, "N": N}
    st = [0.0]
    e = min(ease, 0.25 * Ltot)
    if e > 0 and not cut0 and not closed:
        st.append(e)
    st += [s for s in S[1:-1] if st[-1] + 0.004 < s < Ltot - max(e, 0.0) - 0.004]
    if e > 0 and not cut1 and not closed:
        st.append(Ltot - e)
    st.append(Ltot)
    W = np.asarray(W, float)
    DZ = np.asarray(DZ, float)
    wc = 0.5 * (W.min() + W.max())
    span = max(W.max() - W.min(), 1e-6)
    top = DZ > DZ.min() + 1e-6
    rings = []
    for q, s in enumerate(st):
        p, t, nn = _at(ch, s)
        Wq, DZq = W.copy(), DZ.copy()
        shrink = e > 0 and ((q == 0 and not cut0) or (q == len(st) - 1 and not cut1)) and not closed
        if shrink:
            Wq = wc + (W - wc) * max(0.2, 1.0 - 2.0 * e / span)
            DZq = np.where(top, DZ - ease_dz, DZ)
        if scale_fn is not None:
            k = scale_fn(s / Ltot)
            Wq = wc + (Wq - wc) * k
            DZq = DZq * k
        XY = p[None, :] + Wq[:, None] * nn[None, :]
        Z = zfun(XY) + DZq
        rings.append(np.column_stack([XY, Z]))
    m = len(W)
    verts = np.vstack(rings)
    vcum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(W), np.diff(DZ)))])
    faces, uvs = [], []
    ou, ov = uvoff
    for i in range(len(rings) - 1):
        for j in range(m - 1):
            a, b = i * m + j, i * m + j + 1
            c, d = (i + 1) * m + j + 1, (i + 1) * m + j
            faces.append((a, b, c, d))
            uvs.append([(st[i] + ou, vcum[j] + ov), (st[i] + ou, vcum[j + 1] + ov),
                        (st[i + 1] + ou, vcum[j + 1] + ov), (st[i + 1] + ou, vcum[j] + ov)])
    if not closed:
        for (i, rev) in ((0, True), (len(rings) - 1, False)):
            idx = [i * m + j for j in range(m)]
            if rev:
                idx = idx[::-1]
            faces.append(tuple(idx))
            uvs.append([(verts[k][0] + verts[k][1] * 0.37 + ou, verts[k][2] + ov) for k in idx])
    acc.add(verts, faces, uvs)


# ----------------------------------------------------------------------------------------- build
def build(p, rng):
    kerb, crown = float(p.kerb), float(p.crown)
    wet, wear, mossy, leafy = float(p.wet), float(p.wear), float(p.moss), float(p.leaves)
    t = math.radians(float(p.sweep))
    angs = {"n": 0.5 * math.pi, "e": -t, "s": -0.5 * math.pi, "w": math.pi + t}
    widths = {k: float(p[k + "_width"]) for k in "nesw"}
    if sum(1 for k in "nesw" if widths[k] >= 1.0) < 2:
        for k in ("n", "s"):
            if widths[k] < 1.0:
                widths[k] = 10.0
        print("DBG fewer than two arms: n / s forced on")
    arms = []
    for k in "nesw":
        W = widths[k]
        if W < 1.0:
            continue
        A = _Arm()
        A.k = k
        A.th = angs[k] % TAU
        A.a = np.array([math.cos(angs[k]), math.sin(angs[k])])
        A.l = _perp(A.a)
        A.W = W
        A.h = 0.5 * W
        C = float(p[k + "_carriage"])
        A.lane = C >= W - 0.7                      # a pavement under 0.35 m is no pavement: shared surface
        A.hc = A.h if A.lane else 0.5 * C
        A.pw = A.h - A.hc
        A.reach_in = float(p[k + "_reach"])
        A.Sc = 0.0
        A.M = None
        arms.append(A)
    arms.sort(key=lambda A: A.th)
    n = len(arms)
    kerbed = [A for A in arms if not A.lane]
    lanes = [A for A in arms if A.lane]
    kw = min(float(p.kerb_width), min(0.5 * A.pw for A in kerbed)) if kerbed else 0.0

    # ---------------------------------------------------------------- outline: corners, reaches
    def corner_of(A, B, hA, hB):
        gap = (B.th - A.th) % TAU
        if abs(gap - math.pi) < math.radians(1.0):
            return None
        r_ = _isect(hA * A.l, A.a, -hB * B.l, B.a)
        if r_ is None:
            return None
        P = hA * A.l + r_[0] * A.a
        if float(np.hypot(*P)) > 3.0 * max(A.W, B.W):
            return None
        return P

    corners = [corner_of(arms[i], arms[(i + 1) % n], arms[i].h, arms[(i + 1) % n].h) for i in range(n)]
    for i, A in enumerate(arms):
        auto = A.h
        for c in (corners[i - 1], corners[i]):
            if c is not None:
                auto = max(auto, float(c @ A.a))
        A.auto = auto
        A.r = auto if A.reach_in <= 0 else max(A.reach_in, auto)
        if 0 < A.reach_in < auto - 1e-6:
            print("DBG reach %s %.3f < auto %.3f: clamped" % (A.k, A.reach_in, auto))
    O, Otype = [], []
    for i, A in enumerate(arms):
        O.append(A.r * A.a - A.h * A.l)
        Otype.append("cut")
        O.append(A.r * A.a + A.h * A.l)
        Otype.append("wall")
        if corners[i] is not None:
            O.append(corners[i])
            Otype.append("wall")
    O = np.array(O)
    OA, OB = _segs(O, True)
    isw = np.array([tt == "wall" for tt in Otype])
    WA, WB = OA[isw], OB[isw]
    CA, CB = OA[~isw], OB[~isw]

    # ---------------------------------------------------------------- kerb lines (face chains)
    R0 = float(p.corner_radius)
    chains = [None] * n
    for i in range(n):
        A, B = arms[i], arms[(i + 1) % n]
        if A.lane and B.lane:
            continue
        hkA = A.h - kw if A.lane else A.hc
        hkB = B.h - kw if B.lane else B.hc
        PA = A.r * A.a + hkA * A.l
        PB = B.r * B.a - hkB * B.l
        V = None
        if corners[i] is not None:
            r_ = _isect(hkA * A.l, A.a, -hkB * B.l, B.a)
            if r_ is not None:
                V = hkA * A.l + r_[0] * A.a
        Rin = max(R0, kw + 0.1)
        if V is not None:
            verts, radii = [PA, V, PB], [0.0, Rin, 0.0]
        else:
            d = 0.5 * min(max(1.5, 4.0 * abs(hkA - hkB)), 0.9 * min(A.r, B.r))
            verts = [PA, d * A.a + hkA * A.l, d * B.a - hkB * B.l, PB]
            radii = [0.0, max(3.0, Rin), max(3.0, Rin), 0.0]
        scale = 1.0
        for it in range(12):
            pts, arcs = _fillet_chain(verts, [r * scale for r in radii], rmin_right=kw + 0.06)
            trimA = trimB = None
            if A.lane and arcs:
                sT = float(arcs[0]["T1"] @ A.a)
                s_t = max(sT, float(corners[i] @ A.a)) if corners[i] is not None else sT
                s_t = min(s_t, A.r)
                k0 = int(np.argmin([np.hypot(*(q - arcs[0]["T1"])) for q in pts]))
                pts = ([s_t * A.a + hkA * A.l] if s_t > sT + 1e-4 else []) + pts[k0:]
                trimA = s_t
            if B.lane and arcs:
                sT = float(arcs[-1]["T2"] @ B.a)
                s_t = max(sT, float(corners[i] @ B.a)) if corners[i] is not None else sT
                s_t = min(s_t, B.r)
                k1 = int(np.argmin([np.hypot(*(q - arcs[-1]["T2"])) for q in pts]))
                pts = pts[:k1 + 1] + ([s_t * B.a - hkB * B.l] if s_t > sT + 1e-4 else [])
                trimB = s_t
            P = _densify(pts, 0.3)
            S, N = _frame(P)
            back = P + N * kw
            if A.lane or B.lane:
                break
            clear = float(_segdist(back, WA, WB).min())
            if clear >= min(0.5, 0.5 * (min(A.pw, B.pw) - kw)) or scale < 0.05:
                break
            scale *= 0.8
        for arc in arcs:
            arc["s0"] = float(S[int(np.argmin(np.hypot(*(P - arc["T1"]).T)))])
            arc["s1"] = float(S[int(np.argmin(np.hypot(*(P - arc["T2"]).T)))])
            arc["sm"] = float(S[int(np.argmin(np.hypot(*(P - arc["mid"]).T)))])
        dv = np.diff(P, axis=0)
        hd = np.arctan2(dv[:, 1], dv[:, 0])
        turn = np.abs((np.diff(hd) + math.pi) % TAU - math.pi)
        ch = {"P": P, "S": S, "N": N, "back": back, "arcs": arcs, "A": A, "B": B,
              "Sturn": [float(S[j + 1]) for j in np.nonzero(turn > math.radians(0.3))[0]],
              "cutA": abs(float(P[0] @ A.a) - A.r) < 1e-6, "cutB": abs(float(P[-1] @ B.a) - B.r) < 1e-6,
              "trimA": trimA, "trimB": trimB}
        if A.lane and trimA is not None and abs(trimA - A.r) < 1e-6:
            ch["cutA"] = True
        if B.lane and trimB is not None and abs(trimB - B.r) < 1e-6:
            ch["cutB"] = True
        chains[i] = ch
        # inner end of the straight kerb along each arm
        sa = float(arcs[0]["T1"] @ A.a) if arcs else float(verts[1] @ A.a)
        sb = float(arcs[-1]["T2"] @ B.a) if arcs else float(verts[-2] @ B.a)
        A.Sc = max(A.Sc, sa)
        B.Sc = max(B.Sc, sb)
    for i, A in enumerate(arms):
        for c in (corners[i - 1], corners[i]):
            if c is not None:
                A.Sc = max(A.Sc, float(c @ A.a))
    # lane mouths
    for i, A in enumerate(arms):
        if not A.lane:
            continue
        cands = [A.h]
        chL, chR = chains[i], chains[i - 1]
        if chL is not None and chL["trimA"] is not None:
            cands.append(chL["trimA"])
        elif corners[i] is not None:
            cands.append(float(corners[i] @ A.a))
        if chR is not None and chR["trimB"] is not None:
            cands.append(chR["trimB"])
        elif corners[i - 1] is not None:
            cands.append(float(corners[i - 1] @ A.a))
        A.M = min(max(cands) + 0.1, A.r - 0.35)
        A.Sc = A.M
    for A in arms:
        A.Sc = min(A.Sc, A.r)
        A.hi = min(A.r, A.Sc + 1.0)
        A.lo = max(0.0, min(A.Sc, A.hi - 0.3))

    live = [ch for ch in chains if ch is not None]
    KA = np.vstack([ch["P"][:-1] for ch in live]) if live else np.zeros((0, 2))
    KB = np.vstack([ch["P"][1:] for ch in live]) if live else np.zeros((0, 2))
    KbA = np.vstack([ch["back"][:-1] for ch in live]) if live else np.zeros((0, 2))
    KbB = np.vstack([ch["back"][1:] for ch in live]) if live else np.zeros((0, 2))

    # ---------------------------------------------------------------- carriageway / kerb-back polygons
    K, Kb = [], []

    def push(L, q):
        q = np.asarray(q, float)
        if not L or float(np.hypot(*(L[-1] - q))) > 1e-7:
            L.append(q)
    for i, A in enumerate(arms):
        hcut = A.h if A.lane else A.hc
        hbcut = A.h if A.lane else A.hc + kw
        push(K, A.r * A.a - hcut * A.l)
        push(K, A.r * A.a + hcut * A.l)
        push(Kb, A.r * A.a - hbcut * A.l)
        push(Kb, A.r * A.a + hbcut * A.l)
        ch = chains[i]
        if ch is None:
            if corners[i] is not None:
                push(K, corners[i])
                push(Kb, corners[i])
            continue
        if A.lane and ch["trimA"] is not None:
            push(K, ch["back"][0])
        for q in ch["P"]:
            push(K, q)
        for q in ch["back"]:
            push(Kb, q)
        if ch["B"].lane and ch["trimB"] is not None:
            push(K, ch["back"][-1])
    for L in (K, Kb):
        if len(L) > 2 and float(np.hypot(*(L[0] - L[-1]))) < 1e-7:
            L.pop()
    K, Kb = np.array(K), np.array(Kb)

    # ---------------------------------------------------------------- features
    gullies = []
    GL, GW = 0.56, 0.36
    if p.gullies:
        for ch in live:
            if ch["A"].lane or ch["B"].lane:
                continue
            rights = [a for a in ch["arcs"] if a["turn"] < 0]
            s_g = None
            if rights:
                arc = max(rights, key=lambda a: abs(a["da"]) * a["R"])
                s_g = arc["sm"]
            elif ch["S"][-1] > 5.0:
                s_g = 0.5 * ch["S"][-1]
            if s_g is None:
                continue
            q, tt, nn = _at(ch, s_g)
            nu = _unit(nn)
            sag = 0.0
            for a in ch["arcs"]:
                if a["turn"] > 0 and a["s0"] - 0.3 <= s_g <= a["s1"] + 0.3:
                    sag = a["R"] - math.sqrt(max(a["R"] ** 2 - (0.5 * GL) ** 2, 0.0))
            c = q - nu * (0.045 + sag + 0.5 * GW)
            gullies.append({"c": c, "t": tt, "nc": -nu})
        if not kerbed and p.centre == "none":
            gullies.append({"c": np.zeros(2), "t": arms[0].a.copy(), "nc": arms[0].l.copy()})
    holes = []
    for g in gullies:
        c, tt, nc = g["c"], g["t"], g["nc"]
        holes.append(np.array([c - tt * GL / 2 - nc * GW / 2, c + tt * GL / 2 - nc * GW / 2,
                               c + tt * GL / 2 + nc * GW / 2, c - tt * GL / 2 + nc * GW / 2]))
    origin = np.zeros((1, 2))
    d0 = float(_segdist(origin, KA, KB)[0]) if live else float(_segdist(origin, WA, WB)[0])
    rosette_R = cover_R = 0.0
    if p.centre == "rosette":
        rosette_R = min(1.9, d0 - 0.9)
        if rosette_R < 0.8:
            rosette_R = 0.0
    elif p.centre == "cover":
        cover_R = min(0.62, d0 - 0.7)
        if cover_R < 0.35:
            cover_R = 0.0
        else:
            holes.append(np.array([[(cover_R + 0.06) * math.cos(a), (cover_R + 0.06) * math.sin(a)]
                                   for a in np.linspace(0, TAU, 36, endpoint=False)]))
    bands = []
    if p.crossings:
        bw = float(p.crossing_width)
        for A in kerbed:
            s_out = A.r - 0.3
            s_in = max(s_out - bw, A.Sc - 0.3)
            if s_out - s_in >= 1.0:
                bands.append({"A": A, "s0": s_in, "s1": s_out,
                              "poly": np.array([s_in * A.a - A.h * A.l, s_out * A.a - A.h * A.l,
                                                s_out * A.a + A.h * A.l, s_in * A.a + A.h * A.l])})

    # ---------------------------------------------------------------- height functions
    def zc(P):
        P = np.asarray(P, float).reshape(-1, 2)
        if live:
            dk = _segdist(P, KA, KB)
            num, den = np.zeros(len(P)), np.zeros(len(P))
            for A in kerbed:
                s = np.maximum(P @ A.a, 0.0)
                w = 1.0 / (((P - s[:, None] * A.a) ** 2).sum(1) + 1.0) ** 2
                num += w * A.hc
                den += w
            x = np.clip(dk / (num / den), 0.0, 1.0)
            z = -kerb + crown * (2.0 * x - x * x)
            for L in lanes:
                s, u = P @ L.a, P @ L.l
                lam = _ss(L.M - RAMP, L.M, s) * (1.0 - _ss(L.h, L.h + 0.4, np.abs(u)))
                zl = -DISH * (1.0 - np.clip(np.abs(u) / L.h, 0.0, 1.0))
                z = z + (zl - z) * lam
        else:
            dw = _segdist(P, WA, WB)
            num, den = np.zeros(len(P)), np.zeros(len(P))
            for A in arms:
                s = np.maximum(P @ A.a, 0.0)
                w = 1.0 / (((P - s[:, None] * A.a) ** 2).sum(1) + 1.0) ** 2
                num += w * A.h
                den += w
            z = -DISH * np.clip(dw / (num / den), 0.0, 1.0)
        for A in arms:
            s, u = P @ A.a, P @ A.l
            m = _ss(A.lo, A.hi, s) * (1.0 - _ss(A.hc, A.hc + 0.3, np.abs(u)))
            if A.lane:
                za = -DISH * (1.0 - np.clip(np.abs(u) / A.h, 0.0, 1.0))
            else:
                za = -kerb + crown * (1.0 - np.clip(u / A.hc, -1.0, 1.0) ** 2)
            z = z + (za - z) * m
        if gullies:
            fade = np.clip(_segdist(P, CA, CB) / 0.8, 0.0, 1.0)
            for g in gullies:
                z = z - GDEP * np.exp(-((P - g["c"]) ** 2).sum(1) / 0.42) * fade
        return z

    def zp(P):
        return -FALL * _segdist(P, WA, WB)

    # contract check: carriageway / lane profile at every cut
    for A in arms:
        uu = np.linspace(-A.hc, A.hc, 41)
        Pc = A.r * A.a[None, :] + uu[:, None] * A.l[None, :]
        prof = (-DISH * (1 - np.abs(uu) / A.h)) if A.lane else (-kerb + crown * (1 - (uu / A.hc) ** 2))
        dz_ = zc(Pc) - prof
        err = float(np.abs(dz_).max())
        if err > 1e-4:
            j = int(np.argmax(np.abs(dz_)))
            print("DBG   worst at u=%.3f z=%.4f prof=%.4f; m:" % (uu[j], dz_[j] + prof[j], prof[j]),
                  [(B.k, round(float(_ss(B.lo, B.hi, Pc[j] @ B.a)), 3), round(float(Pc[j] @ B.l), 2), B.lo, B.hi) for B in arms])
        msg = "DBG arm %s r=%.3f (auto %.3f) W=%.2f hc=%.2f lane=%s Sc=%.2f cut-profile err=%.5f" % (
            A.k, A.r, A.auto, A.W, A.hc, A.lane, A.Sc, err)
        if not A.lane:
            up = np.linspace(A.hc + kw, A.h, 9)
            Pp = A.r * A.a[None, :] + up[:, None] * A.l[None, :]
            msg += " pave err=%.5f" % float(np.abs(zp(Pp) + FALL * (A.h - up)).max())
        print(msg)

    # ---------------------------------------------------------------- constrained triangulation
    bis = []
    for i in range(n):
        gap = (arms[(i + 1) % n].th - arms[i].th) % TAU
        if gap < 1e-9:
            gap = TAU
        bis.append(arms[i].th + 0.5 * gap)

    cons = []                                           # (points, closed, keep_on_O)
    cons.append((_resample(O, True, lambda j: 0.2 if Otype[j] == "cut" else 0.45), True, True))
    cons.append((_resample(K, True, 0.3), True, False))
    cons.append((_resample(Kb, True, 0.3), True, False))
    for hpoly in holes:
        cons.append((_resample(hpoly, True, 0.14), True, False))
    for b in bands:
        A = b["A"]
        for s in (b["s0"], b["s1"]):
            cons.append((_resample([s * A.a - A.h * A.l, s * A.a + A.h * A.l], False, 0.4), False, False))
    for ang in bis:
        d = np.array([math.cos(ang), math.sin(ang)])
        best = None
        for a_, b_ in zip(OA, OB):
            r_ = _isect(np.zeros(2), d, a_, b_ - a_)
            if r_ is not None and r_[0] > 0.05 and -1e-9 <= r_[1] <= 1 + 1e-9:
                best = r_[0] if best is None else min(best, r_[0])
        if best is not None:
            cons.append((_resample([np.zeros(2), d * best], False, 0.45), False, False))
    if rosette_R > 0:
        cons.append((np.array([[rosette_R * math.cos(a), rosette_R * math.sin(a)]
                               for a in np.linspace(0, TAU, 56, endpoint=False)]), True, False))
    CV, CE = [], []
    for pts, closed, onO in cons:
        base = len(CV)
        CV.extend(pts.tolist())
        m = len(pts)
        E = [(base + j, base + (j + 1) % m) for j in range(m if closed else m - 1)]
        if not onO and E:
            P_ = np.asarray(CV)
            mids = np.array([0.5 * (P_[a] + P_[b]) for a, b in E])
            off = _segdist(mids, OA, OB) > 1e-5
            E = [e for e, o in zip(E, off) if o]
        CE.extend(E)
    CV = np.asarray(CV)
    EA = CV[[a for a, b in CE]]
    EB = CV[[b for a, b in CE]]
    area = 0.5 * abs(float(np.sum(O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1])))
    lat = float(np.clip(0.5 * math.sqrt(area / 400.0), 0.5, 0.62))       # lattice spacing: max edges ~0.7 m
    mn, mx = O.min(0), O.max(0)
    LP = []
    for j, y in enumerate(np.arange(mn[1] + 0.2, mx[1], lat * 0.866)):
        for x in np.arange(mn[0] + 0.2 + (0.5 * lat if j % 2 else 0.0), mx[0], lat):
            LP.append((x, y))
    LP = np.array(LP)
    LP = LP[_pip(LP, O)]
    LP = LP[_segdist(LP, EA, EB) > 0.55 * lat]
    allv = np.vstack([CV, LP])
    res = delaunay_2d_cdt([Vector((float(x), float(y))) for x, y in allv], CE, [], 0, 1e-6)
    V2 = np.array([(v[0], v[1]) for v in res[0]])
    F = np.array([f for f in res[2] if len(f) == 3], dtype=int)
    ar = (V2[F[:, 1], 0] - V2[F[:, 0], 0]) * (V2[F[:, 2], 1] - V2[F[:, 0], 1]) - \
         (V2[F[:, 1], 1] - V2[F[:, 0], 1]) * (V2[F[:, 2], 0] - V2[F[:, 0], 0])
    F[ar < 0] = F[ar < 0][:, ::-1]
    F = F[np.abs(ar) > 1e-10]
    Cn = V2[F].mean(1)
    keep = _pip(Cn, O)
    for hpoly in holes:
        keep &= ~_pip(Cn, hpoly)
    inK, inKb = _pip(Cn, K), _pip(Cn, Kb)
    cls_carr = keep & inK
    cls_bed = keep & inKb & ~inK
    cls_pave = keep & ~inKb
    cls_band = np.zeros(len(F), bool)
    band_of = np.full(len(F), -1)
    for bi, b in enumerate(bands):
        m = cls_carr & _pip(Cn, b["poly"]) & (band_of < 0)
        band_of[m] = bi
        cls_band |= m
    cls_disc = cls_carr & ~cls_band & (np.hypot(Cn[:, 0], Cn[:, 1]) < rosette_R) if rosette_R > 0 else np.zeros(len(F), bool)

    # ---------------------------------------------------------------- UV frames
    def sector(C):
        ang = np.arctan2(C[:, 1], C[:, 0])
        idx = np.zeros(len(C), int)
        for i in range(n):
            st = bis[i - 1] % TAU
            wdt = (bis[i] - bis[i - 1]) % TAU
            if n == 2 and wdt < 1e-9:
                wdt = TAU
            idx[((ang - st) % TAU) < wdt] = i
        return idx
    canon = []
    for A in arms:
        ang = math.atan2(A.a[1], A.a[0])
        canon.append(A.a.copy() if -0.5 * math.pi - 1e-6 <= ang < 0.5 * math.pi - 1e-6 else -A.a)

    def uv_sector(P, Fl, Ctr):
        idx = sector(Ctr)
        out = np.zeros((len(Fl), 3, 2))
        for i in range(n):
            m = idx == i
            ac = canon[i]
            Q = P[Fl[m]]
            out[m, :, 0] = Q @ _perp(ac)
            out[m, :, 1] = Q @ ac
        return out

    # ---------------------------------------------------------------- masks
    nz = _noise(int(p.seed) * 31 + 7)
    rut_through, rut_turn = [], []
    for i in range(n):
        for j in range(i + 1, n):
            A, B = arms[i], arms[j]
            gap = abs(((B.th - A.th) % TAU) - math.pi)
            group = rut_through if gap < math.radians(35) else rut_turn
            for sg in (-1.0, 1.0):
                q = sg * min(1.5, 0.42 * (A.hc if not A.lane else 0.6 * A.h))
                for wo in (-0.72, 0.72):
                    u = q + wo
                    P0, P3 = A.r * A.a + u * A.l, B.r * B.a - u * B.l
                    k = 0.55 * 0.5 * (A.r + B.r)
                    P1, P2 = P0 - A.a * k, P3 - B.a * k
                    tt = np.linspace(0, 1, 24)[:, None]
                    group.append((1 - tt) ** 3 * P0 + 3 * (1 - tt) ** 2 * tt * P1 + 3 * (1 - tt) * tt ** 2 * P2 + tt ** 3 * P3)
    RtA = np.vstack([r[:-1] for r in rut_through]) if rut_through else np.zeros((0, 2))
    RtB = np.vstack([r[1:] for r in rut_through]) if rut_through else np.zeros((0, 2))
    RuA = np.vstack([r[:-1] for r in rut_turn]) if rut_turn else np.zeros((0, 2))
    RuB = np.vstack([r[1:] for r in rut_turn]) if rut_turn else np.zeros((0, 2))
    G = np.array([g["c"] for g in gullies]) if gullies else np.zeros((0, 2))

    def m_carr_wear(co, nrm):
        P = co[:, :2]
        d1, d2 = _segdist(P, RtA, RtB), _segdist(P, RuA, RuB)
        v = np.exp(-(d1 / 0.2) ** 2) + 0.6 * np.exp(-(d2 / 0.2) ** 2)
        return np.clip(wear * v * (0.55 + 0.45 * nz(P, 4.0)) * 0.55, 0, 1)

    def m_carr_wet(co, nrm):
        P = co[:, :2]
        dk = _segdist(P, KA, KB) if live else np.full(len(P), 9.0)
        gut = np.exp(-(dk / 0.35) ** 2)
        gg = np.zeros(len(P))
        for g in G:
            gg += np.exp(-((P - g) ** 2).sum(1) / 0.9)
        lane_c = np.zeros(len(P))
        for L in lanes:
            u = np.abs(P @ L.l)
            lane_c = np.maximum(lane_c, np.exp(-(u / 0.45) ** 2) * _ss(L.M - 1.0, L.M, P @ L.a))
        nn = nz(P, 1.7)
        low = np.clip(0.8 * gut + gg + 0.7 * lane_c, 0, 1)
        pud = np.clip(low * (0.35 + 0.9 * nn) + _ss(0.72, 0.9, nz(P * 1.31 + 7.0, 2.9)) * 0.5, 0, 1)
        return np.clip(wet * (0.22 + 0.78 * pud), 0, 1)

    def m_carr_grime(co, nrm):
        P = co[:, :2]
        dk = _segdist(P, KA, KB) if live else np.full(len(P), 9.0)
        return np.clip(0.55 * np.exp(-(dk / 0.22) ** 2) + 0.25 * nz(P + 3.0, 3.1) - 0.1, 0, 1)

    def m_pave_moss(co, nrm):
        P = co[:, :2]
        dw = _segdist(P, WA, WB)
        db = _segdist(P, KbA, KbB) if live else np.full(len(P), 9.0)
        v = 0.1 + 0.55 * np.exp(-dw / 0.4) + 0.5 * np.exp(-(db / 0.2) ** 2)
        return np.clip(mossy * 0.85 * v * (0.2 + 0.9 * nz(P + 11.0, 1.3)), 0, 1)

    def m_pave_grime(co, nrm):
        P = co[:, :2]
        return np.clip(0.45 * np.exp(-_segdist(P, WA, WB) / 0.35) + 0.2 * nz(P + 5.0, 2.0) - 0.05, 0, 1)

    def m_pave_wear(co, nrm):
        P = co[:, :2]
        dw = _segdist(P, WA, WB)
        return np.clip(wear * 0.45 * np.exp(-((dw - 1.1) / 0.6) ** 2) * nz(P + 2.0, 3.0), 0, 1)

    # ---------------------------------------------------------------- surfaces
    m_carr = mat(p.carriage, rough=lerp(1.0, 0.42, wet))
    m_pave = mat(p.pavement, rough=lerp(1.0, 0.6, wet))
    cross_name = "flagstone_york" if p.carriage != "flagstone_york" else "sett_basalt"
    m_cross = m_pave if cross_name == p.pavement else mat(cross_name, rough=lerp(1.0, 0.55, wet))
    m_gran = mat("stone_rough", p.granite, rough=lerp(1.0, 0.65, wet))
    m_iron = mat("iron_wrought", rough=lerp(1.0, 0.6, wet))
    m_dark = mat("mortar", "#2a2724")
    m_moss = mat("moss")
    m_leaf = mat("leaf", p.leaf_tint)
    tri_log = {}

    def surface(name, sel, zfun, uvfun, material, masks):
        if not sel.any():
            return None
        Fs = F[sel]
        used, inv = np.unique(Fs.ravel(), return_inverse=True)
        Fl = inv.reshape(-1, 3)
        P = V2[used]
        Z = zfun(P)
        UV = uvfun(P, Fl, P[Fl].mean(1), sel)
        acc = _Acc(name)
        acc.add(np.column_stack([P, Z]), Fl, UV)
        cnt = defaultdict(int)
        for f in Fl:
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                cnt[(min(a, b), max(a, b))] += 1
        cand = [(a, b) for f in Fl for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))
                if cnt[(min(a, b), max(a, b))] == 1]
        if cand:
            mids = np.array([0.5 * (P[a] + P[b]) for a, b in cand])
            on = _segdist(mids, OA, OB) < 1e-5
            bot = {}
            sv, sf, su = [], [], []
            nb = len(P)
            for (a, b), o in zip(cand, on):
                if not o:
                    continue
                for v in (a, b):
                    if v not in bot:
                        bot[v] = nb + len(sv)
                        sv.append((P[v][0], P[v][1], SKIRT))
                d = _unit(P[b] - P[a])
                ua, ub = float(P[a] @ d), float(P[b] @ d)
                sf.append((a, bot[a], bot[b], b))
                su.append([(ua, Z[a]), (ua, SKIRT), (ub, SKIRT), (ub, Z[b])])
            if sf:
                acc.V.append(np.array(sv))
                for f, uv in zip(sf, su):
                    acc.F.append(tuple(f))
                    acc.UV.append(np.array(uv))
                acc.n += len(sv)
        obj = acc.build(material, 40.0)
        tri_log[name] = acc.tris()
        paint(obj, **masks)
        return obj

    def uv_carr(P, Fl, Ctr, sel):
        out = uv_sector(P, Fl, Ctr)
        if rosette_R > 0:
            dm = cls_disc[sel]
            for fi in np.nonzero(dm)[0]:
                ac = math.atan2(Ctr[fi][1], Ctr[fi][0])
                for k in range(3):
                    q = P[Fl[fi][k]]
                    r = float(np.hypot(*q))
                    a = ac + ((math.atan2(q[1], q[0]) - ac + math.pi) % TAU - math.pi)
                    out[fi, k] = (a * max(r, 0.3) * 0.9, r)
        return out

    def uv_band(P, Fl, Ctr, sel):
        bo = band_of[sel]
        out = np.zeros((len(Fl), 3, 2))
        for bi, b in enumerate(bands):
            m = bo == bi
            Q = P[Fl[m]]
            out[m, :, 0] = Q @ b["A"].l + 0.37 * bi
            out[m, :, 1] = Q @ b["A"].a + 1.3 * bi
        return out

    def m_light_moss(co, nr):
        return np.clip(mossy * 0.5 * nz(co + 13.0, 0.9) ** 2, 0, 1)

    def special_for(name, wetfn, mossfn):
        return mossfn if name == "flagstone_york" else wetfn      # flags: moss in the joints; setts: wetness
    surface("carriageway", cls_carr & ~cls_band, zc, uv_carr, m_carr,
            {"special": special_for(p.carriage, m_carr_wet, m_light_moss), "wear": m_carr_wear, "grime": m_carr_grime})
    surface("crossings", cls_band, zc, uv_band, m_cross,
            {"special": special_for(cross_name, lambda co, nr: np.clip(0.8 * m_carr_wet(co, nr), 0, 1), m_light_moss),
             "wear": m_carr_wear, "grime": m_carr_grime})
    surface("pavement", cls_pave, zp, lambda P, Fl, C, s: uv_sector(P, Fl, C), m_pave,
            {"special": special_for(p.pavement, lambda co, nr: np.clip(wet * (0.2 + 0.5 * nz(co, 1.4)), 0, 1), m_pave_moss),
             "grime": m_pave_grime, "wear": m_pave_wear})
    surface("kerb_bed", cls_bed, lambda P: np.minimum(zc(P), zp(P)) - 0.012,
            lambda P, Fl, C, s: uv_sector(P, Fl, C), m_dark, {"grime": 1.0})

    # ---------------------------------------------------------------- kerb stones
    stones = _Acc("kerbs")
    rk = rng.fork("kerbs")
    nstones = 0
    for ci, ch in enumerate(chains):
        if ch is None:
            continue
        Lt = float(ch["S"][-1])
        arcS = [(a["s0"], a["s1"]) for a in ch["arcs"]]
        bounds = [0.0]
        s = 0.0
        while True:
            in_arc = any(a0 - 0.2 <= s + 0.3 <= a1 + 0.2 for a0, a1 in arcS)
            ln = (0.64 if in_arc else 0.88) * rk.u(0.8, 1.2)
            if Lt - s - ln < 0.4:
                bounds.append(Lt)
                break
            s += ln
            bounds.append(s)
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            r = rk.fork("st%d_%d" % (ci, len(bounds)) + "_%.3f" % b0)
            cut0 = b0 == 0.0 and ch["cutA"]
            cut1 = b1 == Lt and ch["cutB"]
            a0 = b0 if cut0 else b0 + 0.0025
            a1 = b1 if cut1 else b1 - 0.0025
            if a1 - a0 < 0.05:
                continue
            E = min(0.014, 0.2 * (a1 - a0))
            st = [a0] + ([] if cut0 else [a0 + E])
            st += [x for x in ch["Sturn"] if st[-1] + 0.02 < x < a1 - E - 0.02]
            st += ([] if cut1 else [a1 - E]) + [a1]
            dz0, dz1 = r.u(-0.003, 0.0025), r.u(-0.003, 0.0025)
            rn = (0.009 + 0.017 * wear) * r.u(0.7, 1.3)
            rings, sl = [], []
            for q, sv in enumerate(st):
                pq, tq, nq = _at(ch, sv)
                f = (sv - a0) / (a1 - a0)
                zt = float(zp((pq + nq * kw)[None])[0]) + dz0 + (dz1 - dz0) * f
                zg = float(zc(pq[None])[0])
                zb = min(-kerb - 0.13, zg - 0.1)
                ztf = zt - 0.0035
                z1 = min(zg - 0.004, ztf - rn - 0.03)
                Wp = [0.0, 0.0, 0.006, 0.006 + rn * 0.134, 0.006 + rn * 0.5, 0.006 + rn, kw - 0.012, kw - 0.004, kw, kw]
                Zp = [zb, z1, ztf - rn, ztf - rn * 0.5, ztf - rn * 0.134, ztf, zt, zt - 0.002, zt - 0.009, zb]
                shrink = (q == 0 and not cut0) or (q == len(st) - 1 and not cut1)
                if shrink:
                    Wp = [0.007 + w * (kw - 0.014) / kw for w in Wp]
                    Zp = [z - 0.006 if z > zb + 1e-6 else z for z in Zp]
                rings.append([(pq[0] + nq[0] * w, pq[1] + nq[1] * w, z) for w, z in zip(Wp, Zp)])
                sl.append(sv)
            m = len(rings[0])
            verts = np.array([v for rg in rings for v in rg])
            ou, ov = r.u(0, 3), r.u(0, 3)
            vc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(Wp), np.diff(Zp)))])
            faces, uvs = [], []
            for i in range(len(rings) - 1):
                for j in range(m - 1):
                    faces.append((i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j))
                    uvs.append([(sl[i] + ou, vc[j] + ov), (sl[i] + ou, vc[j + 1] + ov),
                                (sl[i + 1] + ou, vc[j + 1] + ov), (sl[i + 1] + ou, vc[j] + ov)])
            for (i, rev) in ((0, True), (len(rings) - 1, False)):
                idx = [i * m + j for j in range(m)]
                if rev:
                    idx = idx[::-1]
                faces.append(tuple(idx))
                uvs.append([(verts[k][0] * 0.7 + verts[k][1] * 0.7 + ou, verts[k][2] + ov) for k in idx])
            stones.add(verts, faces, uvs)
            nstones += 1

    # ---------------------------------------------------------------- flush granite: crossing borders, lane courses, rosette
    flush = _Acc("flush_granite")
    rf = rng.fork("flush")
    FW = [-1.0, -1.0, -0.86, 0.86, 1.0, 1.0]

    def flush_dz(proud=0.004):
        return [-0.06, -0.002, proud, proud, -0.002, -0.06]

    def flush_row(p0, p1, hw, piece, ends_cut=(False, False), ease=0.012):
        L = float(np.hypot(*(p1 - p0)))
        if L < 0.1:
            return
        k = max(1, int(round(L / piece)))
        cuts = np.sort(np.concatenate([[0.0, 1.0], np.clip(np.linspace(0, 1, k + 1)[1:-1] +
                                                            np.array([rf.u(-0.18, 0.18) / k for _ in range(k - 1)]), 0.05, 0.95)]))
        for j in range(k):
            a = p0 + (p1 - p0) * (cuts[j] + (0 if j == 0 and ends_cut[0] else 0.004 / L))
            b = p0 + (p1 - p0) * (cuts[j + 1] - (0 if j == k - 1 and ends_cut[1] else 0.004 / L))
            _strip(flush, [a, b], [w * hw for w in FW], flush_dz(rf.u(0.002, 0.006)), zc, ease=ease, ease_dz=0.004,
                   uvoff=(rf.u(0, 3), rf.u(0, 3)))

    def extent_in_K(c, d, umax):
        uu = np.linspace(-umax, umax, int(umax / 0.02) + 1)
        Q = c[None, :] + uu[:, None] * d[None, :]
        ins = _pip(Q, K)
        if live:
            ins &= _segdist(Q, KA, KB) > 0.012
        i0 = int(np.argmin(np.abs(uu)))
        if not ins[i0]:
            return None
        lo = i0
        while lo > 0 and ins[lo - 1]:
            lo -= 1
        hi = i0
        while hi < len(uu) - 1 and ins[hi + 1]:
            hi += 1
        return uu[lo], uu[hi]
    for b in bands:
        A = b["A"]
        for s in (b["s0"] + 0.085, b["s1"] - 0.085):
            ex = extent_in_K(s * A.a, A.l, A.h)
            if ex:
                flush_row(s * A.a + ex[0] * A.l, s * A.a + ex[1] * A.l, 0.085, 0.9, ease=0.0)
    if kerbed:
        for L in lanes:
            s = L.M + 0.14
            flush_row(s * L.a - L.h * L.l, s * L.a + L.h * L.l, 0.14, 0.7, ends_cut=(True, True))
    if rosette_R > 0:
        th0 = arms[0].th
        rings_def = [(rosette_R - 0.08, 0.08), (0.52 * rosette_R, 0.07)]
        for rr, hw in rings_def:
            k = max(8, int(round(TAU * rr / 0.42)))
            for j in range(k):
                a0 = th0 + TAU * j / k + 0.005 / rr
                a1 = th0 + TAU * (j + 1) / k - 0.005 / rr
                arc = [rr * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(a0, a1, 3)]
                _strip(flush, arc, [w * hw for w in FW], flush_dz(rf.u(0.002, 0.005)), zc, ease=0.01, ease_dz=0.003,
                       uvoff=(rf.u(0, 3), rf.u(0, 3)))
        for j in range(8):
            a = th0 + TAU * j / 8 + TAU / 16
            d = np.array([math.cos(a), math.sin(a)])
            flush_row(d * (0.52 * rosette_R + 0.075), d * (rosette_R - 0.165), 0.06, 0.5)
        boss = [0.22 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, TAU, 25)[:-1]]
        _strip(flush, boss, [-0.22, -0.12, 0.0, 0.008, 0.016], [0.012, 0.009, 0.004, -0.004, -0.05], zc, closed=True)

    # ---------------------------------------------------------------- iron: gully grates, cover; dark pits
    iron = _Acc("iron")
    pits = _Acc("pits")

    def pit(rect, depth=0.3):
        zt = zc(rect) - 0.05
        V = [(q[0], q[1], z) for q, z in zip(rect, zt)] + [(q[0], q[1], z - depth) for q, z in zip(rect, zt)]
        m = len(rect)
        faces, uvs = [], []
        for j in range(m):
            k = (j + 1) % m
            faces.append((j, k, m + k, m + j))
            uvs.append([(0, 0), (0.5, 0), (0.5, 0.3), (0, 0.3)])
        faces.append(tuple(range(2 * m - 1, m - 1, -1))[::-1])
        uvs.append([(0, 0)] * m)
        pits.add(V, faces, uvs)

    BAR = [-1.0, -1.0, -0.6, 0.6, 1.0, 1.0]
    for g in gullies:
        c, tt, nc = g["c"], g["t"], g["nc"]
        hl, hwd, fw = GL / 2, GW / 2, 0.045
        zf = lambda Q: zc(Q) + 0.001
        # frame
        for sgn in (-1, 1):
            a = c - tt * hl + nc * sgn * (hwd - fw / 2)
            b = c + tt * hl + nc * sgn * (hwd - fw / 2)
            _strip(iron, [a, b], [w * fw / 2 for w in BAR], [-0.08, -0.004, 0.002, 0.002, -0.004, -0.08], zf)
            a = c + tt * sgn * (hl - fw / 2) - nc * (hwd - fw)
            b = c + tt * sgn * (hl - fw / 2) + nc * (hwd - fw)
            _strip(iron, [a, b], [w * fw / 2 for w in BAR], [-0.08, -0.004, 0.002, 0.002, -0.004, -0.08], zf)
        nb = 7
        for j in range(nb):
            x = -hl + fw + (j + 0.5) * (2 * (hl - fw)) / nb
            a = c + tt * x - nc * (hwd - fw)
            b = c + tt * x + nc * (hwd - fw)
            _strip(iron, [a, b], [w * 0.012 for w in BAR], [-0.05, -0.008, -0.004, -0.004, -0.008, -0.05], zf)
        _strip(iron, [c - tt * (hl - fw), c + tt * (hl - fw)], [w * 0.014 for w in BAR],
               [-0.06, -0.01, -0.006, -0.006, -0.01, -0.06], zf)
        ih, iw = hl - fw, hwd - fw
        pit(np.array([c - tt * ih - nc * iw, c + tt * ih - nc * iw, c + tt * ih + nc * iw, c - tt * ih + nc * iw]))
    if cover_R > 0:
        R = cover_R
        prof_r = [0.0, 0.1, 0.12, 0.30 * R, 0.31 * R, 0.36 * R, 0.37 * R, 0.62 * R, 0.63 * R, 0.68 * R, 0.69 * R,
                  R - 0.02, R - 0.006, R, R + 0.008, R + 0.012, R + 0.05, R + 0.058, R + 0.06]
        prof_z = [0.012, 0.011, 0.004, 0.004, 0.009, 0.009, 0.004, 0.004, 0.009, 0.009, 0.004,
                  0.004, 0.001, -0.006, -0.006, 0.002, 0.002, -0.004, -0.08]
        circ = [R * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, TAU, 37)[:-1]]
        _strip(iron, circ, [r_ - R for r_ in prof_r], prof_z, zc, closed=True)
        for j in range(12):
            a = TAU * j / 12
            d = np.array([math.cos(a), math.sin(a)])
            _strip(iron, [d * 0.37 * R, d * 0.62 * R], [w * 0.012 for w in BAR],
                   [-0.002, 0.004, 0.009, 0.009, 0.004, -0.002], zc)
            a2 = a + TAU / 24
            d2 = np.array([math.cos(a2), math.sin(a2)])
            _strip(iron, [d2 * 0.69 * R, d2 * (R - 0.025)], [w * 0.011 for w in BAR],
                   [-0.002, 0.004, 0.008, 0.008, 0.004, -0.002], zc)
        for sgn in (-1, 1):                          # lifting keyholes
            q = np.array([sgn * 0.46 * R, 0.0])
            pit(np.array([q + (-0.03, -0.012), q + (0.03, -0.012), q + (0.03, 0.012), q + (-0.03, 0.012)]) * 1.0, 0.02)

    # ---------------------------------------------------------------- moss tufts and leaves in the kerb foot
    moss = _Acc("moss")
    rm = rng.fork("moss")
    total_k = sum(float(ch["S"][-1]) for ch in live)
    if mossy > 0.02 and live:
        nt = int(round(mossy * total_k * 2.2))
        for _ in range(nt):
            ch = live[min(len(live) - 1, int(rm.u(0, len(live))))]
            Lt = float(ch["S"][-1])
            ln = rm.u(0.1, 0.45)
            s0 = rm.u(0.05, max(0.06, Lt - ln - 0.05))
            path = [_at(ch, s)[0] for s in np.linspace(s0, s0 + ln, max(2, int(ln / 0.14) + 1))]
            k = rm.u(0.6, 1.3)
            if rm.chance(0.7):                      # foot of the kerb face, road side
                Wm = [-0.075 * k, -0.04 * k, -0.012 * k, 0.006]
                Zm = [-0.003, 0.009 * k, 0.017 * k, 0.02 * k]
                zf = zc
            else:                                   # joint behind the kerb
                Wm = [kw - 0.03, kw - 0.006, kw + 0.02 * k, kw + 0.05 * k]
                Zm = [-0.004, 0.006 * k, 0.007 * k, -0.002]
                zf = zp
            _strip(moss, path, Wm, Zm, zf, scale_fn=lambda u: 0.25 + 0.75 * math.sin(math.pi * u) ** 0.6)
    leaves = _Acc("leaves")
    rl = rng.fork("leaves")
    if leafy > 0.02:
        spots = []
        nl = int(round(leafy * (5.0 * total_k + 22 * len(gullies) + (30 if not live else 0))))
        for _ in range(nl):
            if gullies and rl.chance(0.35):
                g = gullies[int(rl.u(0, len(gullies))) % len(gullies)]
                q = g["c"] + g["t"] * rl.u(-0.6, 0.6) + g["nc"] * rl.u(-0.1, 0.5) * rl.u(0.2, 1.0)
                spots.append((q, zc))
            elif live:
                ch = live[min(len(live) - 1, int(rl.u(0, len(live))))]
                pq, tq, nq = _at(ch, rl.u(0.1, float(ch["S"][-1]) - 0.1))
                if rl.chance(0.8):
                    spots.append((pq - _unit(nq) * (0.012 + abs(rl.u(-1, 1) * rl.u(0, 1)) * 0.35), zc))
                else:
                    spots.append((pq + _unit(nq) * (kw + 0.05 + rl.u(0, 0.8)), zp))
            else:
                A = arms[int(rl.u(0, n)) % n]
                spots.append((A.a * rl.u(0, A.r - 0.3) + A.l * rl.u(-0.5, 0.5), zc))
        for q, zf in spots:
            ln, wd = rl.u(0.05, 0.09), rl.u(0.5, 0.75)
            yaw = rl.u(0, TAU)
            curl, fold = rl.u(0.05, 0.3), rl.u(0.1, 0.4)
            cy, sy = math.cos(yaw), math.sin(yaw)
            loc = [(-0.5, 0.0), (-0.3, -0.34 * wd), (0.0, -0.5 * wd), (0.3, -0.3 * wd), (0.5, 0.0),
                   (0.3, 0.3 * wd), (0.0, 0.5 * wd), (-0.3, 0.34 * wd)]
            XY = np.array([(q[0] + (lx * cy - ly * sy) * ln, q[1] + (lx * sy + ly * cy) * ln) for lx, ly in loc])
            Z = zf(XY) + 0.004
            V = [(XY[i][0], XY[i][1], Z[i] + fold * abs(ly) * ln + curl * max(0.0, lx) ** 2 * ln + rl.u(0, 0.0015))
                 for i, (lx, ly) in enumerate(loc)]
            T = [((ly / max(wd, 1e-3) + 0.5) * 0.25, (lx + 0.5) * 0.25) for lx, ly in loc]
            Fq = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 6), (0, 6, 7)]
            leaves.add(V, Fq, [[T[a] for a in f] for f in Fq])

    # ---------------------------------------------------------------- realise + paint
    o = stones.build(m_gran, 50.0)
    tri_log["kerbs"] = stones.tris()
    if o is not None:
        paint(o, grime=lambda co, nr: np.clip(1.0 - (co[:, 2] + kerb) / 0.07, 0, 1) * 0.7,
              special=lambda co, nr: np.clip(mossy * (1.0 - (co[:, 2] + kerb) / 0.05) * (0.3 + nz(co, 0.9)), 0, 1),
              wear=lambda co, nr: np.clip(wear * 0.35 * np.clip(nr[:, 2], 0, 1) * nz(co + 4.0, 1.1), 0, 1))
    o = flush.build(m_gran, 50.0)
    tri_log["flush"] = flush.tris()
    if o is not None:
        paint(o, wear=m_carr_wear, grime=lambda co, nr: 0.25 * nz(co, 1.5),
              special=lambda co, nr: np.clip(mossy * 0.4 * nz(co + 9.0, 0.7), 0, 1))
    o = iron.build(m_iron, 40.0)
    tri_log["iron"] = iron.tris()
    if o is not None:
        paint(o, special=lambda co, nr: np.clip(0.25 + 0.35 * wet * nz(co, 0.4), 0, 1),
              grime=lambda co, nr: np.clip(0.5 - 8.0 * (co[:, 2] - zc(co[:, :2])) , 0, 1),
              wear=lambda co, nr: np.clip(wear * 0.7 * np.clip(nr[:, 2], 0, 1), 0, 1))
    o = pits.build(m_dark, 0)
    tri_log["pits"] = pits.tris()
    if o is not None:
        paint(o, grime=1.0)
    o = moss.build(m_moss, 60.0)
    tri_log["moss"] = moss.tris()
    o = leaves.build(m_leaf, 60.0)
    tri_log["leaves"] = leaves.tris()
    if o is not None:
        paint(o, grime=lambda co, nr: 0.3 * nz(co, 0.3))

    # ---------------------------------------------------------------- sockets for the layout
    for A in arms:
        socket("end_" + A.k, "attach", (float(A.r * A.a[0]), float(A.r * A.a[1]), 0.0),
               rot=(0, 0, math.degrees(A.th) + 90.0), role="street_end", width=A.W,
               carriage=2 * A.hc, reach=A.r, lane=bool(A.lane))
    li = 0
    for ch in live:
        for arc in ch["arcs"]:
            if arc["turn"] < 0 and not (ch["A"].lane or ch["B"].lane):
                pq, tq, nq = _at(ch, arc["sm"])
                q = pq + _unit(nq) * (kw + 0.45)
                socket("lamp_%d" % li, "attach", (float(q[0]), float(q[1]), float(zp(q[None])[0])),
                       rot=(0, 0, math.degrees(math.atan2(nq[1], nq[0])) + 90.0), role="lantern_post")
                li += 1
    print("DBG junction arms=%s kw=%.3f stones=%d gullies=%d bands=%d rosette=%.2f cover=%.2f tris=%s total=%d" % (
        "".join(A.k for A in arms), kw, nstones, len(gullies), len(bands), rosette_R, cover_R,
        tri_log, sum(tri_log.values())))
