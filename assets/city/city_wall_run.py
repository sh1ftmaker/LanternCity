"""One straight run of a medieval town curtain wall, seen from inside the city (-Y) at night.

Construction: a coursed-rubble (or ashlar / brick-patched) curtain of `thickness` with a battered
talus at the foot of both faces. On the city face a blind arcade of deep relieving arches carries a
widened wall-walk: rubble piers with dressed alternating quoins, impost string course, arch rings of
radiating dressed voussoirs with a proud keystone, rubble soffits and spandrels, the bays holding a
plank door, barrels, a bench or a woodpile (from the seed), putlog holes left by the builders'
scaffold. The walk slab oversails the city face on ovolo corbels and carries a timber post-and-rail
(or a low plain parapet). The field side is a plain battered face rising into a 1.0 m breast with
merlons (pierced by arrow loops, capped with dressed slabs) and coped crenels. A tower may stand at
the +X end, both ends or mid-run: round with a talus, string course and corbel band under a tall
conical tiled roof with iron finial and weathervane; square with quoined corners under a hipped
roof or a machicolated battlement with a flag; or an open-gorge half-round bastion. Wrought-iron
bracket lanterns hang on the piers; ivy, moss, soot and rain streaks are painted / modelled from
the params. The run spans exactly x = -length/2 .. +length/2 on the X axis; plain ends are capped.
"""
from tk import *
import math
import numpy as np
from mathutils import Matrix, Vector

META = {"name": "City wall run", "class": "structure", "mount": "ground",
        # 24 m run + round end tower: ~19k wall, ~4k tower, ~6k quoins / voussoirs, props + lanterns ~5k.
        # Instanced 20-30x and seen from 20-150 m, so the budget goes to silhouette and the city face.
        "tri_budget": 45000, "focus": [-2.5, -2.4, 3.2]}

PARAMS = {
    "length": {"default": 24.0, "min": 8.0, "max": 48.0, "desc": "run length along X (m); spans x = -length/2 .. +length/2"},
    "height": {"default": 8.0, "min": 6.0, "max": 11.0, "desc": "ground to wall-walk (m)"},
    "thickness": {"default": 2.0, "min": 1.4, "max": 2.8, "desc": "curtain thickness at the walk (m), city face y=-t/2"},
    "tower": {"default": "end", "choices": ["none", "end", "mid", "both_ends"], "desc": "tower at +X end / mid-run / both ends"},
    "tower_plan": {"default": "round", "choices": ["round", "square", "open_gorge"], "desc": "tower plan"},
    "tower_radius": {"default": 2.8, "min": 2.2, "max": 4.0, "desc": "tower radius at the foot (square: half side); raised to >= 1.25 x thickness"},
    "tower_rise": {"default": 4.0, "min": 2.4, "max": 7.0, "desc": "tower top above the wall-walk (m)"},
    "tower_roof": {"default": "cone", "choices": ["cone", "battlement", "hip"], "desc": "tower roof"},
    "tower_window": {"default": True, "desc": "small lit windows in the tower (+1 weak light)"},
    "tower_vane": {"default": True, "desc": "weathervane on a roofed tower / flag on a battlemented one"},
    "arcade": {"default": True, "desc": "blind arcade of relieving arches on the city face"},
    "arcade_bay": {"default": 4.2, "min": 3.0, "max": 6.0, "desc": "arcade bay pitch (m)"},
    "arcade_arch": {"default": "round", "choices": ["round", "segmental"], "desc": "arch shape"},
    "arcade_depth": {"default": 0.75, "min": 0.4, "max": 1.0, "desc": "depth of the bays (m, piers project this far)"},
    "bay_fill": {"default": 0.75, "min": 0.0, "max": 1.0, "desc": "share of bays holding a door / barrels / bench / woodpile"},
    "stair": {"default": "none", "choices": ["none", "left", "right"], "desc": "stone stair up the city face to the walk"},
    "inner_rail": {"default": "timber", "choices": ["timber", "parapet"], "desc": "city-side edge of the walk"},
    "lanterns": {"default": 2, "min": 0, "max": 6, "desc": "bracket lanterns on the city face (lights; total lights <= 6)"},
    "lantern_cd": {"default": 30.0, "min": 25.0, "max": 45.0, "desc": "lantern intensity (cd)"},
    "facing": {"default": "rubble", "choices": ["rubble", "ashlar", "brick_patched"], "desc": "wall facing"},
    "stone_tint": {"default": "#b9ab92", "desc": "tint of the dressed stones (quoins, voussoirs, copings)"},
    "ivy": {"default": 0.3, "min": 0.0, "max": 1.0, "desc": "ivy on the city face"},
    "moss": {"default": 0.45, "min": 0.0, "max": 1.0, "desc": "moss / algae on damp stone"},
    "grime": {"default": 0.5, "min": 0.0, "max": 1.0, "desc": "rain streaks, soot, splash-back"},
    "wear": {"default": 0.4, "min": 0.0, "max": 1.0, "desc": "edge wear, worn treads"},
    "banner": {"default": False, "desc": "long heraldic banner hung from the walk on the city side"},
    "banner_color": {"default": "#6c1a20", "desc": "banner field colour"},
    "banner_color2": {"default": "#d8b55a", "desc": "banner stripe colour"},
}

VARIANTS = {
    "plain_stretch": {"length": 30.0, "tower": "none", "stair": "right", "ivy": 0.75, "lanterns": 3, "seed": 5},
    "square_gate_flank": {"length": 16.0, "tower_plan": "square", "tower_roof": "battlement", "facing": "ashlar",
                          "banner": True, "inner_rail": "parapet", "tower_radius": 3.0, "tower_rise": 4.5,
                          "stone_tint": "#d8ccb2", "ivy": 0.1, "moss": 0.3, "seed": 9},
    "bastion_open": {"length": 28.0, "tower": "mid", "tower_plan": "open_gorge", "tower_roof": "cone",
                     "facing": "brick_patched", "moss": 0.9, "grime": 0.7, "arcade_arch": "segmental",
                     "tower_radius": 3.6, "tower_rise": 3.0, "lanterns": 3, "ivy": 0.45, "seed": 13},
    "short_link": {"length": 10.0, "tower": "none", "arcade": False, "height": 7.2, "lanterns": 1, "ivy": 0.5, "seed": 21},
}

M_HIDE = 0.14          # pieces end this far inside a tower body


# ------------------------------------------------------------------ small mesh kit
def _nrm(P):
    Q = np.roll(P, -1, axis=0)
    return np.array([np.sum((P[:, 1] - Q[:, 1]) * (P[:, 2] + Q[:, 2])),
                     np.sum((P[:, 2] - Q[:, 2]) * (P[:, 0] + Q[:, 0])),
                     np.sum((P[:, 0] - Q[:, 0]) * (P[:, 1] + Q[:, 1]))])


class _Kit:
    """Pieces collected per bucket (one mesh per bucket). Winding is fixed against an outward
    reference (given, or from the piece centroid); UVs are metre box projections with a random
    offset per piece, optionally rotated per bucket (vertical grain)."""

    def __init__(self, rng):
        self.b, self.r, self.rot, self.tris = {}, rng, {}, 0
        self.xlim = None

    def add(self, key, V, F, out=None):
        V = np.asarray(V, dtype=float)
        if len(F) == 0:
            return
        c = V.mean(axis=0)
        bk = self.b.setdefault(key, {"v": [], "f": [], "uv": [], "n": 0})
        off = np.array([self.r.u(0, 3.0), self.r.u(0, 3.0)])
        ang = self.rot.get(key, 0.0)
        ca, sa = math.cos(ang), math.sin(ang)
        o = None if out is None else np.asarray(out, dtype=float)
        for k, f in enumerate(F):
            f = tuple(f)
            P = V[list(f)]
            nn = _nrm(P)
            if o is None:
                ref = P.mean(axis=0) - c
            else:
                ref = o[k] if o.ndim == 2 else o
            if float(np.dot(nn, ref)) < 0:
                f = tuple(reversed(f))
                P = V[list(f)]
            a = np.abs(nn)
            if a[1] >= a[0] and a[1] >= a[2]:
                uv = P[:, [0, 2]]
            elif a[0] >= a[2]:
                uv = P[:, [1, 2]]
            else:
                uv = P[:, [0, 1]]
            if ang:
                uv = np.stack([uv[:, 0] * ca - uv[:, 1] * sa, uv[:, 0] * sa + uv[:, 1] * ca], axis=1)
            bk["uv"].extend((uv + off).ravel().tolist())
            bk["f"].append(tuple(i + bk["n"] for i in f))
            self.tris += len(f) - 2
        if self.xlim is not None:
            V = V.copy()
            V[:, 0] = np.clip(V[:, 0], self.xlim[0], self.xlim[1])
        bk["v"].append(V)
        bk["n"] += len(V)

    def finish(self, key, material, angle=30.0):
        bk = self.b.get(key)
        if not bk or not bk["f"]:
            return None
        VV = np.concatenate(bk["v"])
        o = mesh_object("cw_" + key, VV.tolist(), bk["f"])
        uvl = o.data.uv_layers.new(name="UVMap")
        if uvl is not None and len(uvl.data) * 2 == len(bk["uv"]):
            uvl.data.foreach_set("uv", bk["uv"])
            uv_keep(o)
        else:
            uv_box(o)
        assign(o, material)
        smooth(o, angle)
        return o


def _block(x0, x1, y0, y1, z0, z1, ch=0.01, skip=()):
    """Chamfered box (24 verts); skip = {(axis, sign)} buried faces. ch = 0 gives a plain box."""
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    h = np.array([abs(x1 - x0) / 2, abs(y1 - y0) / 2, abs(z1 - z0) / 2])
    sg = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    if ch <= 0:
        V = [c + np.array(s) * h for s in sg]
        ix = {s: i for i, s in enumerate(sg)}
        F = []
        for a in range(3):
            b, d = (a + 1) % 3, (a + 2) % 3
            for s in (-1, 1):
                if (a, s) in skip:
                    continue
                q = []
                for sb, sd in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    t = [0, 0, 0]
                    t[a], t[b], t[d] = s, sb, sd
                    q.append(ix[tuple(t)])
                F.append(tuple(q))
        return np.array(V), F
    ch = min(ch, float(h.min()) * 0.45)
    V, ix = [], {}
    for s in sg:
        for a in range(3):
            pnt = np.array(s, dtype=float) * h
            for b in range(3):
                if b != a:
                    pnt[b] = s[b] * (h[b] - ch)
            ix[(a,) + s] = len(V)
            V.append(c + pnt)
    F = []
    for a in range(3):
        b, d = (a + 1) % 3, (a + 2) % 3
        for s in (-1, 1):
            if (a, s) in skip:
                continue
            q = []
            for sb, sd in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                t = [0, 0, 0]
                t[a], t[b], t[d] = s, sb, sd
                q.append(ix[(a,) + tuple(t)])
            F.append(tuple(q))
    for a in range(3):
        for b in range(a + 1, 3):
            d = 3 - a - b
            for sa in (-1, 1):
                for sb in (-1, 1):
                    if (a, sa) in skip and (b, sb) in skip:
                        continue
                    t0 = [0, 0, 0]
                    t0[a], t0[b], t0[d] = sa, sb, -1
                    t1 = list(t0)
                    t1[d] = 1
                    F.append((ix[(a,) + tuple(t0)], ix[(a,) + tuple(t1)], ix[(b,) + tuple(t1)], ix[(b,) + tuple(t0)]))
    for s in sg:
        if sum(1 for a in range(3) if (a, s[a]) in skip) >= 2:
            continue
        F.append((ix[(0,) + s], ix[(1,) + s], ix[(2,) + s]))
    return np.array(V), F


def _tube(P, R, n=8):
    """Round bar along an arbitrary 3D path."""
    P = np.array(P, dtype=float)
    m = len(P)
    if np.isscalar(R):
        R = [R] * m
    V, F = [], []
    t0 = P[1] - P[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 * np.linalg.norm(t0) else np.array([1.0, 0.0, 0.0])
    for k in range(m):
        t = P[min(k + 1, m - 1)] - P[max(k - 1, 0)]
        t = t / max(np.linalg.norm(t), 1e-9)
        n1 = np.cross(t, ref)
        if np.linalg.norm(n1) < 1e-6:
            n1 = np.cross(t, np.array([0.0, 1.0, 0.0]))
        n1 /= np.linalg.norm(n1)
        n2 = np.cross(t, n1)
        ref = n2 if False else ref
        for j in range(n):
            a = 2 * math.pi * j / n
            V.append(P[k] + R[k] * (math.cos(a) * n1 + math.sin(a) * n2))
    for k in range(m - 1):
        for j in range(n):
            j2 = (j + 1) % n
            F.append((k * n + j, k * n + j2, (k + 1) * n + j2, (k + 1) * n + j))
    outs = []
    for k in range(m - 1):
        for j in range(n):
            q = (V[k * n + j] + V[(k + 1) * n + (j + 1) % n]) / 2
            outs.append(q - (P[k] + P[k + 1]) / 2)
    return np.array(V), F, np.array(outs)


def _ID(P):
    return np.array(P, dtype=float)


def _polar(cx, cy, r0, a0=0.0):
    """(s along the ring at radius r0, n radial outward from r0, z) -> world."""
    def f(P):
        P = np.asarray(P, dtype=float)
        a = a0 + P[:, 0] / r0
        r = r0 + P[:, 1]
        return np.stack([cx + r * np.cos(a), cy + r * np.sin(a), P[:, 2]], axis=1)
    return f


def _frame(o, t, nrm):
    """(s along t, n along nrm, z) -> world, for straight runs in any direction."""
    o, t, nrm = np.array(o, float), np.array(t, float), np.array(nrm, float)

    def f(P):
        P = np.asarray(P, dtype=float)
        return o[None, :] + P[:, 0:1] * t[None, :] + P[:, 1:2] * nrm[None, :] + P[:, 2:3] * np.array([0, 0, 1.0])[None, :]
    return f


def pbox(kit, key, fmap, lo, hi, faces, step=(1.0, 1.0, 1.0)):
    """Faces of a param-space box, each subdivided by `step`, mapped through fmap."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    for fs in faces:
        a = "snz".index(fs[0])
        sg = -1 if fs[1] == "-" else 1
        b, c = [i for i in range(3) if i != a]
        nb = max(1, int(math.ceil((hi[b] - lo[b]) / step[b] - 1e-6)))
        nc = max(1, int(math.ceil((hi[c] - lo[c]) / step[c] - 1e-6)))
        P = np.zeros(((nb + 1) * (nc + 1), 3))
        k = 0
        for j in range(nc + 1):
            for i in range(nb + 1):
                P[k, a] = hi[a] if sg > 0 else lo[a]
                P[k, b] = lo[b] + (hi[b] - lo[b]) * i / nb
                P[k, c] = lo[c] + (hi[c] - lo[c]) * j / nc
                k += 1
        F = [(j * (nb + 1) + i, j * (nb + 1) + i + 1, (j + 1) * (nb + 1) + i + 1, (j + 1) * (nb + 1) + i)
             for j in range(nc) for i in range(nb)]
        cen = np.array([P[list(f)].mean(axis=0) for f in F])
        e = np.zeros(3)
        e[a] = 0.01 * sg
        outs = fmap(cen + e) - fmap(cen)
        kit.add(key, fmap(P), F, out=outs)


def mblock(kit, key, fmap, s0, s1, n0, n1, z0, z1, ch=0.012, skip=()):
    V, F = _block(s0, s1, n0, n1, z0, z1, ch, skip)
    kit.add(key, fmap(V), F)


def prism(kit, key, fmap, prof, s0, s1, ns=1, skip_edges=(), caps=(True, True)):
    """Extrude a convex (n, z) polygon along s (ns segments)."""
    prof = np.array(prof, float)
    m = len(prof)
    ss = np.linspace(s0, s1, ns + 1)
    P = np.array([(s, q[0], q[1]) for s in ss for q in prof])
    F = []
    for k in range(ns):
        for j in range(m):
            if j in skip_edges:
                continue
            j2 = (j + 1) % m
            F.append((k * m + j, k * m + j2, (k + 1) * m + j2, (k + 1) * m + j))
    if caps[0]:
        F.append(tuple(range(m)))
    if caps[1]:
        F.append(tuple(ns * m + j for j in range(m)))
    kit.add(key, fmap(P), F)


def crenellate(kit, fmap, s0, s1, zb, thick, rng, breast=1.0, mh=0.9, pitch=1.75, mwf=0.62, ends="crenel",
               closed=False, bottom=False, cap_ends=(False, False), slits=True, merlons=True, zrows=1,
               key="face", dkey="dress"):
    """Breast wall [s0,s1] x [0,thick] x [zb, zb+breast] with merlons, arrow loops, merlon caps and coped crenels."""
    fc = ["n-", "n+", "z+"] + (["z-"] if bottom else [])
    if cap_ends[0]:
        fc.append("s-")
    if cap_ends[1]:
        fc.append("s+")
    pbox(kit, key, fmap, (s0, 0.0, zb), (s1, thick, zb + breast), fc, step=(0.9, 1.0, breast / max(1, zrows) + 1e-3))
    zm0 = zb + breast
    if not merlons:
        cs = max(1, int(math.ceil((s1 - s0) / 1.4)))
        for i in range(cs):
            a, b = s0 + (s1 - s0) * i / cs, s0 + (s1 - s0) * (i + 1) / cs
            mblock(kit, dkey, fmap, a + 0.004, b - 0.004, -0.04, thick + 0.04, zm0, zm0 + 0.09, 0.02)
        return
    length = s1 - s0
    ncell = max(1, int(round(length / pitch)))
    P = length / ncell
    mw = P * mwf
    if closed or ends == "crenel":
        cents = [s0 + P * (i + 0.5) for i in range(ncell)]
    else:
        cents = [s0 + P * i for i in range(ncell + 1)]
    zm1 = zm0 + mh - 0.09
    edges = []
    for sc in cents:
        a, b = sc - mw / 2, sc + mw / 2
        if not closed:
            a, b = max(a, s0), min(b, s1)
        if b - a < 0.25:
            continue
        edges.append((a, b))
        if slits and (b - a) > 0.75 and rng.chance(0.8):
            w = 0.075
            mblock(kit, key, fmap, a, sc - w / 2, 0.0, thick, zm0, zm1, 0.02, skip={(2, -1)})
            mblock(kit, key, fmap, sc + w / 2, b, 0.0, thick, zm0, zm1, 0.02, skip={(2, -1)})
            mblock(kit, key, fmap, sc - w / 2 - 0.01, sc + w / 2 + 0.01, 0.0, thick, zm0, zm0 + 0.14, 0.0, skip={(2, -1), (0, -1), (0, 1)})
            mblock(kit, key, fmap, sc - w / 2 - 0.01, sc + w / 2 + 0.01, 0.0, thick, zm1 - 0.12, zm1, 0.0, skip={(2, 1), (0, -1), (0, 1)})
        else:
            mblock(kit, key, fmap, a, b, 0.0, thick, zm0, zm1, 0.02, skip={(2, -1)})
        ca, cb = a - 0.035, b + 0.035
        if not closed:
            ca, cb = max(ca, s0), min(cb, s1)
        mblock(kit, dkey, fmap, ca, cb, -0.045, thick + 0.045, zm1, zm1 + 0.09, 0.02)
    # copings of the crenels
    gaps = []
    if not edges:
        gaps = [(s0, s1)]
    else:
        if not closed and edges[0][0] > s0 + 0.05:
            gaps.append((s0, edges[0][0]))
        for (a0, b0), (a1, b1) in zip(edges[:-1], edges[1:]):
            gaps.append((b0, a1))
        if closed:
            gaps.append((edges[-1][1], edges[0][0] + (s1 - s0)))
        elif edges[-1][1] < s1 - 0.05:
            gaps.append((edges[-1][1], s1))
    for (a, b) in gaps:
        if b - a > 0.05:
            mblock(kit, dkey, fmap, a + 0.006, b - 0.006, -0.035, thick + 0.035, zm0, zm0 + 0.07, 0.015)


# ------------------------------------------------------------------ helpers for weathering
def _phases(seed, k):
    return [((seed * 12.9898 + i * 78.233) * 43.7585) % 6.2832 for i in range(k)]


def _noise(P, sc, seed):
    ph = _phases(seed, 6)
    x, y, z = P[:, 0] / sc, P[:, 1] / sc, P[:, 2] / sc
    v = (0.5 * np.sin(1.0 * x + ph[0] + 0.8 * np.sin(1.31 * z + ph[1]) + 0.5 * np.sin(0.7 * y + ph[5]))
         + 0.3 * np.sin(1.73 * z + ph[2] + 0.9 * np.sin(0.83 * x + ph[3]))
         + 0.2 * np.sin(2.9 * (x + y) + 2.3 * z + ph[4]))
    return 0.5 + 0.5 * v


def _streak(x, seed):
    ph = _phases(seed + 3, 4)
    s = 0.5 + 0.5 * (0.45 * np.sin(x * 5.1 + ph[0]) + 0.3 * np.sin(x * 11.7 + ph[1]) + 0.25 * np.sin(x * 23.3 + ph[2]))
    return np.clip((s - 0.5) * 3.2, 0.0, 1.0)


def _move(objs, M):
    for o in objs:
        o.matrix_basis = M @ world_matrix(o)


# ------------------------------------------------------------------ the wall
def build(p, rng):
    L, H, T = float(p.length), float(p.height), float(p.thickness)
    xl, xr = -L / 2, L / 2
    seed = int(p.seed)
    gk, mk, wk = float(p.grime), float(p.moss), float(p.wear)
    kit = _Kit(rng.fork("uv"))
    kit.rot["woodv"] = math.pi / 2
    tk_objs = []                                    # (obj, kind) of toolkit-built objects

    tx = {"none": [], "end": [xr], "mid": [0.0], "both_ends": [xl, xr]}[p.tower]
    plan = p.tower_plan
    rt = max(float(p.tower_radius), 1.25 * T) if tx else 0.0
    rb = rt - 0.3                                   # shaft radius / half side above the talus
    zt = H + float(p.tower_rise)
    OV, TP = 0.32, 0.6
    arcade = bool(p.arcade)
    D = float(p.arcade_depth) if arcade else 0.0
    if arcade and tx:
        D = min(D, 0.9 * rb - T / 2 - OV)
        if D < 0.35:
            arcade, D = False, 0.0
    kit.xlim = (xl - (rt if any(abs(c - xl) < 1e-6 for c in tx) else 0.0), xr + (rt if any(abs(c - xr) < 1e-6 for c in tx) else 0.0))
    yc = -T / 2                                     # city face of the curtain
    yf = yc - D                                     # front plane of the arcade (= yc without)
    ydf = yf - OV                                   # front of the walk slab
    yp = T / 2 - TP                                 # inner face of the field parapet
    zd = H - 0.3                                    # underside of the walk slab
    TAL_F, TAL_FH = 0.35, 1.6

    def hide(cx, y0, y1, z0, z1):
        ym = max(abs(y0), abs(y1))
        if plan == "open_gorge":
            if z0 >= H - 0.06:
                if y0 < 0:
                    return None
                ym = y1
            else:
                if y0 < -T / 2 - 1e-6:
                    return None
                ym = max(y1, 0.0)
            if ym >= rb * 0.97:
                return None
            return math.sqrt(rb * rb - ym * ym) - M_HIDE
        if ym >= rb * 0.97:
            return None
        if plan == "square":
            return rb - M_HIDE
        return math.sqrt(rb * rb - ym * ym) - M_HIDE

    def spans(y0, y1, z0, z1, cut=()):
        S = [(xl, xr)]
        cuts = []
        for c in tx:
            h = hide(c, y0, y1, z0, z1)
            if h is not None:
                cuts.append((c - h, c + h))
        cuts += list(cut)
        for (a, b) in cuts:
            S2 = []
            for (u, v) in S:
                if b <= u or a >= v:
                    S2.append((u, v))
                    continue
                if a > u:
                    S2.append((u, a))
                if b < v:
                    S2.append((b, v))
            S = S2
        return [(u, v) for (u, v) in S if v - u > 0.05]

    def plain(x):
        return (abs(x - xl) < 1e-6 and not any(abs(c - xl) < 1e-6 for c in tx)) or \
               (abs(x - xr) < 1e-6 and not any(abs(c - xr) < 1e-6 for c in tx))

    # ---------------------------------------------------------------- stair layout
    st = None
    if p.stair != "none":
        sp = spans(yf - 1.2, yc, 0.0, zd)
        if sp:
            span = sp[0] if p.stair == "left" else sp[-1]
            nst = int(math.ceil(H / 0.2))
            rise = H / nst
            g, SW = 0.28, 1.05
            sgn = 1.0 if p.stair == "left" else -1.0
            xtop = span[0] + 0.25 if sgn > 0 else span[1] - 0.25
            avail = (span[1] - span[0]) - 1.4
            if nst * g <= avail:
                n2, n1 = nst, 0
            else:
                n2 = max(4, int((avail - SW) / g))
                n1 = nst - n2
            ulen = n2 * g + (SW if n1 > 0 else 0.0)
            xa_, xb_ = sorted((xtop, xtop + sgn * ulen))
            st = dict(n=nst, n1=n1, n2=n2, rise=rise, g=g, SW=SW, sgn=sgn, xtop=xtop, xa=xa_ - 0.05, xb=xb_ + 0.05)
    stair_cut = [(st["xa"], st["xb"])] if st else []
    head_cut = [tuple(sorted((st["xtop"] - st["sgn"] * 0.1, st["xtop"] + st["sgn"] * 1.3)))] if st else []

    def in_stair(x0, x1):
        return st is not None and x1 > st["xa"] and x0 < st["xb"]

    # ---------------------------------------------------------------- curtain core, faces, talus
    for (a, b) in spans(yc, T / 2, 0.0, zd):
        pbox(kit, "face", _ID, (a, yc, 0.0), (b, T / 2, zd), ["n-"], step=(0.3, 1, 0.55))
        pbox(kit, "face", _ID, (a, yc, TAL_FH), (b, T / 2, H), ["n+"], step=(0.6, 1, 0.8))
        for x, sfx in ((a, "s-"), (b, "s+")):
            if plain(x):
                pbox(kit, "face", _ID, (a, yc, 0.0), (b, T / 2, zd), [sfx], step=(1, 0.7, 0.8))
    for (a, b) in spans(T / 2, T / 2 + TAL_F, 0.0, TAL_FH):
        prism(kit, "face", _ID, [(T / 2, 0.0), (T / 2 + TAL_F, 0.0), (T / 2, TAL_FH)], a, b,
              ns=max(1, int((b - a) / 0.6)), skip_edges=(0, 2), caps=(plain(a), plain(b)))
        # field string course at the walk
    for (a, b) in spans(T / 2, T / 2 + 0.12, zd - 0.3, zd):
        prism(kit, "dress", _ID, [(T / 2, zd - 0.32), (T / 2 + 0.1, zd - 0.26), (T / 2 + 0.11, zd - 0.14), (T / 2, zd - 0.1)],
              a, b, ns=max(1, int((b - a) / 1.2)), skip_edges=(3,), caps=(plain(a), plain(b)))

    # ---------------------------------------------------------------- arcade
    bays, piers, arches = [], [], []
    if arcade:
        for (a, b) in spans(yf, yc, 0.0, zd):
            S = b - a
            pw = 0.95
            nb = max(0, int(round((S - pw) / float(p.arcade_bay))))
            while nb > 0 and (S - (nb + 1) * pw) / nb < 1.8:
                nb -= 1
            if nb == 0:
                piers.append((a, b))
                continue
            s = (S - (nb + 1) * pw) / nb
            for i in range(nb + 1):
                piers.append((a + i * (pw + s), a + i * (pw + s) + pw))
            for i in range(nb):
                bays.append((a + i * (pw + s) + pw, a + (i + 1) * (pw + s)))
        for (pa, pb) in piers:
            pbox(kit, "face", _ID, (pa, yf, 0.0), (pb, yc, zd), ["n-"], step=(0.32, 1, 0.55))
            for x, sfx in ((pa, "s-"), (pb, "s+")):
                if plain(x):
                    pbox(kit, "face", _ID, (pa, yf, 0.0), (pb, yc, zd), [sfx], step=(1, 0.5, 0.8))
            prism(kit, "face", _ID, [(yf, 0.0), (yf - 0.2, 0.0), (yf, 1.1)], pa, pb, ns=2, skip_edges=(0, 2))
        rq = rng.fork("quoin")
        for (x0, x1) in bays:
            s = x1 - x0
            xm = (x0 + x1) / 2
            if p.arcade_arch == "round":
                rise_a = s / 2
                R = s / 2
            else:
                rise_a = 0.3 * s
                R = (s * s / 4 + rise_a * rise_a) / (2 * rise_a)
            zs = zd - 0.72 - rise_a
            zc = zs + rise_a - R
            a0 = math.atan2(zs - zc, x0 - xm)
            a1 = math.atan2(zs - zc, x1 - xm)
            arches.append((x0, x1, xm, R, zc, zs, a0, a1))
            na = 16
            ang = [a0 + (a1 - a0) * i / na for i in range(na + 1)]
            arc = [(xm + R * math.cos(t), zc + R * math.sin(t)) for t in ang]
            arc[0] = (x0, zs)
            arc[-1] = (x1, zs)
            # spandrel front (3 rows between the arc and the slab)
            V, F, O = [], [], []
            rows = 3
            for i, (ax, az) in enumerate(arc):
                for j in range(rows + 1):
                    V.append((ax, yf, az + (zd - az) * j / rows))
            for i in range(na):
                for j in range(rows):
                    F.append((i * (rows + 1) + j, (i + 1) * (rows + 1) + j, (i + 1) * (rows + 1) + j + 1, i * (rows + 1) + j + 1))
            kit.add("face", V, F, out=(0, -1, 0))
            # soffit
            V, F, O = [], [], []
            for i, (ax, az) in enumerate(arc):
                V += [(ax, yf, az), (ax, yc, az)]
            for i in range(na):
                F.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
                tm = (ang[i] + ang[i + 1]) / 2
                O.append((-math.cos(tm), 0.0, -math.sin(tm)))
            kit.add("face", V, F, out=O)
            # bay sides (pier returns)
            pbox(kit, "face", _ID, (x0, yf, 0.0), (x1, yc, zs), ["s-"], step=(1, 0.4, 0.6))
            pbox(kit, "face", _ID, (x0, yf, 0.0), (x1, yc, zs), ["s+"], step=(1, 0.4, 0.6))
            # talus at the back of the bay
            prism(kit, "face", _ID, [(yc, 0.0), (yc - 0.15, 0.0), (yc, 0.8)], x0, x1, ns=3, skip_edges=(0, 2), caps=(False, False))
            # voussoirs
            arclen = R * abs(a0 - a1)
            nv = max(9, int(round(arclen / 0.33)))
            if nv % 2 == 0:
                nv += 1
            fm = _polar(xm, 0.0, 1.0)
            gj = 0.012 / R
            for k in range(nv):
                t0 = a0 + (a1 - a0) * k / nv
                t1 = a0 + (a1 - a0) * (k + 1) / nv
                lo_, hi_ = min(t0, t1) + gj / 2, max(t0, t1) - gj / 2
                key_ = k == nv // 2
                rr = (0.62 if key_ else (0.44 if k % 2 == 0 else 0.53)) + rq.u(-0.02, 0.02)
                pr = 0.07 if key_ else 0.035 + rq.u(0.0, 0.012)

                def vmap(P, xm=xm, zc=zc):
                    P = np.asarray(P, float)
                    a = P[:, 0] / R
                    r = P[:, 1]
                    return np.stack([xm + r * np.cos(a), P[:, 2], zc + r * np.sin(a)], axis=1)
                V, F = _block(lo_ * R, hi_ * R, R - 0.016, R + rr, yf - pr, yf + 0.28, 0.018, skip={(2, 1)})
                kit.add("dress", vmap(V), F)
            # impost / string course along the back of the bay at the springing
            prism(kit, "dress", _ID, [(yc, zs - 0.12), (yc - 0.07, zs - 0.07), (yc - 0.11, zs), (yc - 0.11, zs + 0.06), (yc, zs + 0.1)],
                  x0, x1, ns=2, skip_edges=(4,), caps=(False, False))
        # impost blocks on pier fronts and dressed quoins at the pier arrises
        zsp = {}
        for (x0, x1, xm, R, zc, zs, a0, a1) in arches:
            zsp[round(x0, 4)] = zs
            zsp[round(x1, 4)] = zs
        for (pa, pb) in piers:
            zs_here = [zsp[k] for k in (round(pa, 4), round(pb, 4)) if k in zsp]
            if not zs_here:
                continue
            zs = min(zs_here)
            prism(kit, "dress", _ID, [(yf, zs - 0.12), (yf - 0.07, zs - 0.07), (yf - 0.11, zs), (yf - 0.11, zs + 0.06), (yf, zs + 0.1)],
                  pa - 0.04, pb + 0.04, ns=1, skip_edges=(4,))
            if round(pa, 4) in zsp and round(pb, 4) in zsp and pb - pa < 1.3:
                # free-standing pier between two bays: dressed full-width courses with alternating returns
                z = 1.08
                k = 0
                while z < zs - 0.3:
                    h = min(rq.u(0.32, 0.42), zs - 0.13 - z)
                    if h < 0.18:
                        break
                    ls = (0.26, 0.42)[k % 2] + rq.u(-0.03, 0.03)
                    pr = 0.02 + rq.u(0.0, 0.008)
                    cuts_ = [pa - pr, pb + pr]
                    if k % 2 == 1:
                        cuts_ = [pa - pr, pa + (pb - pa) * rq.u(0.38, 0.62), pb + pr]
                    for u0, u1 in zip(cuts_[:-1], cuts_[1:]):
                        sk = {(1, 1)}
                        V, F = _block(u0 + (0.005 if u0 > pa else 0.0), u1 - (0.005 if u1 < pb else 0.0), yf - pr - rq.u(0, 0.008), yf + ls,
                                      z + 0.006, z + h - 0.006, 0.022, skip=sk)
                        kit.add("dress", V, F)
                    z += h
                    k += 1
                continue
            for x, side in ((pa, -1), (pb, 1)):
                if round(x, 4) not in zsp:
                    continue                    # arris on a cut end / inside a tower
                z = 1.08
                k = 0
                while z < zs - 0.3:
                    h = min(rq.u(0.3, 0.4), zs - 0.13 - z)
                    if h < 0.18:
                        break
                    lf, ls = (0.42, 0.26) if k % 2 == 0 else (0.26, 0.42)
                    lf += rq.u(-0.03, 0.03)
                    pr = 0.018 + rq.u(0.0, 0.01)
                    if side < 0:
                        V, F = _block(x - pr, x + lf, yf - pr, yf + ls, z + 0.006, z + h - 0.006, 0.02, skip={(1, 1), (0, 1)})
                    else:
                        V, F = _block(x - lf, x + pr, yf - pr, yf + ls, z + 0.006, z + h - 0.006, 0.02, skip={(1, 1), (0, -1)})
                    kit.add("dress", V, F)
                    z += h
                    k += 1
    else:
        for (a, b) in spans(yc - 0.25, yc, 0.0, 1.2):
            prism(kit, "face", _ID, [(yc, 0.0), (yc - 0.25, 0.0), (yc, 1.2)], a, b, ns=max(1, int((b - a) / 0.5)),
                  skip_edges=(0, 2), caps=(plain(a), plain(b)))
    zsc = min([a[5] for a in arches]) if arches else round(0.6 * H, 2)
    if not arcade:
        for (a, b) in spans(yc - 0.12, yc, zsc - 0.12, zsc + 0.1):
            prism(kit, "dress", _ID, [(yc, zsc - 0.12), (yc - 0.07, zsc - 0.07), (yc - 0.11, zsc), (yc - 0.11, zsc + 0.06), (yc, zsc + 0.1)],
                  a, b, ns=max(1, int((b - a) / 1.0)), skip_edges=(4,), caps=(plain(a), plain(b)))

    # ---------------------------------------------------------------- walk slab and corbels
    for (a, b) in spans(ydf, T / 2, zd, H):
        segs = [(a, b, ydf)]
        if st:
            segs = []
            for (u, v) in spans(ydf, T / 2, zd, H, cut=stair_cut):
                if u >= a - 1e-6 and v <= b + 1e-6:
                    segs.append((u, v, ydf))
            if st["xa"] < b and st["xb"] > a:
                segs.append((max(a, st["xa"]), min(b, st["xb"]), yf))
        for (u, v, y0) in segs:
            pbox(kit, "dress" if False else "walk", _ID, (u, y0, zd), (v, T / 2, H), ["z+"], step=(1.2, 1.0, 1))
            pbox(kit, "face", _ID, (u, y0, zd), (v, T / 2, H), ["n-"], step=(1.0, 1, 1))
            if y0 < yf - 0.01:
                pbox(kit, "face", _ID, (u, y0, zd), (v, yf, H), ["z-"], step=(1.0, 1, 1))
            for x, sfx in ((u, "s-"), (v, "s+")):
                if plain(x) or (st and (abs(x - st["xa"]) < 1e-6 or abs(x - st["xb"]) < 1e-6) and y0 < yf - 0.01):
                    pbox(kit, "face", _ID, (u, y0, zd), (v, T / 2, H), [sfx], step=(1, 1.0, 1))
    rc = rng.fork("corbel")
    cprof = lambda pr, hc: [(yf, zd - hc), (yf - pr * 0.35, zd - hc + 0.05), (yf - pr * 0.7, zd - hc + 0.17),
                            (yf - pr * 0.93, zd - hc + 0.33), (yf - pr, zd - 0.1), (yf - pr, zd), (yf, zd)]
    for (a, b) in spans(ydf, yf, zd - 0.6, zd, cut=stair_cut):
        n = max(1, int(round((b - a) / 1.05)))
        P_ = (b - a) / n
        for i in range(n):
            xc = a + P_ * (i + 0.5)
            prism(kit, "dress", _ID, cprof(OV - 0.03, 0.55), xc - 0.17, xc + 0.17, skip_edges=(5, 6))

    # ---------------------------------------------------------------- field parapet with merlons
    for (a, b) in spans(yp, T / 2, H, H + 1.9):
        crenellate(kit, _frame((0, yp, 0), (1, 0, 0), (0, 1, 0)), a, b, H, TP, rng.fork("cren%.1f" % a),
                   cap_ends=(plain(a), plain(b)))

    # ---------------------------------------------------------------- city rail / parapet
    rr_ = rng.fork("rail")
    rail_spans = spans(ydf, ydf + 0.45, H, H + 1.1, cut=head_cut)
    if st:
        # along the stair the walk edge is the arcade front
        pass
    for (a, b) in rail_spans:
        yE = ydf
        if st and a >= st["xa"] - 1e-6 and b <= st["xb"] + 1e-6:
            yE = yf
        if p.inner_rail == "parapet":
            pbox(kit, "face", _ID, (a, yE, H), (b, yE + 0.42, H + 0.78), ["n-", "n+"] + (["s-"] if True else []) + ["s+"], step=(0.9, 1, 1))
            nn = max(1, int(math.ceil((b - a) / 1.3)))
            for i in range(nn):
                u, v = a + (b - a) * i / nn, a + (b - a) * (i + 1) / nn
                mblock(kit, "dress", _ID, u + 0.004, v - 0.004, yE - 0.04, yE + 0.46, H + 0.78, H + 0.87, 0.018)
        else:
            nn = max(1, int(math.ceil((b - a - 0.1) / 1.7)))
            xs = [a + 0.08 + (b - a - 0.16) * i / nn for i in range(nn + 1)]
            yP = yE + 0.1
            for x in xs:
                hh = 1.05 + rr_.u(-0.02, 0.01)
                V, F = _block(x - 0.065, x + 0.065, yP - 0.065, yP + 0.065, H, H + hh, 0.008, skip={(2, -1)})
                kit.add("woodv", V, F)
                V, F = _block(x - 0.075, x + 0.075, yP - 0.078, yP - 0.066, H - 0.2, H + 0.12, 0.0, skip={(1, 1)})
                kit.add("iron", V, F)
            for i in range(nn):
                u, v = xs[i] - 0.06, xs[i + 1] + 0.06
                d = rr_.u(-0.008, 0.008)
                V, F = _block(u, v, yP - 0.06, yP + 0.06, H + 1.0 + d, H + 1.1 + d, 0.01)
                kit.add("woodh", V, F)
                V, F = _block(u + 0.07, v - 0.07, yP - 0.105, yP - 0.065, H + 0.48, H + 0.56, 0.008)
                kit.add("woodh", V, F)

    # ---------------------------------------------------------------- stair
    if st:
        n, n1, n2, rise, g, SW, sgn, xtop = st["n"], st["n1"], st["n2"], st["rise"], st["g"], st["SW"], st["sgn"], st["xtop"]

        def flight(fmap, nsteps, ztop, both_sides, solid_to=2.1):
            """Steps of dressed blocks. Up to `solid_to` the flight stands on solid masonry; above, it is a
            raking flight 0.5 m deep (stepped soffit) carried on square stone piers, so the arcade shows."""
            last_pier = -9.0
            for k in range(nsteps):
                zt_ = ztop - k * rise
                u0, u1 = k * g, (k + 1) * g
                V, F = _block(u0 - (0.03 if k else 0.0), u1, 0.0, SW + 0.03, zt_ - rise, zt_, 0.014, skip={(2, -1)})
                kit.add("tread", fmap(V), F)
                zb_ = zt_ - rise
                if zb_ <= 0.01:
                    continue
                zlo = 0.0 if zb_ <= solid_to else zb_ - 0.42
                sides = ["n+", "n-"] + (["z-"] if zlo > 0 else [])
                pbox(kit, "face", fmap, (u0, 0.0, zlo), (u1, SW, zb_), sides, step=(1, 1, 1.2))
                if zlo > 0 and u0 - last_pier > 3.6 and k > 1:
                    last_pier = u0
                    V, F = _block(u0, u0 + 0.55, 0.12, SW - 0.08, 0.0, zlo + 0.01, 0.02, skip={(2, 1)})
                    kit.add("dress", fmap(V), F)
            return nsteps * g
        f2 = lambda P, xtop=xtop, sgn=sgn: np.stack([xtop + sgn * np.asarray(P)[:, 0], yf - np.asarray(P)[:, 1], np.asarray(P)[:, 2]], axis=1)
        flight(f2, n2, H, False)
        if n1 > 0:
            zl_ = n1 * rise
            u0 = n2 * g
            pbox(kit, "face", f2, (u0, 0.0, 0.0), (u0 + SW, SW, zl_), ["n+", "s+"], step=(0.6, 0.6, 1.0))
            V, F = _block(u0 - 0.02, u0 + SW, 0.0, SW + 0.03, zl_ - 0.12, zl_, 0.014, skip={(2, -1)})
            kit.add("tread", f2(V), F)
            # lower flight runs out into the street, perpendicular to the wall
            xl0 = xtop + sgn * u0

            def f1(P, xl0=xl0):
                P = np.asarray(P, float)
                return np.stack([xl0 + sgn * P[:, 1], yf - SW - P[:, 0], P[:, 2]], axis=1)
            flight(f1, n1, zl_, True)

    # ---------------------------------------------------------------- putlog holes
    rp = rng.fork("putlog")

    def putlog(x, z, yface, sd):
        def Y(d):
            return yface + sd * d
        V, F = _block(x - 0.15, x + 0.15, *sorted((Y(0.0), Y(0.045))), z + 0.075, z + 0.15, 0.012, skip={(1, -sd)})
        kit.add("dress", V, F)
        V, F = _block(x - 0.13, x + 0.13, *sorted((Y(0.0), Y(0.035))), z - 0.13, z - 0.075, 0.0, skip={(1, -sd)})
        kit.add("dress", V, F)
        for sx in (-1, 1):
            V, F = _block(x + sx * 0.075, x + sx * 0.13, *sorted((Y(0.0), Y(0.035))), z - 0.075, z + 0.075, 0.0, skip={(1, -sd), (2, 1), (2, -1)})
            kit.add("dress", V, F)
        kit.add("dark", [(x - 0.075, Y(0.006), z - 0.075), (x + 0.075, Y(0.006), z - 0.075), (x + 0.075, Y(0.006), z + 0.075), (x - 0.075, Y(0.006), z + 0.075)],
                [(0, 1, 2, 3)], out=(0, sd, 0))
        if rp.chance(0.3):
            V, F = _block(x - 0.055, x + 0.05, *sorted((Y(0.0), Y(rp.u(0.12, 0.22)))), z - 0.06, z + 0.05, 0.008, skip={(1, -sd)})
            kit.add("woodh", V, F)

    city_planes = []                                # (x0, x1, y) of visible city wall planes for putlogs / ivy
    if arcade:
        for (x0, x1, xm, R, zc, zs, a0, a1) in arches:
            city_planes.append((x0, x1, yc, zs))
    else:
        for (a, b) in spans(yc - 0.3, yc, 0.0, zd):
            city_planes.append((a, b, yc, zd - 0.4))
    for (a, b, y, ztop) in city_planes:
        z = 1.75
        while z < ztop - 0.5:
            nn = max(1, int((b - a - 0.6) / 1.45))
            for i in range(nn):
                x = a + 0.3 + (b - a - 0.6) * (i + 0.5) / nn + rp.u(-0.2, 0.2)
                if rp.chance(0.72) and not in_stair(x - 0.3, x + 0.3):
                    putlog(x, z + rp.u(-0.04, 0.04), y, -1)
            z += 1.5
    for (a, b) in spans(T / 2, T / 2 + 0.1, 2.0, zd):
        for z in (2.6, 4.7, 6.8):
            if z > zd - 0.8:
                continue
            nn = max(1, int((b - a) / 2.6))
            for i in range(nn):
                if rp.chance(0.55):
                    putlog(a + (b - a) * (i + 0.5) / nn + rp.u(-0.3, 0.3), z, T / 2, 1)

    # ---------------------------------------------------------------- lanterns
    yplate = yf
    zl = 3.3
    if arcade:
        cands = [(pa + pb) / 2 for (pa, pb) in piers if (pb - pa) < 2.0 or True]
    else:
        cands = []
        for (a, b) in spans(yc - 0.3, yc, 0.0, zd):
            nn = max(1, int(round((b - a) / float(p.arcade_bay))))
            cands += [a + (b - a) * (i + 0.5) / nn for i in range(nn)]
    cands = [x for x in cands if not in_stair(x - 0.4, x + 0.4) and xl + 0.5 < x < xr - 0.5]
    win_light = bool(p.tower_window) and bool(tx) and plan != "open_gorge"
    nl = max(0, min(int(p.lanterns), 6 - (1 if win_light else 0), len(cands)))
    if nl:
        idx = sorted(set(int(round((k + 0.5) * len(cands) / nl - 0.5)) for k in range(nl)))
    else:
        idx = []
    lan_x = [cands[i] for i in idx]
    spots = [x for i, x in enumerate(cands) if i not in idx]
    lan_pts = []
    rl = rng.fork("lantern")
    for li, x in enumerate(lan_x):
        y0 = yplate
        # back plate with four bolts
        V, F = _block(x - 0.075, x + 0.075, y0 - 0.025, y0, zl - 0.16, zl + 0.24, 0.006, skip={(1, 1)})
        kit.add("iron", V, F)
        for sx in (-1, 1):
            for zz in (zl - 0.11, zl + 0.19):
                V, F = _block(x + sx * 0.045 - 0.012, x + sx * 0.045 + 0.012, y0 - 0.036, y0 - 0.025, zz - 0.012, zz + 0.012, 0.0, skip={(1, 1)})
                kit.add("iron", V, F)
        reach = 0.8
        # arm and stay with a scroll between them
        V, F, O = _tube([(x, y0 - 0.02, zl + 0.16), (x, y0 - reach * 0.5, zl + 0.17), (x, y0 - reach, zl + 0.15), (x, y0 - reach - 0.05, zl + 0.12)], 0.016, 6)
        kit.add("iron", V, F, out=O)
        V, F, O = _tube([(x, y0 - 0.02, zl - 0.12), (x, y0 - 0.2, zl - 0.02), (x, y0 - 0.38, zl + 0.08), (x, y0 - 0.48, zl + 0.15)], 0.012, 6)
        kit.add("iron", V, F, out=O)
        sc = [(x, y0 - 0.2 + 0.075 * math.cos(t), zl + 0.08 + 0.075 * math.sin(t)) for t in np.linspace(0.3, 2 * math.pi - 0.2, 12)]
        V, F, O = _tube(sc, 0.008, 5)
        kit.add("iron", V, F, out=O)
        cx_, cy_ = x, y0 - reach
        ztop_l = zl + 0.1
        # hanger
        V, F = _block(cx_ - 0.006, cx_ + 0.006, cy_ - 0.006, cy_ + 0.006, ztop_l - 0.03, zl + 0.15, 0.0)
        kit.add("iron", V, F)
        lz = zl - 0.18                               # lantern body centre
        hw = 0.12
        # roof (four-sided cap), top plate, glass, posts, bottom plate, drip
        cap = lathe("lan_cap", [(hw * 1.414 + 0.03, 0.0), (hw * 1.414 + 0.03, 0.025), (0.035, 0.14), (0.02, 0.17), (0.0, 0.18)],
                    segments=4, loc=(cx_, cy_, lz + 0.17), rot=(0, 0, 45))
        tk_objs.append((cap, "iron"))
        V, F = _block(cx_ - hw, cx_ + hw, cy_ - hw, cy_ + hw, lz + 0.15, lz + 0.175, 0.004)
        kit.add("iron", V, F)
        V, F = _block(cx_ - hw + 0.012, cx_ + hw - 0.012, cy_ - hw + 0.012, cy_ + hw - 0.012, lz - 0.15, lz + 0.15, 0.0, skip={(2, 1), (2, -1)})
        kit.add("glass", V, F)
        for sx in (-1, 1):
            for sy in (-1, 1):
                V, F = _block(cx_ + sx * (hw - 0.01) - 0.011, cx_ + sx * (hw - 0.01) + 0.011, cy_ + sy * (hw - 0.01) - 0.011, cy_ + sy * (hw - 0.01) + 0.011,
                              lz - 0.17, lz + 0.16, 0.0, skip={(2, 1), (2, -1)})
                kit.add("iron", V, F)
        V, F = _block(cx_ - hw + 0.005, cx_ + hw - 0.005, cy_ - hw + 0.005, cy_ + hw - 0.005, lz - 0.19, lz - 0.15, 0.005)
        kit.add("iron", V, F)
        drip = lathe("lan_drip", [(0.0, -0.09), (0.012, -0.07), (0.03, -0.03), (0.06, 0.0), (0.0, 0.0)], segments=8, loc=(cx_, cy_, lz - 0.19))
        tk_objs.append((drip, "iron"))
        light("lantern_%d" % (li + 1), (cx_, cy_, lz), color="#ffbf6a", intensity=float(p.lantern_cd), range=9.0,
              flicker=0.12, shadow_near=0.3)
        lan_pts.append((cx_, y0, lz))

    # ---------------------------------------------------------------- bay contents
    rbay = rng.fork("bays")
    bay_list = []
    if arcade:
        bay_list = [(x0, x1) for (x0, x1, *_r) in arches]
    else:
        for (a, b) in spans(yc - 0.3, yc, 0.0, zd):
            nn = max(1, int(round((b - a) / float(p.arcade_bay))))
            for i in range(nn):
                u = a + (b - a) * i / nn
                v = a + (b - a) * (i + 1) / nn
                # between the lantern positions
                bay_list.append((u + (v - u) * 0.55 - 0.9, u + (v - u) * 0.55 + 0.9) if (v - u) > 2.4 else (u, v))
    used = []
    for bi, (x0, x1) in enumerate(bay_list):
        r = rbay.fork("b%d" % bi)
        if in_stair(x0 - 0.2, x1 + 0.2) or not r.chance(float(p.bay_fill)):
            used.append(None)
            continue
        kind = r.weighted([("door", 0.34), ("barrels", 0.24), ("bench", 0.18), ("woodpile", 0.2)])
        xm = (x0 + x1) / 2 + r.u(-0.15, 0.15) * max(0.0, x1 - x0 - 2.0)
        y0 = yc
        used.append(kind)
        if kind == "door":
            dw, dh = 1.05, 2.05
            zt0 = 0.14
            V, F = _block(xm - dw / 2 - 0.22, xm + dw / 2 + 0.22, y0 - 0.38, y0 + 0.0, 0.0, zt0, 0.015, skip={(1, 1), (2, -1)})
            kit.add("tread", V, F)
            for sx in (-1, 1):
                for zz in ((zt0, 0.8), (0.8, 1.45), (1.45, dh + zt0)):
                    w_ = 0.22 if (zz[0] < 0.5 or zz[0] > 1.3) else 0.3
                    V, F = _block(xm + sx * dw / 2 - (0.0 if sx > 0 else w_), xm + sx * dw / 2 + (w_ if sx > 0 else 0.0),
                                  y0 - 0.09, y0, zz[0] + 0.005, zz[1] - 0.005, 0.014, skip={(1, 1)})
                    kit.add("dress", V, F)
            V, F = _block(xm - dw / 2 - 0.3, xm + dw / 2 + 0.3, y0 - 0.1, y0, dh + zt0, dh + zt0 + 0.34, 0.016, skip={(1, 1)})
            kit.add("dress", V, F)
            nbd = 6
            for k in range(nbd):
                u0 = xm - dw / 2 + dw * k / nbd + 0.003
                u1 = xm - dw / 2 + dw * (k + 1) / nbd - 0.003
                dd = r.u(-0.004, 0.004)
                V, F = _block(u0, u1, y0 - 0.06 + dd, y0 - 0.012, zt0 + 0.005, zt0 + dh - 0.005, 0.005, skip={(1, 1)})
                kit.add("woodv", V, F)
            for zz in (zt0 + 0.35, zt0 + dh - 0.4):
                V, F = _block(xm - dw / 2 - 0.02, xm + dw * 0.3, y0 - 0.072, y0 - 0.06, zz - 0.03, zz + 0.03, 0.002, skip={(1, 1)})
                kit.add("iron", V, F)
                V, F = _block(xm - dw / 2 - 0.05, xm - dw / 2 + 0.01, y0 - 0.1, y0 - 0.0, zz - 0.06, zz + 0.06, 0.004, skip={(1, 1)})
                kit.add("iron", V, F)
            ring = torus("door_ring", major=0.06, minor=0.009, loc=(xm + dw * 0.32, y0 - 0.085, zt0 + 1.0), rot=(90, 0, 0), major_seg=12, minor_seg=5)
            tk_objs.append((ring, "iron"))
            V, F = _block(xm + dw * 0.32 - 0.04, xm + dw * 0.32 + 0.04, y0 - 0.072, y0 - 0.06, zt0 + 1.0, zt0 + 1.12, 0.002, skip={(1, 1)})
            kit.add("iron", V, F)
        elif kind == "barrels":
            nbar = r.pick([2, 3, 3])
            prof = [(0.0, 0.0), (0.245, 0.0), (0.262, 0.03), (0.292, 0.2), (0.305, 0.45), (0.292, 0.7), (0.262, 0.87), (0.245, 0.9), (0.0, 0.9)]
            for k in range(nbar):
                bx = xm + (k - (nbar - 1) / 2) * 0.66 + r.u(-0.05, 0.05)
                by = y0 - 0.42 - r.u(0.0, 0.12)
                s_ = r.u(0.92, 1.05)
                b_ = lathe("barrel", [(a * s_, z * s_) for a, z in prof], segments=14, loc=(bx, by, 0.0), rot=(0, 0, r.u(0, 90)))
                uv_transform(b_, rot_deg=90)
                tk_objs.append((b_, "wood"))
                for hz in (0.12, 0.3, 0.6, 0.78):
                    rad = np.interp(hz, [q[1] for q in prof[1:-1]], [q[0] for q in prof[1:-1]]) * s_ + 0.004
                    hb = ring_band("hoop", radius=rad, width=0.04, thick=0.004, loc=(bx, by, hz * s_), segments=14)
                    tk_objs.append((hb, "iron"))
        elif kind == "bench":
            bl = min(1.8, x1 - x0 - 0.6)
            V, F = _block(xm - bl / 2, xm + bl / 2, y0 - 0.44, y0 - 0.02, 0.42, 0.5, 0.012)
            kit.add("tread", V, F)
            for sx in (-1, 1):
                V, F = _block(xm + sx * (bl / 2 - 0.25) - 0.13, xm + sx * (bl / 2 - 0.25) + 0.13, y0 - 0.38, y0 - 0.02, 0.0, 0.42, 0.012, skip={(2, -1)})
                kit.add("dress", V, F)
        else:  # woodpile
            wl = min(1.9, x1 - x0 - 0.5)
            log = cylinder("log", radius=0.075, depth=0.5, verts=7, rot=(90, 0, 0))
            mats = []
            rows = 6
            for j in range(rows):
                n_ = int(wl / 0.155) - (j % 2)
                for i in range(n_):
                    lx = xm - wl / 2 + 0.08 + i * 0.155 + (0.0775 if j % 2 else 0.0)
                    rr2 = r.u(0.85, 1.15)
                    mats.append(trs((lx, y0 - 0.27 + r.u(-0.03, 0.03), 0.075 + j * 0.135), (90, 0, r.u(-6, 6)), (rr2, rr2, r.u(0.9, 1.1))))
            pile = instances_to_mesh("woodpile", log, mats, seed=seed + bi, keep_base=False)
            tk_objs.append((pile, "wood"))
            # little lean-to board roof over the pile
            for k in range(5):
                u0 = xm - wl / 2 - 0.1 + (wl + 0.2) * k / 5
                V, F = _block(u0 + 0.004, u0 + (wl + 0.2) / 5 - 0.004, y0 - 0.62, y0 - 0.0, 0.95, 0.975, 0.004)
                V[:, 2] += (V[:, 1] - y0) * 0.35
                kit.add("woodv", V, F)

    # ---------------------------------------------------------------- towers
    rtw = rng.fork("tower")
    vane_parts = []

    def slit(cx, cy, ang, z, h=0.75, rsurf=None):
        nrm = np.array([math.cos(ang), math.sin(ang), 0.0])
        tng = np.array([-math.sin(ang), math.cos(ang), 0.0])
        base = np.array([cx, cy, 0.0]) + nrm * rsurf
        fm = _frame(base, tng, nrm)
        mblock(kit, "dress", fm, -0.2, -0.04, -0.02, 0.06, z - h / 2, z + h / 2, 0.012, skip={(1, -1)})
        mblock(kit, "dress", fm, 0.04, 0.2, -0.02, 0.06, z - h / 2, z + h / 2, 0.012, skip={(1, -1)})
        mblock(kit, "dress", fm, -0.24, 0.24, -0.02, 0.07, z + h / 2, z + h / 2 + 0.16, 0.014, skip={(1, -1)})
        mblock(kit, "dress", fm, -0.22, 0.22, -0.02, 0.08, z - h / 2 - 0.12, z - h / 2, 0.014, skip={(1, -1)})
        kit.add("dark", fm([(-0.04, 0.02, z - h / 2), (0.04, 0.02, z - h / 2), (0.04, 0.02, z + h / 2), (-0.04, 0.02, z + h / 2)]),
                [(0, 1, 2, 3)], out=nrm)

    def window(base, tng, nrm, z, w, h, lit=True):
        fm = _frame(base, tng, nrm)
        mblock(kit, "dress", fm, -w / 2 - 0.2, -w / 2, -0.02, 0.1, z - h / 2, z + h / 2, 0.014, skip={(1, -1)})
        mblock(kit, "dress", fm, w / 2, w / 2 + 0.2, -0.02, 0.1, z - h / 2, z + h / 2, 0.014, skip={(1, -1)})
        mblock(kit, "dress", fm, -w / 2 - 0.26, w / 2 + 0.26, -0.02, 0.11, z + h / 2, z + h / 2 + 0.24, 0.016, skip={(1, -1)})
        mblock(kit, "dress", fm, -w / 2 - 0.24, w / 2 + 0.24, -0.02, 0.15, z - h / 2 - 0.12, z - h / 2, 0.016, skip={(1, -1)})
        kit.add("window" if lit else "dark", fm([(-w / 2, 0.02, z - h / 2), (w / 2, 0.02, z - h / 2), (w / 2, 0.02, z + h / 2), (-w / 2, 0.02, z + h / 2)]),
                [(0, 1, 2, 3)], out=nrm)
        mblock(kit, "iron", fm, -0.012, 0.012, 0.03, 0.05, z - h / 2, z + h / 2, 0.0)
        mblock(kit, "iron", fm, -w / 2, w / 2, 0.03, 0.05, z - 0.012 + h * 0.1, z + 0.012 + h * 0.1, 0.0)

    def door(base, tng, nrm, z0):
        fm = _frame(base, tng, nrm)
        dw, dh = 0.9, 1.95
        for sx in (-1, 1):
            a_, b_ = (dw / 2, dw / 2 + 0.22) if sx > 0 else (-dw / 2 - 0.22, -dw / 2)
            mblock(kit, "dress", fm, a_, b_, -0.02, 0.1, z0, z0 + dh, 0.014, skip={(1, -1), (2, -1)})
        mblock(kit, "dress", fm, -dw / 2 - 0.3, dw / 2 + 0.3, -0.02, 0.12, z0 + dh, z0 + dh + 0.32, 0.016, skip={(1, -1)})
        for k in range(5):
            u0 = -dw / 2 + dw * k / 5 + 0.003
            V, F = _block(u0, u0 + dw / 5 - 0.006, 0.0, 0.05, z0 + 0.005, z0 + dh - 0.005, 0.005, skip={(1, -1)})
            kit.add("woodv", fm(V), F)
        for zz in (z0 + 0.35, z0 + dh - 0.4):
            mblock(kit, "iron", fm, -dw / 2, dw * 0.25, 0.05, 0.062, zz - 0.03, zz + 0.03, 0.0)

    def vane(cx, cy, z0):
        sp_ = lathe("vane_spindle", [(0.0, 0.0), (0.05, 0.0), (0.05, 0.05), (0.022, 0.12), (0.016, 0.5), (0.05, 0.56), (0.05, 0.62),
                                     (0.016, 0.68), (0.012, 1.35), (0.035, 1.38), (0.0, 1.43)], segments=8, loc=(cx, cy, z0))
        tk_objs.append((sp_, "iron"))
        for ax in ((1, 0), (0, 1)):
            V, F = _block(cx - 0.3 * ax[0] - 0.008 * ax[1], cx + 0.3 * ax[0] + 0.008 * ax[1], cy - 0.3 * ax[1] - 0.008 * ax[0],
                          cy + 0.3 * ax[1] + 0.008 * ax[0], z0 + 0.42, z0 + 0.436, 0.0)
            kit.add("iron", V, F)
        pts = [(0.0, -0.17), (0.62, -0.17), (0.48, 0.0), (0.62, 0.17), (0.0, 0.17)]
        hole = [(0.2 + 0.055 * math.cos(t), 0.055 * math.sin(t)) for t in np.linspace(2 * math.pi, 0, 10, endpoint=False)]
        flag = shape_extrude("vane_flag", pts, holes=[hole], depth=0.008, loc=(cx + 0.03, cy + 0.004, z0 + 1.05), rot=(90, 0, 0))
        arrow = lathe("vane_arrow", [(0.0, 0.0), (0.05, 0.03), (0.012, 0.32), (0.0, 0.34)], segments=6, loc=(cx - 0.02, cy, z0 + 1.05), rot=(0, -90, 0))
        sleeve = cylinder("vane_sleeve", radius=0.022, depth=0.4, verts=8, loc=(cx, cy, z0 + 1.05))
        for o in (flag, arrow, sleeve):
            tk_objs.append((o, "iron"))
        vane_parts.append(([flag, arrow, sleeve], (cx, cy, z0 + 1.05)))

    def flagpole(cx, cy, z0, hgt=4.2):
        pole = cylinder("flag_pole", radius=0.04, depth=hgt, verts=8, loc=(cx, cy, z0 + hgt / 2), radius2=0.028)
        knob = sphere("flag_knob", radius=0.06, loc=(cx, cy, z0 + hgt + 0.04), segments=10, rings=6)
        tk_objs.append((pole, "iron"))
        tk_objs.append((knob, "iron"))
        fw, fh = 1.5, 0.95
        ztop = z0 + hgt - 0.12

        def ff(u, v):
            return (cx + 0.04 + u * fw, cy + 0.07 * math.sin(u * 5.5 + 0.6) * u, ztop - v * fh + 0.04 * u * u)
        fl = surface("tower_flag", ff, nu=12, nv=4, thickness=0.004)
        tk_objs.append((fl, "canvas"))
        part([fl], "tower_flag", pivot=(cx, cy, ztop), motion="flutter", amp=0.2, speed=0.6)

    def cone_roof(cx, cy, r_eave, r_wall, z0, segs, rot=0.0, angle=360.0, bell=True):
        hr = 2.05 * r_wall if segs > 8 else 1.35 * r_wall
        prof = [(r_wall - 0.15, z0 + 0.02), (r_eave, z0 - 0.04), (r_eave, z0 + 0.09)]
        if bell:
            prof.append((r_eave - 0.28, z0 + 0.34))
        r_a, z_a = prof[-1]
        for k in range(1, 6):
            f = k / 6
            prof.append((r_a + (0.09 - r_a) * f, z_a + (z0 + hr - z_a) * f))
        prof += [(0.09, z0 + hr), (0.0, z0 + hr + 0.02)]
        ro = lathe("tower_roof", prof, segments=segs, loc=(cx, cy, 0.0), rot=(0, 0, rot), angle=angle)
        tk_objs.append((ro, "roof"))
        return z0 + hr

    win_done = False
    for ti, c in enumerate(tx):
        side = "m" if abs(c) < 1e-6 and p.tower == "mid" else ("r" if c > 0 else "l")
        talus = [(rt, 0.0), (rt - 0.06, 0.9), (rb + 0.04, 2.1), (rb, 2.35)]
        mids = [2.35 + (H - 0.5 - 2.35) * k / max(1, int((H - 2.85) / 1.2)) for k in range(1, max(1, int((H - 2.85) / 1.2)))]
        band = [(rb, H - 0.5), (rb + 0.12, H - 0.42), (rb + 0.12, H - 0.26), (rb, H - 0.18)]
        walk_y = (ydf + yp) / 2
        if plan in ("round", "square"):
            sq = plan == "square"
            k_ = math.sqrt(2.0) if sq else 1.0
            segs = 4 if sq else 32
            rot = 45.0 if sq else 0.0
            ztop_body = zt - (0.0 if p.tower_roof == "battlement" else 0.0)
            prof = talus + [(rb, z) for z in mids] + band
            up = [H - 0.18 + (ztop_body - 0.6 - (H - 0.18)) * k / 3 for k in range(1, 4)]
            prof += [(rb, z) for z in up]
            if p.tower_roof == "battlement":
                prof += [(rb, ztop_body), (0.0, ztop_body)]
            else:
                prof += [(rb + 0.16, zt - 0.32), (rb + 0.2, zt - 0.05), (rb + 0.2, zt), (0.0, zt)]
            body = lathe("tower_body", [(r * k_, z) for r, z in prof], segments=segs, loc=(c, 0.0, 0.0), rot=(0, 0, rot), smooth_angle=60)
            tk_objs.append((body, "face"))
            if sq:
                # dressed quoins at the four corners
                for cxs in (-1, 1):
                    for cys in (-1, 1):
                        z = 2.4
                        k = 0
                        while z < (zt - 0.65 if p.tower_roof == "battlement" else zt - 0.4) - 0.25:
                            hq = rtw.u(0.34, 0.44)
                            la, lb_ = (0.46, 0.3) if k % 2 == 0 else (0.3, 0.46)
                            pr = 0.02
                            X0, X1 = sorted((c + cxs * (rb + pr), c + cxs * (rb - la)))
                            Y0, Y1 = sorted((cys * (rb + pr), cys * (rb - lb_)))
                            V, F = _block(X0, X1, Y0, Y1, z + 0.006, z + hq - 0.006, 0.02)
                            kit.add("dress", V, F)
                            z += hq
                            k += 1
            if p.tower_roof == "battlement":
                Ro = rb + 0.28
                thick = 0.6
                zb_ = zt
                if sq:
                    for k in range(4):
                        a = k * math.pi / 2
                        nd = np.array([math.cos(a), math.sin(a), 0.0])
                        td = np.array([-math.sin(a), math.cos(a), 0.0])
                        fm = _frame(np.array([c, 0.0, 0.0]) + nd * (Ro - thick), td, nd)
                        crenellate(kit, fm, -Ro, Ro - thick, zb_, thick, rtw.fork("tc%d" % k), ends="merlon", bottom=True)
                        fmc = _frame(np.array([c, 0.0, 0.0]) + nd * rb, td, nd)
                        nco = max(2, int(round(2 * rb / 0.8)))
                        for i in range(nco):
                            s_ = -rb + 2 * rb * (i + 0.5) / nco
                            prism(kit, "dress", lambda P, fmc=fmc: fmc(np.stack([P[:, 0], -(np.asarray(P)[:, 1]), P[:, 2]], axis=1)),
                                  [(0.0, zb_ - 0.6), (-0.1, zb_ - 0.55), (-0.2, zb_ - 0.42), (-0.27, zb_ - 0.24), (-0.28, zb_ - 0.1), (-0.28, zb_), (0.0, zb_)],
                                  s_ - 0.15, s_ + 0.15, skip_edges=(5, 6))
                else:
                    ri = Ro - thick
                    fm = _polar(c, 0.0, ri)
                    crenellate(kit, fm, 0.0, 2 * math.pi * ri, zb_, thick, rtw.fork("tc"), closed=True, bottom=True,
                               pitch=1.6 * ri / (ri + 0.3))
                    nco = max(8, int(round(2 * math.pi * rb / 0.78)))
                    fmc = _polar(c, 0.0, rb)
                    for i in range(nco):
                        s_ = 2 * math.pi * rb * (i + 0.5) / nco
                        prism(kit, "dress", fmc, [(0.0, zb_ - 0.6), (0.1, zb_ - 0.55), (0.2, zb_ - 0.42), (0.27, zb_ - 0.24), (0.28, zb_ - 0.1), (0.28, zb_), (0.0, zb_)],
                              s_ - 0.15, s_ + 0.15, skip_edges=(5, 6))
                if p.tower_vane:
                    flagpole(c + (0.0 if not sq else 0.0), 0.0, zt)
            else:
                if p.tower_roof == "cone" and not sq:
                    zap = cone_roof(c, 0.0, rt - 0.02, rb, zt, 32)
                elif sq:
                    zap = cone_roof(c, 0.0, (rt - 0.02) * k_, rb * k_, zt, 4, rot=45.0, bell=False)
                else:
                    zap = cone_roof(c, 0.0, (rt - 0.02) / math.cos(math.pi / 8), rb / math.cos(math.pi / 8), zt, 8, rot=22.5, bell=False)
                fin = lathe("tower_finial", [(0.0, -0.1), (0.12, -0.1), (0.12, 0.0), (0.07, 0.12), (0.1, 0.22), (0.06, 0.32), (0.0, 0.34)],
                            segments=10, loc=(c, 0.0, zap - 0.02))
                tk_objs.append((fin, "iron"))
                if p.tower_vane:
                    vane(c, 0.0, zap + 0.3)
            # door from the walk into the tower
            for sgn_ in ((-1,) if side == "r" else ((1,) if side == "l" else (-1, 1))):
                if sq:
                    base = np.array([c + sgn_ * rb, walk_y, 0.0])
                    nrm = np.array([sgn_ * 1.0, 0.0, 0.0])
                else:
                    xx = math.sqrt(max(rb * rb - walk_y * walk_y, 0.01))
                    base = np.array([c + sgn_ * xx, walk_y, 0.0])
                    nrm = np.array([sgn_ * xx, walk_y, 0.0]) / rb
                tng = np.cross(np.array([0, 0, 1.0]), nrm)
                door(base, tng, nrm, H)
            # arrow loops on the field side
            for k, (aa, zz) in enumerate(((40.0, 0.42 * H), (90.0, 0.72 * H), (140.0, 0.42 * H), (90.0, H + 1.6))):
                ang = math.radians(aa)
                if sq:
                    nrm = np.array([0.0, 1.0, 0.0]) if 60 < aa < 120 else np.array([math.copysign(1.0, math.cos(ang)), 0.0, 0.0])
                    if 60 < aa < 120:
                        slit(c + (0.0 if k < 3 else 0.9), 0.0, math.pi / 2, zz, rsurf=rb)
                    else:
                        if (side == "r" and nrm[0] < 0) or (side == "l" and nrm[0] > 0) or side == "m":
                            continue
                        slit(c, 0.0, 0.0 if nrm[0] > 0 else math.pi, zz, rsurf=rb)
                else:
                    if (side == "r" and aa > 120) or (side == "l" and aa < 60):
                        continue
                    slit(c, 0.0, ang, zz, rsurf=rb)
            # lit windows on the city side
            if p.tower_window and not win_done:
                win_done = True
                if sq:
                    wx = c - 0.45 * rb if side == "r" else (c + 0.45 * rb if side == "l" else c)
                    base = np.array([wx, -rb, 0.0])
                    nrm = np.array([0.0, -1.0, 0.0])
                else:
                    aw = math.radians(-112.0 if side == "r" else (-68.0 if side == "l" else -90.0))
                    nrm = np.array([math.cos(aw), math.sin(aw), 0.0])
                    base = np.array([c, 0.0, 0.0]) + nrm * rb
                tng = np.cross(np.array([0, 0, 1.0]), nrm)
                window(base, tng, nrm, H + 1.75, 0.5, 0.85, lit=True)
                window(base, tng, nrm, 0.46 * H, 0.42, 0.7, lit=rtw.chance(0.5))
                lp = base + nrm * 0.5
                light("tower_window", (float(lp[0]), float(lp[1]), H + 1.7), color="#ffc37a", intensity=9.0, range=6.0, flicker=0.05)
        else:
            # ---- open-gorge half-round bastion: solid to the walk, a half-round open stage above
            ri = rb - 0.75
            low = lathe("bastion_low", talus + [(rb, z) for z in mids] + [(rb, H - 0.5), (rb + 0.12, H - 0.42), (rb + 0.12, H - 0.26), (rb, H - 0.18),
                                                                            (rb, H - 0.02), (0.0, H - 0.02)],
                        segments=18, loc=(c, 0.0, 0.0), angle=180.0, smooth_angle=60)
            tk_objs.append((low, "face"))
            leg = [(c - rt, 0.0), (c + rt, 0.0), (c + rt - 0.06, 0.9), (c + rb + 0.04, 2.1), (c + rb, 2.35), (c + rb, H - 0.02), (c - rb, H - 0.02),
                   (c - rb, 2.35), (c - rb - 0.04, 2.1), (c - rt + 0.06, 0.9)]
            # D-shaped gorge: the straight legs between the half-round and the city face, extruded along Y
            Vq = [(q[0], y, q[1]) for y in (-T / 2 + 0.01, 0.0) for q in leg]
            m_ = len(leg)
            Fq = [(j, (j + 1) % m_, m_ + (j + 1) % m_, m_ + j) for j in range(m_)] + [tuple(range(m_))[::-1]]
            kit.add("face", Vq, Fq, out=None)
            fm = _polar(c, 0.0, ri)
            has_roof = p.tower_roof != "battlement"
            crenellate(kit, fm, 0.0, math.pi * ri, H - 0.02, 0.75, rtw.fork("og"), breast=zt - H + 0.02, ends="merlon",
                       cap_ends=(True, True), merlons=not has_roof, zrows=3, pitch=1.7)
            if has_roof:
                zap = cone_roof(c, 0.0, rt - 0.02, rb, zt + 0.09, 18, angle=180.0, bell=p.tower_roof == "cone")
                # boarded gable on the open side
                gl = rt - 0.05
                for k in range(9):
                    u0 = -gl + 2 * gl * k / 9
                    u1 = u0 + 2 * gl / 9 - 0.006
                    um = max(abs(u0), abs(u1))
                    ztp = zt + 0.09 + (zap - zt - 0.09) * (1 - um / gl)
                    V, F = _block(c + u0, c + u1, -0.06, -0.01, zt + 0.09, zap, 0.004)
                    top_ = V[:, 2] > zt + 0.3
                    line_ = zt + 0.09 + (zap - zt - 0.09) * (1 - np.abs(V[:, 0] - c) / gl)
                    V[top_, 2] = np.maximum(zt + 0.15, line_[top_] - 0.12 - (zap - V[top_, 2]))
                    kit.add("woodv", V, F)
                V, F = _block(c - rb, c + rb, -0.2, 0.0, zt - 0.05, zt + 0.12, 0.01)
                kit.add("woodh", V, F)
                if p.tower_vane:
                    vane(c, 0.0, zap + 0.02)
            else:
                if p.tower_vane:
                    flagpole(c, ri * 0.55, H)
            for aa, zz in ((35.0, 0.45 * H), (90.0, 0.45 * H), (145.0, 0.45 * H), (60.0, H + 1.3), (120.0, H + 1.3)):
                slit(c, 0.0, math.radians(aa), zz, h=0.7, rsurf=rb)

    # ---------------------------------------------------------------- ivy
    ivy = float(p.ivy)
    riv = rng.fork("ivy")
    roots = []

    def ivy_patch(x0, x1, z0, z1, yplane, hanging=False):
        nu = max(3, int(math.ceil((x1 - x0) / 0.17)))
        nv = max(3, int(math.ceil((z1 - z0) / 0.17)))
        sd = riv.u(0, 100)
        uu = np.linspace(0, 1, nu + 1)
        vv = np.linspace(0, 1, nv + 1)
        U, Vg = np.meshgrid(uu, vv, indexing="xy")
        P = np.stack([x0 + U * (x1 - x0), np.zeros_like(U), z0 + Vg * (z1 - z0)], axis=-1).reshape(-1, 3)
        nz_ = _noise(P * np.array([1, 0, 1]) + sd, 0.35, int(sd)).reshape(U.shape)
        h = Vg if not hanging else 1 - Vg
        rad = np.abs(U - 0.5) * 2
        if not hanging:
            env = np.clip(0.22 + 1.6 * h, 0, 1) * (1 - 0.5 * np.clip((h - 0.55) / 0.45, 0, 1))
            m = env * (0.6 + 0.65 * nz_) - rad
            nzb = _noise(P * np.array([1, 0, 0]) + sd * 1.7, 0.45, int(sd) + 5).reshape(U.shape)
            m = np.minimum(m, (0.62 + 0.38 * nzb - h) * 3.0)
            m = np.clip(m / 0.3, 0, 1)
        else:
            env = 0.35 + 0.65 * np.sin(np.pi * np.clip(h * 1.15 + 0.08, 0, 1)) ** 0.7
            m = env * (0.75 + 0.5 * nz_) - rad - 0.18 * h * nz_
            m = np.clip(m / 0.35, 0, 1)
        if hanging:
            m *= np.clip((1 - Vg) * 1.0 + 0.6 - 0.9 * nz_ * Vg, 0, 1) > 0.25
        keep = []
        idx = {}
        for j in range(nv):
            for i in range(nu):
                if (m[j, i] + m[j, i + 1] + m[j + 1, i] + m[j + 1, i + 1]) / 4 > 0.12:
                    keep.append((j, i))
        if not keep:
            return
        V, F = [], []
        for (j, i) in keep:
            q = []
            for (jj, ii) in ((j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)):
                if (jj, ii) not in idx:
                    idx[(jj, ii)] = len(V)
                    mm = m[jj, ii]
                    d = 0.02 + 0.11 * mm ** 0.7 * (0.5 + 0.5 * nz_[jj, ii])
                    V.append((x0 + uu[ii] * (x1 - x0) + riv.u(-0.04, 0.04), yplane - d, z0 + vv[jj] * (z1 - z0) + riv.u(-0.04, 0.04)))
                q.append(idx[(jj, ii)])
            F.append(tuple(q))
        V = np.array(V)
        V[:, 0] = np.clip(V[:, 0], xl + 0.01, xr - 0.01)
        V[:, 2] = np.maximum(V[:, 2], 0.0)
        kit.add("ivy", V, F, out=(0, -1, 0))
        roots.append(((x0 + x1) / 2, (x1 - x0) / 2))
        # leaf clusters: low six-sided domes standing off the mat, denser where the mat is thick,
        # spilling past its outline so the edge is ragged and the mass is lumpy
        area = (x1 - x0) * (z1 - z0)
        nl_ = int(area * 16)
        LV, LF = [], []
        for _ in range(nl_):
            u, v = riv.u(0, 1), riv.u(0, 1)
            i, j = min(nu, int(round(u * nu))), min(nv, int(round(v * nv)))
            mm = m[j, i]
            if mm < 0.05 and not riv.chance(0.15):
                continue
            cx = x0 + u * (x1 - x0)
            cz = z0 + v * (z1 - z0)
            dpt = 0.02 + 0.11 * mm ** 0.7 * (0.5 + 0.5 * nz_[j, i])
            rx = riv.u(0.09, 0.19) * (0.6 + 0.5 * mm)
            rz = rx * riv.u(0.7, 1.1)
            ry = riv.u(0.05, 0.11)
            a0 = riv.u(0, 6.28)
            b = len(LV)
            LV.append((cx + riv.u(-0.03, 0.03), yplane - dpt - ry, cz + riv.u(-0.03, 0.03)))
            for k in range(6):
                a = a0 + k * math.pi / 3
                q = riv.u(0.8, 1.15)
                LV.append((cx + rx * q * math.cos(a), yplane - dpt * 0.6, max(0.01, cz + rz * q * math.sin(a))))
            for k in range(6):
                LF.append((b, b + 1 + k, b + 1 + (k + 1) % 6))
        if LF:
            LV = np.array(LV)
            LV[:, 0] = np.clip(LV[:, 0], xl + 0.01, xr - 0.01)
            kit.add("ivy", LV, LF, out=(0, -1, 0))

    if ivy > 0.04:
        n_iv = int(round(ivy * L / 6.0 + 0.35))
        cand = []
        if arcade:
            for bi, (x0, x1, *_r) in enumerate(arches):
                if in_stair(x0, x1) or (bi < len(used) and used[bi] == "door"):
                    continue
                cand.append((x0 + 0.04, x1 - 0.04, yc, _r[3] - 0.2))
            for (pa, pb) in piers:
                xm = (pa + pb) / 2
                if in_stair(pa, pb) or any(abs(xm - lx) < 0.6 for lx in lan_x) or pb - pa < 2.0:
                    continue
                cand.append((pa + 0.02, pb - 0.02, yf, zd - 0.2))
        else:
            for (a, b, y, ztop) in city_planes:
                cand.append((a, b, y, ztop))
        for k in range(min(n_iv, len(cand) * 2)):
            a, b, y, ztop = riv.pick(cand)
            w = min(b - a, riv.u(1.6, 3.0) * (0.7 + 0.5 * ivy))
            xc = riv.u(a + w / 2, b - w / 2) if b - a > w else (a + b) / 2
            if y == yc and arcade and riv.chance(0.6):
                xc = (a + w / 2) if riv.chance(0.5) else (b - w / 2)
            if any(abs(xc - lx) < w / 2 + 0.3 for lx in lan_x) and y != yc:
                continue
            hgt = min(ztop, riv.u(2.0, 3.2) + 4.5 * ivy * riv.u(0.5, 1.0))
            ivy_patch(xc - w / 2, xc + w / 2, 0.0, hgt, y - 0.005)
        if ivy > 0.4:
            for (a, b) in spans(ydf - 0.1, ydf, zd - 3.0, H, cut=stair_cut):
                nh = int((b - a) * (ivy - 0.35) / 9.0 + riv.u(0, 1))
                for k in range(nh):
                    w = riv.u(1.0, 2.4)
                    xc = riv.u(a + w / 2, max(a + w / 2 + 0.01, b - w / 2))
                    if any(abs(xc - lx) < w / 2 + 0.4 for lx in lan_x):
                        continue
                    ivy_patch(xc - w / 2, xc + w / 2, H + 0.05 - riv.u(1.4, 3.0) * (0.5 + ivy), H + 0.05, ydf - 0.06, hanging=True)

    # ---------------------------------------------------------------- banner
    if p.banner:
        bxs = sorted(spots, key=lambda x: abs(x)) if spots else [0.0]
        bx = bxs[0]
        if tx and any(abs(bx - c) < rt + 0.8 for c in tx):
            bx = max(xl + 1.0, min(xr - 1.0, bx))
        Lb = min(5.2, H * 0.6)
        wb = 1.3
        yb = ydf - 0.16
        zb_top = H - 0.16
        rod = cylinder("banner_rod", radius=0.022, depth=wb + 0.3, verts=8, loc=(bx, yb, zb_top + 0.04), rot=(0, 90, 0))
        tk_objs.append((rod, "iron"))
        for sx in (-1, 1):
            V, F = _block(bx + sx * (wb / 2 + 0.08) - 0.015, bx + sx * (wb / 2 + 0.08) + 0.015, yb - 0.02, ydf, zb_top + 0.02, zb_top + 0.06, 0.0)
            kit.add("iron", V, F)
            kn = sphere("banner_knob", radius=0.035, loc=(bx + sx * (wb / 2 + 0.17), yb, zb_top + 0.04), segments=8, rings=5)
            tk_objs.append((kn, "iron"))

        def bf(u, v):
            zbot = zb_top - Lb + 0.5 * (1 - abs(2 * u - 1))
            z = zb_top + (zbot - zb_top) * v
            y = yb - 0.05 * math.sin(u * math.pi * 3 + v * 1.7) * (0.25 + 0.75 * v) - 0.1 * v * v
            return (bx - wb / 2 + u * wb, y, z)
        ban = surface("banner", bf, nu=10, nv=16, thickness=0.004)
        tk_objs.append((ban, "canvas"))
        part([ban], "banner", pivot=(bx, yb, zb_top), motion="flutter", amp=0.08, speed=0.35)

    # ---------------------------------------------------------------- materials, weathering
    lan = list(lan_pts)
    gk2 = 0.35 + 1.1 * gk
    mk2 = mk

    def g_stone(co, n):
        x, y, z = co[:, 0], co[:, 1], co[:, 2]
        nzv = n[:, 2]
        vert = (np.abs(nzv) < 0.6).astype(float)
        out = 0.55 * np.clip(1 - z / 0.9, 0, 1)
        st_ = _streak(x, seed)
        f1 = np.clip(1 - (zsc - z) / 3.2, 0, 1) * (z < zsc)
        f2 = np.clip(1 - (zd - z) / 2.6, 0, 1) * (z < zd + 0.01)
        f3 = np.clip(1 - (H + 1.0 - z) / 3.5, 0, 1) * (n[:, 1] > 0.5)
        out = np.maximum(out, vert * _streak(x + 3.7, seed + 1) * np.maximum.reduce([0.6 * f1, 0.45 * f2, 0.5 * f3]) * (0.6 + 0.4 * st_))
        out = np.maximum(out, (nzv < -0.5) * 0.35)
        out = np.maximum(out, 0.12 * _noise(co, 1.3, seed + 4))
        for (lx, ly, lz) in lan:
            d = np.exp(-((x - lx) / (0.22 + 0.14 * np.clip((z - lz) / 1.2, 0, 1))) ** 2) * np.clip((z - lz - 0.1) / 0.3, 0, 1) * np.clip(1 - (z - lz - 0.2) / 1.3, 0, 1) ** 1.5 * (np.abs(y - ly) < 0.9)
            out = np.maximum(out, 0.75 * d)
        return np.clip(out * gk2, 0, 1)

    def s_stone(co, n):
        x, y, z = co[:, 0], co[:, 1], co[:, 2]
        nm = _noise(co, 0.6, seed + 7)
        out = np.clip(1 - z / 1.1, 0, 1) * np.clip((nm - 0.25) * 2.0, 0, 1)
        out = np.maximum(out, (n[:, 2] > 0.55) * 0.85 * np.clip((nm - 0.2) * 2.2, 0, 1))
        out = np.maximum(out, (n[:, 1] > 0.5) * np.clip(1 - z / 4.5, 0, 1) * 0.7 * nm)
        for (rx, rw) in roots:
            out = np.maximum(out, np.clip(1 - np.abs(x - rx) / (rw + 0.4), 0, 1) * np.clip(1 - z / 2.0, 0, 1) * 0.8)
        return np.clip(out * mk2 * 1.15, 0, 1)

    def g_tower(co, n):
        z = co[:, 2]
        out = 0.5 * np.clip(1 - z / 1.2, 0, 1)
        out = np.maximum(out, 0.18 * _noise(co, 2.0, seed + 6))
        out = np.maximum(out, (n[:, 2] < -0.5) * 0.3)
        return np.clip(out * gk2, 0, 1)

    def w_tread(co, n):
        return np.clip((n[:, 2] > 0.8) * (0.4 + 0.6 * _noise(co, 0.3, seed + 9)) * wk * 1.2, 0, 1)

    if p.facing == "ashlar":
        facem = mat("ashlar_limestone", grime=1.0, wear=0.6 + wk)
    else:
        facem = mat("rubble_fieldstone", grime=1.0, wear=0.6 + wk)
    dressm = mat("stone_smooth", p.stone_tint, wear=0.6 + wk)
    ironm = mat("iron_wrought")
    woodm = mat("wood_oak", "#6a4b33")
    glassm = mat("glass_lantern", glow=3.2)
    darkm = ironm
    objs = []
    o = kit.finish("face", facem, 30)
    if o is not None:
        if p.facing == "brick_patched":
            brick = mat("brick_red")
            ph = _phases(seed + 11, 3)

            def pred(cn, nn, ph=ph):
                v = 0.5 + 0.5 * math.sin(cn.x * 0.71 + ph[0] + 1.3 * math.sin(cn.z * 0.53 + ph[1])) * math.sin(cn.z * 0.9 + ph[2])
                top = cn.z > H + 0.95 and cn.z < H + 2.2 and math.sin(cn.x * 0.37 + ph[1]) > -0.2
                return top or (v > 0.86 and cn.z > 1.5)
            assign_faces(o, brick, pred)
        paint(o, grime=g_stone, special=s_stone)
        objs.append(o)
    for key, m_, ang in (("dress", dressm, 30), ("tread", dressm, 30), ("walk", dressm, 30)):
        o = kit.finish(key, m_, ang)
        if o is not None:
            paint(o, grime=g_stone, special=s_stone, wear=(w_tread if key in ("tread", "walk") else None))
    for key, m_ in (("iron", ironm), ("dark", darkm)):
        o = kit.finish(key, m_, 35)
        if o is not None:
            paint(o, special=mask_mul(noise_mask(0.15, seed=seed + 2, lo=0.3, hi=0.8), 0.6))
    for key in ("woodv", "woodh"):
        o = kit.finish(key, woodm, 30)
        if o is not None:
            paint(o, grime=lambda co, n: np.clip(0.3 + 0.5 * np.clip(1 - co[:, 2] / 0.6, 0, 1), 0, 1) * gk2 * 0.7,
                  special=mask_mul(noise_mask(0.4, seed=seed + 5, lo=0.4, hi=0.8), mk))
    kit.finish("glass", glassm, 30)
    kit.finish("window", mat("window_lit", "#ffc37a", glow=3.0, curtain=0.4), 30)
    o = kit.finish("ivy", mat("hedge", "#3f5c2d"), 70)
    canv = None
    for (ob, kind) in tk_objs:
        if kind == "face":
            assign(ob, facem)
            paint(ob, grime=g_tower, special=s_stone)
        elif kind == "iron":
            assign(ob, ironm)
            paint(ob, special=mask_mul(noise_mask(0.1, seed=seed + 3, lo=0.3, hi=0.8), 0.6))
        elif kind == "wood":
            assign(ob, woodm)
            paint(ob, grime=height_ramp(0.0, 0.4))
        elif kind == "roof":
            assign(ob, mat("roof_tile_clay"))
            paint(ob, special=lambda co, n: np.clip((n[:, 1] > 0.2) * 0.4 * mk + 0.5 * mk * np.clip(1 - (co[:, 2] - zt) / 1.5, 0, 1), 0, 1),
                  grime=lambda co, n: np.clip(0.25 + 0.35 * np.clip(1 - (co[:, 2] - zt) / 1.0, 0, 1), 0, 1) * gk2)
        elif kind == "canvas":
            if canv is None:
                canv = mat("canvas", p.banner_color, stripe=0.18, tint2=p.banner_color2)
            assign(ob, canv)
            paint(ob, special=0.3, grime=height_ramp(H - 6.0, H - 4.0))
    for (objs_v, piv) in vane_parts:
        part(objs_v, "weathervane", pivot=piv, motion="spin", axis="Z")

    # ---------------------------------------------------------------- sockets
    xw = 0.0
    if p.tower == "mid":
        xw = min(xr - 1.0, rt + 1.5)
    socket("walk", "attach", (xw, (ydf + yp) / 2, H), role="walk")
    for i, x in enumerate(spots):
        socket("lantern_spot_%d" % (i + 1), "attach", (x, yplate, zl), role="lantern")
    print("DBG tris kit=%d lanterns=%d spots=%d bays=%d arcade=%s D=%.2f rt=%.2f zsc=%.2f" % (kit.tris, len(lan_x), len(spots), len(bays), arcade, D, rt, zsc))
