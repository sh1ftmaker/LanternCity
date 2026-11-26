"""The plan of the hub city (host python, stdlib only): pure geometry, no assets.

    plan(P) -> {"streets", "junctions", "blocks", "rows", "courts", "gaps", "features", "wall", "plaza", ...}

The city is radial-concentric on a polygonal lattice. Everything is derived from three radii and the number of
radials - nothing is positioned by hand:

    centre      the landmark every inner avenue ends on
    plaza       a regular N-gon (vertices on the radials, radius r_plaza); building fronts stand on its edges
    avenues     inner radials from the plaza to the ring (only on `inner` radials: the others are closed by a
                feature building that faces the centre across the plaza)
    ring        one ring street, a polygon with its vertices on the radials (radius r_ring): between two radials
                it is a straight chord, so every block front is straight and every row of houses is a plain row
    outer radials  boulevards on the cardinal radials (they end in a town gate), streets on the diagonals (they
                end on a wall tower), and a lane from the middle of every ring chord (it ends on a wall tower too)
    wall        the town wall, a polygon with its vertices on the radials (radius r_wall), a wall lane inside it

Because ring and wall bend ON the radials, a radial meets them symmetrically and the junction plate is one
parametric piece (street_junction, `sweep` = half the bend). The price of straight fronts on a polygon is that block
corners are not right angles; plan() solves every corner by rule (see corner()) and what the rule leaves open
becomes a designed place - a corner court, a garden gap, a feature front - instead of a leftover.

Frame: X east, Y north, metres. Angles in degrees, counter-clockwise from +X. Radial k points at -90 + k * 360 / N
(k = 0 is south: the main gate).
"""
import math

CLASSES = {
    # width = building line to building line, carriage = carriageway (== width: shared surface, no kerbs)
    "avenue":    {"width": 12.0, "carriage": 6.5, "rank": 5},
    "boulevard": {"width": 12.0, "carriage": 6.0, "rank": 4},
    "ring":      {"width": 10.0, "carriage": 5.5, "rank": 3},
    "street":    {"width": 9.0, "carriage": 5.0, "rank": 2},
    "lane":      {"width": 5.5, "carriage": 5.5, "rank": 1},
}
RANK = {"plaza": 6, "wall_lane": 0, "rear": -1}
RANK.update({k: v["rank"] for k, v in CLASSES.items()})

PARAMS = {
    "radials": 8,
    "r_plaza": 30.0, "r_ring": 66.0, "r_wall": 108.0,
    "inner": (0, 2, 6),            # radials that carry an avenue from the plaza to the ring (S, E, W)
    "hall": 4,                     # the radial whose plaza corner the hall closes (N: it faces the main avenue)
    "depth": 8.0,                  # depth of a building row
    "wall_t": 2.0, "wall_lane": 5.0,
    "gate_w": 11.0, "gate_d": 4.0, "gate_pass": 3.8,
    "approach": 34.0,              # length of the road outside the main gate
}


# ------------------------------------------------------------------------------------------ 2D helpers

def D(deg):
    a = math.radians(deg)
    return (math.cos(a), math.sin(a))


def add(a, b, s=1.0):
    return (a[0] + b[0] * s, a[1] + b[1] * s)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def mul(a, s):
    return (a[0] * s, a[1] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def norm(a):
    return math.hypot(a[0], a[1])


def unit(a):
    n = norm(a) or 1.0
    return (a[0] / n, a[1] / n)


def left(a):
    return (-a[1], a[0])


def rot(v, deg):
    c, s = D(deg)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def ang(v):
    return math.degrees(math.atan2(v[1], v[0]))


def isect(p, d, q, e):
    """intersection of the lines p + t d and q + u e (None when parallel)"""
    den = cross(d, e)
    if abs(den) < 1e-9:
        return None
    t = cross(sub(q, p), e) / den
    return add(p, d, t)


def mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def rnd(p, n=3):
    return (round(p[0], n), round(p[1], n))


def area(poly):
    return 0.5 * sum(cross(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def centroid(poly):
    a = area(poly) or 1e-9
    cx = sum((poly[i][0] + poly[(i + 1) % len(poly)][0]) * cross(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))) / (6 * a)
    cy = sum((poly[i][1] + poly[(i + 1) % len(poly)][1]) * cross(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))) / (6 * a)
    return (cx, cy)


def seg_dist(p, a, b):
    """distance from p to the segment a b"""
    d = sub(b, a)
    t = max(0.0, min(1.0, dot(sub(p, a), d) / (dot(d, d) or 1e-9)))
    return norm(sub(p, add(a, d, t)))


def inside(poly, p):
    c = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]):
            c = not c
    return c


# ------------------------------------------------------------------------------------------ junction plates

ARM_AXES = ("e", "n", "w", "s")          # counter-clockwise


def junction(pos, out_deg, arms, sweep=0.0, crossing=2.6):
    """One street_junction plate. `out_deg` = world direction of its local +Y (arm n); arms = {name: (width, carriage)}
    for the arms that exist. Follows the asset's contract: e leaves along (cos t, -sin t), w along (-cos t, -sin t),
    the corner between two neighbouring arms is where their facing building lines cross, an arm's reach is the
    further of its two corners along its axis (at least width / 2).
    -> {"pos", "rot", "sweep", "arms": {name: {width, carriage, reach, axis (world), cut (world point on the axis)}},
        "corners": {(a, b): world point}, "outline": [world points]}"""
    c, s = D(sweep)
    local = {"n": (0.0, 1.0), "s": (0.0, -1.0), "e": (c, -s), "w": (-c, -s)}
    r = out_deg - 90.0
    have = [a for a in ARM_AXES if a in arms and arms[a][0] > 0]
    have.sort(key=lambda a: ang(local[a]) % 360.0)
    A = {a: {"width": arms[a][0], "carriage": min(arms[a][1], arms[a][0]), "ax": local[a], "reach": arms[a][0] / 2} for a in have}
    corners = {}
    for i, a in enumerate(have):
        b = have[(i + 1) % len(have)]
        if a == b:
            continue
        ua, ub = A[a]["ax"], A[b]["ax"]
        # a's left building line and b's right building line
        p = isect(mul(left(ua), A[a]["width"] / 2), ua, mul(left(ub), -A[b]["width"] / 2), ub)
        if p is None or dot(p, ua) < -1e-6 or dot(p, ub) < -1e-6:
            continue
        corners[(a, b)] = p
        A[a]["reach"] = max(A[a]["reach"], dot(p, ua))
        A[b]["reach"] = max(A[b]["reach"], dot(p, ub))
    for a in have:
        # room for the pedestrian crossing the plate lays across a kerbed arm, between the kerb's curve and the cut
        A[a]["reach"] += crossing if A[a]["carriage"] < A[a]["width"] - 0.7 else 0.0
        A[a]["reach"] = math.ceil(A[a]["reach"] * 20 - 1e-6) / 20       # to 5 cm, never short
    outline = []
    for i, a in enumerate(have):
        ua, h, re = A[a]["ax"], A[a]["width"] / 2, A[a]["reach"]
        outline += [add(mul(ua, re), left(ua), -h), add(mul(ua, re), left(ua), h)]
        b = have[(i + 1) % len(have)]
        if (a, b) in corners:
            outline.append(corners[(a, b)])
    W = lambda p: add(pos, rot(p, r))
    out = {"pos": rnd(pos), "rot": r % 360.0, "sweep": sweep, "arms": {}, "corners": {k: W(p) for k, p in corners.items()},
           "outline": [W(p) for p in outline]}
    for a in have:
        ax = rot(A[a]["ax"], r)
        out["arms"][a] = {"width": A[a]["width"], "carriage": A[a]["carriage"], "reach": A[a]["reach"], "axis": ax,
                          "cut": add(pos, ax, A[a]["reach"])}
    return out


# ------------------------------------------------------------------------------------------ block corners

def corner(turn, d, rank_in, rank_out):
    """How two rows of depth d meet at a block corner. `turn` = the left turn (degrees) from the edge that arrives
    to the edge that leaves, going counter-clockwise round the block (> 0: the block's corner points into the street).
    -> (kind, trim_in, trim_out, more): how far the arriving row stops short of the corner and how far from it the
    leaving row begins.

      through   |turn| <= 12              the rows run on
      chamfer   turn < -12                the block is hollow here (the plaza's corners): a feature building stands
                                          across the corner, facing the open space; `more` = its width is chosen
                                          by the caller, the trims follow from it (chamfer_trim)
      bend      12 < turn <= 60           both rows stop d tan(turn / 2) short so that their backs just touch; the
                                          wedge between the fronts is a garden gap (a wall, a gate, trees behind)
      corner    turn > 60                 the row on the higher street owns the corner; `more` = "in" | "out"
                 turn <= 90 (obtuse block corner): the owner runs up to the corner, the other row begins d sin(turn)
                                          along its edge, where its flank touches the owner's back corner: the
                                          wedge in front of the owner's flank is a corner court
                 turn > 90 (acute block corner): the owner stops d cot short, so that its flank does not stand out
                                          into the side street; the other row begins d tan(turn / 2) along; the
                                          triangle at the tip is a corner court, and what is left open between the
                                          owner's back and the other row is closed by a yard wall"""
    if abs(turn) <= 12.0:
        return "through", 0.0, 0.0, None
    if turn < 0:
        return "chamfer", 0.0, 0.0, None
    if abs(turn - 90.0) < 1.0:
        turn = 90.0
    t = math.radians(turn)
    if turn <= 60.0:
        p = d * math.tan(t / 2)
        return "bend", p, p, None
    own = "in" if rank_in >= rank_out else "out"
    e = max(0.0, -d * math.cos(t) / math.sin(t))                 # the owner's set-back (acute corners only)
    s = d * math.sin(t) if turn <= 90.0 else d * math.tan(t / 2)
    return ("corner", e, s, own) if own == "in" else ("corner", s, e, own)


def chamfer_trim(turn, w):
    """a feature building of width w across a hollow corner: each row stops this far from the corner"""
    return (w / 2) / math.cos(math.radians(abs(turn)) / 2)


# ------------------------------------------------------------------------------------------ the plan

def plan(P=None):
    Q = dict(PARAMS)
    Q.update(P or {})
    N = int(Q["radials"])
    step = 360.0 / N
    half = step / 2
    R0, R1, RW, d = Q["r_plaza"], Q["r_ring"], Q["r_wall"], Q["depth"]
    ch = math.cos(math.radians(half))
    th = math.tan(math.radians(half))
    inner = [k % N for k in Q["inner"]]
    cardinal = [k for k in range(N) if k % (N // 4) == 0] if N % 4 == 0 else list(range(N))
    TH = lambda k: -90.0 + k * step
    U = lambda k: D(TH(k))                                          # radial k, outward
    UM = lambda k: D(TH(k) + half)                                  # the bisector of sector k (between radial k and k + 1)
    C = CLASSES
    wA, wB, wR, wS, wL = (C[n]["width"] for n in ("avenue", "boulevard", "ring", "street", "lane"))
    out_cls = lambda k: "boulevard" if k in cardinal else "street"

    streets, junctions, blocks, courts, gaps, features = [], [], [], [], [], []

    def street(name, cls, a, b, **kw):
        s = {"name": name, "cls": cls, "a": rnd(a), "b": rnd(b), "width": C[cls]["width"], "carriage": C[cls]["carriage"]}
        s.update(kw)
        streets.append(s)
        return s

    # ---- the plaza: N-gon, vertices on the radials; a mouth where an avenue enters -------------------------
    mouth_r = R0 - wA / (2 * math.tan(math.radians(90.0 - half)))      # the cut is where the polygon is as wide as the avenue
    PV = [mul(U(k), R0) for k in range(N)]
    plaza = {"radius": R0, "sides": N, "mouth": wA, "mouths": inner, "mouth_r": mouth_r, "verts": [rnd(p) for p in PV],
             "apothem": R0 * ch}

    # ---- junction plates ---------------------------------------------------------------------------------
    a1 = R1 * ch                                                    # the ring's apothem (distance of a chord's middle)
    JV, JM = {}, {}
    for k in range(N):
        arms = {"n": (C[out_cls(k)]["width"], C[out_cls(k)]["carriage"]), "e": (wR, C["ring"]["carriage"]), "w": (wR, C["ring"]["carriage"])}
        if k in inner:
            arms["s"] = (wA, C["avenue"]["carriage"])
        j = junction(mul(U(k), R1), TH(k), arms, sweep=half)
        j.update(name=f"jv{k}", kind="ring_radial", k=k)
        JV[k] = j
        junctions.append(j)
        j = junction(mul(UM(k), a1), TH(k) + half, {"n": (wL, wL), "e": (wR, C["ring"]["carriage"]), "w": (wR, C["ring"]["carriage"])})
        j.update(name=f"jm{k}", kind="ring_lane", k=k)
        JM[k] = j
        junctions.append(j)

    # ---- the wall and the lane inside it -----------------------------------------------------------------
    aw = RW * ch - Q["wall_t"] / 2                                  # apothem of the wall's city face
    ar = aw - Q["wall_lane"]                                        # ... and of the back line of the outer blocks
    WV = [mul(U(k), RW) for k in range(N)]
    wall = {"radius": RW, "verts": [rnd(p) for p in WV], "mids": [rnd(mid(WV[k], WV[(k + 1) % N])) for k in range(N)],
            "gates": cardinal, "face_apothem": aw, "rear_apothem": ar}

    def chord_line(apothem, k):
        """the line of sector k's chord at this apothem: (point, direction of increasing angle)"""
        return mul(UM(k), apothem), left(UM(k))

    # ---- streets -----------------------------------------------------------------------------------------
    for k in inner:
        street(f"avenue{k}", "avenue", mul(U(k), mouth_r), JV[k]["arms"]["s"]["cut"], k=k, end_a="table", zone="inner")
    for k in range(N):
        # an outer radial runs from the ring to the back line of the blocks, where the wall lane's paving begins
        p, t = chord_line(ar, k)
        end = isect((0, 0), U(k), p, t)
        street(f"radial{k}", out_cls(k), JV[k]["arms"]["n"]["cut"], end, k=k, end_b="table", zone="outer")
        end = mul(UM(k), ar)
        street(f"lane{k}", "lane", JM[k]["arms"]["n"]["cut"], end, k=k, zone="outer")
        # the ring: two half chords per sector (jv k -> jm k -> jv k+1)
        street(f"ring{k}a", "ring", JV[k]["arms"]["w"]["cut"], JM[k]["arms"]["e"]["cut"], k=k, zone="ring")
        street(f"ring{k}b", "ring", JM[k]["arms"]["w"]["cut"], JV[(k + 1) % N]["arms"]["e"]["cut"], k=k, zone="ring")

    # ---- blocks: polygons, counter-clockwise, every edge tagged with what it fronts --------------------------
    def radial_line(k, side, w):
        """the building line of radial k on its left (+1: towards radial k + 1) or right (-1) side"""
        return mul(left(U(k)), side * w / 2), U(k)

    ring_out = lambda k: chord_line(a1 + wR / 2, k)
    ring_in = lambda k: chord_line(a1 - wR / 2, k)
    rear = lambda k: chord_line(ar, k)

    # outer blocks: two per sector, either side of the lane
    for k in range(N):
        k1 = (k + 1) % N
        lane_r = (mul(left(UM(k)), -wL / 2), UM(k))                 # the lane's building line towards radial k
        lane_l = (mul(left(UM(k)), wL / 2), UM(k))
        ra = radial_line(k, 1, C[out_cls(k)]["width"])
        rb = radial_line(k1, -1, C[out_cls(k1)]["width"])
        A = isect(*ring_out(k), *ra)
        B = isect(*ring_out(k), *lane_r)
        Cc = isect(*lane_r, *rear(k))
        Dd = isect(*ra, *rear(k))
        blocks.append({"name": f"outer{k}a", "zone": "outer", "k": k, "sector": k, "poly": [A, Dd, Cc, B],
                       "fronts": [out_cls(k), "rear", "lane", "ring"], "streets": [f"radial{k}", None, f"lane{k}", f"ring{k}a"]})
        A = isect(*ring_out(k), *lane_l)
        B = isect(*ring_out(k), *rb)
        Cc = isect(*rb, *rear(k))
        Dd = isect(*lane_l, *rear(k))
        blocks.append({"name": f"outer{k}b", "zone": "outer", "k": k, "sector": k, "poly": [A, Dd, Cc, B],
                       "fronts": ["lane", "rear", out_cls(k1), "ring"], "streets": [f"lane{k}", None, f"radial{k1}", f"ring{k}b"]})

    # inner blocks: one between each two consecutive avenues
    ins = sorted(inner)
    for i, ka in enumerate(ins):
        kb = ins[(i + 1) % len(ins)]
        span = (kb - ka) % N or N
        ks = [(ka + j) % N for j in range(span)]                    # the sectors of this block
        poly, fronts, names = [], [], []
        la = radial_line(ka, 1, wA)
        lb = radial_line(kb, -1, wA)
        # along avenue ka outward
        poly.append(isect(*la, PV[ka], sub(PV[(ka + 1) % N], PV[ka])))
        fronts.append("avenue")
        names.append(f"avenue{ka}")
        poly.append(isect(*la, *ring_in(ks[0])))
        # the ring's inner side, chord by chord
        for j, kk in enumerate(ks):
            fronts.append("ring")
            names.append(f"ring{kk}")
            nxt = isect(*ring_in(kk), *ring_in(ks[j + 1])) if j + 1 < len(ks) else isect(*ring_in(kk), *lb)
            poly.append(nxt)
        # back along avenue kb
        fronts.append("avenue")
        names.append(f"avenue{kb}")
        poly.append(isect(*lb, PV[kb], sub(PV[(kb - 1) % N], PV[kb])))
        # the plaza's edges, back to the start
        for j in range(span - 1, 0, -1):
            fronts.append("plaza")
            names.append("plaza")
            poly.append(PV[(ka + j) % N])
        fronts.append("plaza")
        names.append("plaza")
        blocks.append({"name": f"inner{ka}", "zone": "inner", "k": ka, "sector": ks[len(ks) // 2], "poly": poly, "fronts": fronts,
                       "streets": names, "span": ks})

    # ---- rows: one per fronted edge, its ends trimmed by the corner rule ------------------------------------
    rows = []
    for b in blocks:
        poly = b["poly"]
        n = len(poly)
        assert area(poly) > 0, b["name"]
        ends = {}
        for i in range(n):                                          # the corner at poly[i]: edge i - 1 arrives, edge i leaves
            fi, fo = b["fronts"][(i - 1) % n], b["fronts"][i]
            t_in = unit(sub(poly[i], poly[(i - 1) % n]))
            t_out = unit(sub(poly[(i + 1) % n], poly[i]))
            turn = math.degrees(math.atan2(cross(t_in, t_out), dot(t_in, t_out)))
            V = poly[i]
            kind, tin, tout, more = corner(turn, d, RANK[fi], RANK[fo])
            if "rear" in (fi, fo):
                # the back line of an outer block (the wall lane runs along it): the row of the street owns the corner
                # and stops short where its flank would stand out into the lane; the garden wall of the back line
                # begins where that row's back corner meets it
                t = math.radians(turn)
                ends[i] = ("end", tin, tout, None, turn, d / math.sin(t))
                if turn > 91.0:
                    own_t, sgn, e = (t_in, 1, tin) if fo == "rear" else (t_out, -1, tout)
                    oth_t = t_out if fo == "rear" else t_in
                    tri = [rnd(V), rnd(add(V, oth_t, sgn * d / math.sin(t))), rnd(add(V, own_t, -sgn * e))]
                    courts.append({"kind": "tip", "block": b["name"], "poly": tri if sgn > 0 else tri[::-1], "fronts": (fi, fo), "vertex": rnd(V),
                                   "lane": True})
                continue
            vk = round((ang(V) + 90.0) / step) % N                   # the radial this corner lies on (plaza / ring corners)
            if kind == "chamfer":
                hall = fi == "plaza" and vk == Q["hall"] % N
                fw = Q.get("feature_w", 9.0)
                w = Q.get("hall_w", 24.0) if hall else (fw.get(vk, 9.0) if isinstance(fw, dict) else fw)
                tin = tout = chamfer_trim(turn, w)
                o = unit(sub(t_out, t_in))                           # into the hollow, i.e. towards the open space
                front = add(V, o, (w / 2) * math.tan(math.radians(abs(turn)) / 2))
                features.append({"kind": "hall" if hall else "plaza_corner", "block": b["name"], "pos": rnd(front), "face": o,
                                 "width": w, "k": vk, "front": fo})
            elif kind == "bend":
                a_, b_ = add(V, t_in, -tin), add(V, t_out, tout)
                gaps.append({"kind": "garden", "block": b["name"], "a": rnd(a_), "b": rnd(b_), "vertex": rnd(V), "k": vk,
                             "face": unit(left(sub(a_, b_))), "front": fo,
                             "vista": f"radial{vk}"})
            elif kind == "corner":
                t = math.radians(turn)
                if more == "in":
                    own_t, oth_t, e, s, sgn = t_in, t_out, tin, tout, 1
                else:
                    own_t, oth_t, e, s, sgn = t_out, t_in, tout, tin, -1
                # the owner's flank end on its own edge, and where the owner's back corner meets the other edge
                p_own = add(V, own_t, -sgn * e)
                if turn > 91.0:
                    reach = d / math.sin(t)
                    p_oth = add(V, oth_t, sgn * reach)
                    courts.append({"kind": "tip", "block": b["name"], "poly": [rnd(V), rnd(p_own), rnd(p_oth)] if sgn < 0 else [rnd(V), rnd(p_oth), rnd(p_own)],
                                   "fronts": (fi, fo), "vertex": rnd(V)})
                    if s - reach > 0.5:
                        gaps.append({"kind": "yard", "block": b["name"], "a": rnd(add(V, oth_t, sgn * reach)), "b": rnd(add(V, oth_t, sgn * s)),
                                     "vertex": rnd(V), "front": fo if more == "in" else fi})
                elif turn < 89.0:
                    nrm_own = left(own_t)
                    q = add(V, nrm_own, d)                           # the owner's back corner
                    p_oth = add(V, oth_t, sgn * s)
                    courts.append({"kind": "wedge", "block": b["name"], "poly": [rnd(V), rnd(p_oth), rnd(q)] if sgn > 0 else [rnd(V), rnd(q), rnd(p_oth)],
                                   "fronts": (fi, fo), "vertex": rnd(V)})
            ends[i] = (kind, tin, tout, more, turn)
        for i in range(n):
            f = b["fronts"][i]
            if f == "rear":
                p0, p1 = poly[i], poly[(i + 1) % n]
                t = unit(sub(p1, p0))
                gaps.append({"kind": "rear", "block": b["name"], "a": rnd(add(p0, t, ends[i][5])), "b": rnd(add(p1, t, -ends[(i + 1) % n][5])),
                             "front": "wall_lane"})
                continue
            p0, p1 = poly[i], poly[(i + 1) % n]
            t = unit(sub(p1, p0))
            k0, k1 = ends[i], ends[(i + 1) % n]
            a_, b_ = add(p0, t, k0[2]), add(p1, t, -k1[1])
            L = dot(sub(b_, a_), t)
            if L < 3.4:
                continue
            rows.append({"block": b["name"], "zone": b["zone"], "sector": b["sector"], "front": f, "street": b["streets"][i], "a": rnd(a_), "b": rnd(b_),
                         "len": round(L, 3), "dir": t,
                         # what stands at each end: "owner" = this row holds a street corner there
                         "start": ("owner" if k0[0] == "corner" and k0[3] == "out" else k0[0]),
                         "end": ("owner" if k1[0] == "corner" and k1[3] == "in" else k1[0])})

    # ---- where the outer streets end: on a gate, or on a tower of the wall -----------------------------------
    ends = []
    for k in range(N):
        ends.append({"kind": "gate" if k in cardinal else "tower", "street": f"radial{k}", "pos": rnd(WV[k]), "out": U(k), "k": k})
        ends.append({"kind": "mid_tower", "street": f"lane{k}", "pos": rnd(mid(WV[k], WV[(k + 1) % N])), "out": UM(k), "k": k})

    return {"params": Q, "N": N, "step": step, "plaza": plaza, "streets": streets, "junctions": junctions, "blocks": blocks, "rows": rows,
            "courts": courts, "gaps": gaps, "features": features, "wall": wall, "ends": ends, "cardinal": cardinal, "inner": inner,
            "ring_apothem": a1}
