"""Seeded layout generator for the lantern hub city (host python, stdlib only).

    generate(seed=1, **overrides) -> dict      (TSQ_TOWN=city tools/town.py gen -> out/city/layout.json)

The output has the town's format (town/layout.py): items, regions, terrain, shots, spawn - so the whole pipeline
(build, terrain, resolve, bake, the walk page) takes it as it is.

Placement is a strategy in five scales, each deriving from the one above; nothing is positioned by hand:

  1 city      city/plan.py: centre, plaza, avenues, ring, radials, lanes, wall. Every street ends ON something
              (the centre tower, a gate, a wall tower, a garden wall with a fountain): no vista runs out into nothing.
  2 district  each front belongs to a zone (plaza, avenue, ring, sector theme) with its own palette: building
              families and heights, the lamp family, the banner colour, the paving, the loose goods (ZONES, THEMES).
  3 block     rows of lots along the building lines, corners solved by rule (plan.corner): the higher street owns
              the corner and gets a corner building; what the geometry leaves over becomes a court or a garden gap.
  4 street    furniture stands on a module along the street (lamps first, in the family of the street's class,
              in pairs across an avenue, zigzag along a lesser street), trees between lamps, benches under trees,
              goods at party walls (never in front of a door or window), bollards at lane mouths.
  5 place     the plaza and the courts are set out from their own centre and axes: ring of lamps, bench pairs,
              a terrace in front of the cafe, lantern trees either side of every avenue mouth.

Variety without clones: buildings are drawn from a pool of prototypes (asset, variant, seed); a row never repeats
its neighbour, a prototype is not used again within CLONE m, and each row is scaled by a few per cent to fit its
front exactly, so no two rows are alike although the meshes are shared.
"""
import importlib.util
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import plan as PL  # noqa: E402
from plan import D, add, sub, mul, dot, cross, norm, unit, left, rot as rot2d, ang, mid, rnd, area, centroid, inside  # noqa: E402,F401

_spec = importlib.util.spec_from_file_location("town_layout", os.path.join(ROOT, "town", "layout.py"))
tl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tl)

EYE = 1.65
KERB = 0.12
CLONE = 46.0           # a building prototype (asset, variant, seed) is not used again within this distance
ALIKE = 17.0           # ... and the same asset + variant (another seed) not within this
FIT = (0.93, 1.08)     # a row is scaled within these limits to fit its front
BLD_DEPTH = 8.0

PARAMS = dict(PL.PARAMS)
PARAMS.update({
    "seed": 1,
    "feature": {1: ("hotel", 12.0), 7: ("cafe_gallery", 12.0), 3: ("tower_house", 9.0), 5: ("shop_corner", 9.0)},
    "hall_w": 24.0, "hall_d": 12.0,
    "tower_h": 32.0,
    "density": 1.0,
    "outside": 240.0,              # ground beyond the wall
})

# ---- districts ------------------------------------------------------------------------------------------
# weights of the building families of a front, the storeys it aims at, how often a party wall carries goods
ZONES = {
    "plaza":  {"w": {"shop_tailor": 3, "shop_luggage": 2, "house_stone": 3, "townhouse_narrow": 2, "house_timber": 1}, "storeys": 3.4, "goods": 0.25},
    "avenue": {"w": {"shop_tailor": 3, "shop_luggage": 3, "house_timber": 2, "townhouse_narrow": 2, "house_stone": 2}, "storeys": 3.0, "goods": 0.45},
    "ring":   {"w": {"house_stone": 3, "townhouse_narrow": 3, "house_timber": 3, "shop_luggage": 1, "shop_tailor": 1}, "storeys": 2.8, "goods": 0.4},
    "lane":   {"w": {"townhouse_narrow": 5, "house_timber": 2, "house_stone": 2}, "storeys": 2.6, "goods": 0.7},
}
# the outer sectors: a theme each (opposite sectors share one), which bends the palette of every front in it
THEMES = [
    {"name": "merchant", "w": {"house_stone": 4, "townhouse_narrow": 3, "shop_tailor": 2, "shop_luggage": 1}, "banner": "crimson_fleur",
     "goods": ["planter_box", "flower_pots", "bicycle", "luggage_stack", "litter_bin"], "tree": ["young_slender", "pollard"], "lane_mat": "flagstone_york"},
    {"name": "timber", "w": {"house_timber": 5, "shop_luggage": 2, "tower_house": 1, "townhouse_narrow": 1}, "banner": "green_key_long",
     "goods": ["barrel", "crate_stack", "flower_pots", "hand_cart", "ladder"], "tree": ["autumn", "leaning_thin"], "lane_mat": "cobble_granite"},
    {"name": "trade", "w": {"warehouse": 4, "house_stone": 2, "townhouse_narrow": 2, "house_timber": 1}, "banner": "purple_star_dagged",
     "goods": ["crate_stack", "sack_pile", "barrel", "milk_churns", "hand_cart", "wheelbarrow"], "tree": ["pollard", "veteran_broad"], "lane_mat": "sett_basalt"},
    {"name": "garden", "w": {"townhouse_narrow": 4, "house_stone": 2, "tower_house": 1, "house_timber": 2}, "banner": "green_key_long",
     "goods": ["planter_urn", "planter_box", "flower_pots", "bicycle", "bucket_set"], "tree": ["veteran_broad", "autumn"], "lane_mat": "cobble_granite"},
]
CORNERS = {"shop_corner": 4, "tower_house": 2}                    # what holds a street corner
BUILDINGS = ["house_timber", "house_stone", "townhouse_narrow", "shop_corner", "shop_luggage", "shop_tailor", "tower_house", "warehouse"]
SEEDS = {"house_timber": 2, "house_stone": 2, "townhouse_narrow": 3, "shop_corner": 1, "shop_luggage": 1, "shop_tailor": 1, "tower_house": 1,
         "warehouse": 1}
LAMP = {   # the lamp family of a street class: asset, variant, pitch (m), both sides opposite | zigzag
    "avenue":    ("lamp_post_gas", "twin", 12.0, "pairs"),
    "boulevard": ("lamp_post_globe", "boulevard_plain", 13.0, "pairs"),
    "ring":      ("lamp_post_gas", None, 12.5, "zigzag"),
    "street":    ("lamp_post_gas", "short_plain", 13.0, "zigzag"),
}
SIGNS = ["cobbler_oval", "locksmith_cutout", "bookshop_rect", "tailor_scissors", "wine_shield"]


def frot(face):
    """rot of an item whose front (local -Y) looks along `face`"""
    return (math.degrees(math.atan2(face[1], face[0])) + 90.0) % 360.0


class City:
    def __init__(self, seed, P):
        self.seed, self.P = seed, P
        self.items, self.regions, self.terrain, self.shots = [], [], [], []
        self.missing, self.blockouts = {}, []
        self.occ = {}                 # spacing discs of what stands on the ground, in a grid of 4 m cells
        self.keep = []                # (polygon, name): carriageways and other places nothing may stand on
        self.buildings = []           # {idx, row, c (centre of the front), t, w, d, asset}
        self.used = []                # (proto key, x, y) of the buildings placed
        self.notes = {"dropped": [], "rows": [], "scale": []}
        self.high, self.low = [], []  # walkable polygons at pavement level / at carriageway level
        self.unbuilt = 0

    def rng(self, *key):
        return random.Random(f"{self.seed}/" + "/".join(str(k) for k in key))

    # ---------------------------------------------------------------- occupancy
    def _cells(self, x, y, r):
        for i in range(int((x - r) // 4), int((x + r) // 4) + 1):
            for j in range(int((y - r) // 4), int((y + r) // 4) + 1):
                yield (i, j)

    def free(self, x, y, r, road=True):
        for c in self._cells(x, y, r + 3.0):
            for (ox, oy, orr) in self.occ.get(c, ()):
                if math.hypot(x - ox, y - oy) < r + orr:
                    return False
        if road:
            for poly, _ in self.keep:
                if inside(poly, (x, y)):
                    return False
        return True

    def take(self, x, y, r):
        for c in self._cells(x, y, r):
            self.occ.setdefault(c, []).append((x, y, r))

    # ---------------------------------------------------------------- items
    def put(self, asset, x, y, z=0.0, rot=0.0, variant=None, collide="auto", scale=1.0, tag="", r=None, road=True, **params):
        """Place one asset. variant "*" / a list draws from the asset's variants; r = spacing radius: the piece is
        left out (and reported) when something stands within it or it would stand on a carriageway."""
        if not tl.asset_path(asset):
            self.missing[asset] = self.missing.get(asset, 0) + 1
            return None
        extra = {k: params.pop(k) for k in ("anchor", "on", "attach", "nav", "cx") if k in params}
        schema, variants = tl.asset_spec(asset)
        R = self.rng("item", asset, tag, round(x, 1), round(y, 1))
        if variant == "*":
            variant = R.choice(["default"] + variants) if variants else None
        elif isinstance(variant, (list, tuple)):
            have = [v for v in variant if v in variants or v == "default"]
            variant = R.choice(have) if have else None
        if variant == "default":
            variant = None
        if r is not None:
            if not self.free(x, y, r, road):
                self.notes["dropped"].append(f"{asset} ({tag}) at ({x:.1f}, {y:.1f})")
                return None
            self.take(x, y, r)
        pr = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in params.items() if v is not None}
        it = {"asset": asset, "variant": variant, "params": pr, "pos": [round(x, 3), round(y, 3), round(z, 3)], "rot": round(rot % 360.0, 3),
              "scale": scale, "collide": collide, "tag": tag}
        it.update(extra)
        self.items.append(it)
        return len(self.items) - 1

    def run(self, asset, a, b, z=0.0, tag="", maxlen=12.0, lenkey="length", face_right=True, seeds=3, **kw):
        """A run of pieces from a to b (walls, hedges): equal pieces no longer than maxlen. The pieces' fronts (-Y)
        look to the right of a -> b."""
        L = norm(sub(b, a))
        if L < 0.9:
            return []
        n = max(1, math.ceil(L / maxlen))
        t = unit(sub(b, a))
        out = []
        for i in range(n):
            c = add(a, t, L * (i + 0.5) / n)
            kw2 = dict(kw)
            kw2[lenkey] = round(L / n, 2)
            kw2.setdefault("seed", 1 + (i + int(abs(c[0]) + abs(c[1]))) % seeds)
            out.append(self.put(asset, c[0], c[1], z, ang(t) if face_right else ang(t) + 180.0, tag=tag, **kw2))
        return out

    # ---------------------------------------------------------------- sockets of built assets (second pass)
    def sockets(self, idx, role=None):
        it = self.items[idx]
        sc = tl.sidecar(it)
        if sc is None:
            self.unbuilt += 1
            return []
        schema, _ = tl.asset_spec(it["asset"])
        s = it.get("scale", 1.0)
        out = []
        for q in sc.get("sockets", []):
            if q.get("kind") != "attach":
                continue
            ro = (q.get("props") or {}).get("role")
            if role and ro != role:
                continue
            if q["name"] in schema and it["params"].get(q["name"], (tl._VARIANT.get(it["asset"], {}).get(it["variant"] or "", {}) or {}).get(
                    q["name"], schema[q["name"]].get("default") if isinstance(schema[q["name"]], dict) else None)):
                continue                                         # a part the building already carries
            ox, oy = rot2d((q["pos"][0] * s, q["pos"][1] * s), it["rot"])
            out.append({"name": q["name"], "role": ro, "x": it["pos"][0] + ox, "y": it["pos"][1] + oy, "z": it["pos"][2] + q["pos"][2] * s,
                        "rot": (it["rot"] + (q.get("rot") or [0, 0, 0])[2]) % 360.0, "props": q.get("props") or {}})
        return out

    def fit(self, idx, q, asset, tag="fit", **kw):
        it = self.items[idx]
        sc = tl.sidecar(it) or {}
        same = [s for s in sc.get("sockets", []) if s.get("kind") == "attach" and ((s.get("props") or {}).get("role") == q["name"] or s["name"] == q["name"])]
        if len(same) == 1:
            kw["attach"] = {"to": idx, "role": q["name"]}
        kw.setdefault("variant", "*")
        return self.put(asset, q["x"], q["y"], q["z"], q["rot"], tag=tag, collide="none", **kw)

    # ---------------------------------------------------------------- ground
    def ground(self, name, pts, z, mat, **kw):
        t = {"kind": "poly", "name": name, "pts": [[round(p[0], 3), round(p[1], 3)] for p in pts], "z": round(z, 3), "mat": mat}
        t.update(kw)
        self.terrain.append(t)

    def shot(self, name, pos, target, fov=58, note=""):
        self.shots.append({"name": name, "pos": [round(v, 2) for v in pos], "target": [round(v, 2) for v in target], "fov": fov, "note": note})


# ------------------------------------------------------------------------------------------ prototypes

def prototypes():
    """the pool the rows draw from: every variant of every building family at its own width, a few seeds each"""
    out = []
    for a in BUILDINGS:
        if not tl.asset_path(a):
            continue
        schema, variants = tl.asset_spec(a)
        for v in [None] + variants:
            ov = tl._VARIANT.get(a, {}).get(v or "", {}) or {}
            w = float(ov.get("width", schema["width"]["default"]))
            st = int(ov.get("storeys", schema.get("storeys", {}).get("default", 2)))
            for s in range(1, SEEDS.get(a, 1) + 1):
                out.append({"asset": a, "variant": v, "width": w, "storeys": st, "seed": s, "key": (a, v, s)})
    return out


def fill_row(T, row, pool, weights, storeys, R):
    """Lots for one row: prototypes whose widths add up to the front (within FIT, then scaled to fit exactly).
    A corner the row owns takes a corner building. -> [(proto, centre along the row, scale)]"""
    L = row["len"]
    a, t = row["a"], row["dir"]

    def ok(p, at, seq):
        if seq and seq[-1]["asset"] == p["asset"] and seq[-1]["variant"] == p["variant"]:
            return False
        x, y = add(a, t, at)
        for (key, ux, uy) in T.used:
            dd = math.hypot(x - ux, y - uy)
            if key == p["key"] and dd < CLONE:
                return False
            if key[:2] == p["key"][:2] and dd < ALIKE:
                return False
        return True

    def weight(p, corner):
        w = (CORNERS.get(p["asset"], 0) * 3.0) if corner else weights.get(p["asset"], 0)
        return w * math.exp(-abs(p["storeys"] - storeys) * 0.9)

    wmin = min(p["width"] for p in pool)
    best = None
    for attempt in range(240):
        seq, tot = [], 0.0
        strict = attempt < 160
        while True:
            rem = L - tot
            if rem < wmin * FIT[0]:
                break
            corner = (not seq and row["start"] == "owner") or (row["end"] == "owner" and rem < 13.0 and not any(q.get("_c") for q in seq[1:]))
            cands = [p for p in pool if p["width"] * FIT[0] <= rem and (not strict or ok(p, tot + p["width"] / 2, seq))]
            ws = [weight(p, corner) for p in cands]
            if corner and not any(ws):
                ws = [weight(p, False) for p in cands]
            if not cands or not any(ws):
                cands = [p for p in pool if p["width"] * FIT[0] <= rem and not (seq and seq[-1]["key"][:2] == p["key"][:2])]
                ws = [1.0 / (1 + abs(p["storeys"] - storeys)) for p in cands]
                if not cands:
                    break
            p = dict(R.choices(cands, ws)[0])
            p["_c"] = corner
            seq.append(p)
            tot += p["width"]
        if not seq:
            continue
        s = L / tot
        # the last lot of a row that owns its far corner should be the corner building: swap it there
        if row["end"] == "owner":
            ci = [i for i, q in enumerate(seq) if q["_c"] and i > 0]
            if ci and ci[-1] != len(seq) - 1:
                seq.append(seq.pop(ci[-1]))
        err = abs(1 - s) + (0.0 if FIT[0] <= s <= FIT[1] else 1.0) + (0.0 if strict else 0.3)
        if best is None or err < best[0]:
            best = (err, seq, s)
        if err < 0.012:
            break
    if best is None:
        return []
    _, seq, s = best
    out, at = [], 0.0
    for p in seq:
        out.append((p, at + p["width"] * s / 2, s))
        at += p["width"] * s
    return out


# ------------------------------------------------------------------------------------------ walkable regions

def raster(high, low, cell=0.5):
    """Walkable regions as axis-aligned rects (what the engine's nav takes) from polygons at any angle: `low` polygons
    (carriageways) win over `high` ones (pavements, squares). -> [(x0, y0, x1, y1, level)]"""
    grid = {}
    for level, polys in ((1, high), (2, low)):
        for poly in polys:
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            i0, i1 = int(math.floor(min(xs) / cell)), int(math.ceil(max(xs) / cell))
            j0, j1 = int(math.floor(min(ys) / cell)), int(math.ceil(max(ys) / cell))
            n = len(poly)
            for j in range(j0, j1):
                y = (j + 0.5) * cell
                xsx = []
                for k in range(n):
                    p, q = poly[k], poly[(k + 1) % n]
                    if (p[1] > y) != (q[1] > y):
                        xsx.append(p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1]))
                xsx.sort()
                for m in range(0, len(xsx) - 1, 2):
                    for i in range(max(i0, int(math.ceil(xsx[m] / cell - 0.5))), min(i1, int(math.floor(xsx[m + 1] / cell - 0.5)) + 1)):
                        grid[(i, j)] = level
    rows = {}
    for (i, j), lv in grid.items():
        rows.setdefault(j, []).append((i, lv))
    runs = {}                                       # (i0, i1, level) -> [j...]
    for j, cells in rows.items():
        cells.sort()
        s = 0
        for k in range(1, len(cells) + 1):
            if k == len(cells) or cells[k][0] != cells[k - 1][0] + 1 or cells[k][1] != cells[s][1]:
                runs.setdefault((cells[s][0], cells[k - 1][0] + 1, cells[s][1]), []).append(j)
                s = k
    out = []
    for (i0, i1, lv), js in runs.items():
        js.sort()
        s = 0
        for k in range(1, len(js) + 1):
            if k == len(js) or js[k] != js[k - 1] + 1:
                out.append((i0 * cell, js[s] * cell, i1 * cell, (js[k - 1] + 1) * cell, lv))
                s = k
    return out


def strip(a, b, h0, h1, e0=0.0, e1=0.0):
    """the quad of a street from a to b between the offsets h0 < h1 to the left of its axis, extended e0 / e1 at the ends"""
    t = unit(sub(b, a))
    n = left(t)
    a, b = add(a, t, -e0), add(b, t, e1)
    return [add(a, n, h0), add(b, n, h0), add(b, n, h1), add(a, n, h1)]


# ------------------------------------------------------------------------------------------ generate

def check_resolved(layout, town, src):
    """placement check against the built town (tools/town.py resolve): nothing that stands on the ground may
    stand on a carriageway"""
    bad = []
    keep = (layout.get("placement") or {}).get("keep", [])
    for i, li in enumerate(src):
        it = layout["items"][li]
        if not it.get("prop"):
            continue
        x, y, _ = town["items"][i]["pos"]
        for poly in keep:
            if inside(poly, (x, y)):
                bad.append(f"{it['asset']} ({it['tag']}) at ({x}, {y}) stands on a carriageway")
    return sorted(set(bad))


def generate(seed=1, **overrides):
    P = dict(PARAMS)
    P.update(overrides)
    P["seed"] = seed
    P["feature_w"] = {int(k): v[1] for k, v in P["feature"].items()}
    plan = PL.plan({k: v for k, v in P.items() if k in PL.PARAMS or k in ("hall_w", "feature_w")})
    # (the widths of the plaza's corner buildings come from the feature table: lay the plan out again with them)
    T = City(seed, P)
    G = T.rng("global")
    N, step = plan["N"], plan["step"]
    half = step / 2
    R0, R1, RW = P["r_plaza"], P["r_ring"], P["r_wall"]
    C = PL.CLASSES
    U = lambda k: D(-90.0 + k * step)
    UM = lambda k: D(-90.0 + k * step + half)
    theme = lambda k: THEMES[k % len(THEMES)]
    S = {s["name"]: s for s in plan["streets"]}

    # ---- 1. the ground the streets are made of: sections, junction plates, the plaza floor ----------------
    for i, s in enumerate(plan["streets"]):
        a, b = s["a"], s["b"]
        L = norm(sub(b, a))
        c = mid(a, b)
        walk = (s["width"] - s["carriage"]) / 2
        shared = walk < 0.05
        th = theme(s["k"])
        T.put("street_run", c[0], c[1], 0, ang(sub(b, a)), collide="none", tag=s["name"], length=round(L, 2), width=s["width"],
              walk_l=round(walk, 2), walk_r=round(walk, 2), kerb=KERB, kerb_width=0.25,
              carriage=(th["lane_mat"] if shared else "cobble_granite"), end_a=s.get("end_a", "butt"), end_b=s.get("end_b", "butt"),
              seed=1 + i % 3)
        T.high.append(strip(a, b, -s["width"] / 2 - 0.5, s["width"] / 2 + 0.5))
        if not shared:
            T.low.append(strip(a, b, -s["carriage"] / 2, s["carriage"] / 2, 0.3 if s.get("end_a") != "table" else -2.5, 0.3 if s.get("end_b") != "table" else -2.5))
            T.keep.append((strip(a, b, -s["carriage"] / 2 - 0.15, s["carriage"] / 2 + 0.15, 1.0, 1.0), s["name"]))
        else:
            T.keep.append((strip(a, b, -s["width"] / 2 + 1.1, s["width"] / 2 - 1.1, 1.0, 1.0), s["name"]))
    for i, j in enumerate(plan["junctions"]):
        pr = {"sweep": j["sweep"], "kerb": KERB, "carriage": "cobble_granite"}
        for an in ("n", "e", "s", "w"):
            arm = j["arms"].get(an)
            pr[an + "_width"] = arm["width"] if arm else 0.0
            if arm:
                pr[an + "_carriage"] = arm["carriage"]
                pr[an + "_reach"] = arm["reach"]
        T.put("street_junction", j["pos"][0], j["pos"][1], 0, j["rot"], collide="none", tag=j["name"], seed=1 + i % 2,
              centre=("rosette" if j["kind"] == "ring_radial" and j["k"] in plan["cardinal"] else "none"), **pr)
        T.high.append(j["outline"])
        for an, arm in j["arms"].items():
            if arm["carriage"] < arm["width"] - 0.05:
                q = strip(j["pos"], arm["cut"], -arm["carriage"] / 2, arm["carriage"] / 2, arm["carriage"] / 2)
                T.low.append(q)
                T.keep.append((strip(j["pos"], arm["cut"], -arm["carriage"] / 2 - 0.15, arm["carriage"] / 2 + 0.15, arm["carriage"] / 2 + 0.15), j["name"]))
            else:
                T.keep.append((strip(j["pos"], arm["cut"], -arm["width"] / 2 + 1.1, arm["width"] / 2 - 1.1, 1.0), j["name"]))
    pz = plan["plaza"]
    # the floor (assets/city/plaza_round.py): a gentle dome, a centre court with a kerb ring, three steps up to the dais
    CENTRE_R, DAIS_R, STEPS, STEP_D, KERB_W, DOME = 9.0, 6.0, 3, 0.45, 0.35, 0.25
    apo, hmin = R0 * math.cos(math.radians(half)), min(R0 * math.cos(math.radians(half)), pz["mouth_r"])
    dome = min(DOME, 0.012 * (hmin - CENTRE_R - KERB_W))
    zc = dome * (1 - (CENTRE_R + KERB_W) / hmin)
    DAIS_Z = round(zc + 0.15 * STEPS, 3)
    RIN = hmin - 1.5                                               # inside the edge course

    def plaza_z(p):
        """height of the plaza floor at p (None outside it)"""
        g = max([dot(p, UM(k)) / apo for k in range(N)] + [dot(p, U(k)) / pz["mouth_r"] for k in plan["inner"]])
        return None if g > 1.0 else max(0.0, min(dome * (1 - g), zc))
    T.put("plaza_round", 0, 0, 0, 180.0, collide="none", tag="plaza", radius=R0, sides=N, mouth=pz["mouth"],
          mouths=",".join(str(k) for k in sorted(plan["inner"])), centre_radius=CENTRE_R, dais_radius=DAIS_R, steps=STEPS, step_depth=STEP_D,
          kerb_width=KERB_W, dome=DOME, walks="mouths", rings=2, seed=1)
    T.high.append([mul(U(k), R0 + 0.6) for k in range(N)])

    # ---- 2. the centre: the tower every avenue ends on -----------------------------------------------------
    T.put("tower_keep_ornate", 0, 0, DAIS_Z, 0, variant="grand_banded", collide=f"circle:{DAIS_R + STEPS * STEP_D:.2f}", tag="centre",
               height=P["tower_h"], width=8.0, seed=G.randrange(1, 99))
    T.take(0, 0, CENTRE_R + 0.5)

    # ---- 3. feature fronts: the hall and the buildings across the plaza's corners ----------------------------
    feat = {}
    for f in plan["features"]:
        if f["kind"] == "hall":
            asset, w, dd, var = "clock_tower_hall", P["hall_w"], P["hall_d"], ["render_compact", "default"]
        else:
            asset, w = P["feature"].get(f["k"], ("tower_house", 9.0))
            dd, var = BLD_DEPTH, "*"
        f["width"] = w
        o = f["face"]
        idx = T.put(asset, f["pos"][0], f["pos"][1], 0, frot(o), variant=var, collide="building", tag=f"feature{f['k']}", width=w, depth=dd,
                    seed=G.randrange(1, 99))
        feat[f["k"]] = idx
        if idx is not None:
            T.buildings.append({"idx": idx, "c": f["pos"], "t": left(o), "w": w, "d": dd, "asset": asset, "front": "plaza", "feature": True})
            T.used.append(((asset, T.items[idx]["variant"], 1), f["pos"][0], f["pos"][1]))

    # ---- 4. rows: lots, drawn from the palette of their front ------------------------------------------------
    pool = prototypes()
    order = sorted(plan["rows"], key=lambda r: (-PL.RANK[r["front"]], r["block"], r["a"]))
    for ri, row in enumerate(order):
        zone = {"plaza": "plaza", "avenue": "avenue", "lane": "lane"}.get(row["front"], "ring")
        Z = ZONES[zone]
        w = dict(Z["w"])
        if row["zone"] == "outer":
            for a_, v in theme(row["sector"])["w"].items():
                w[a_] = w.get(a_, 0) * 0.5 + v
        if row["front"] == "boulevard":
            w["house_stone"] = w.get("house_stone", 0) + 2
        st = Z["storeys"] - (0.3 if row["zone"] == "outer" else 0.0)
        R = T.rng("row", row["block"], row["front"], row["a"])
        lots = fill_row(T, row, pool, w, st, R)
        if not lots:
            T.notes["rows"].append(f"{row['block']} {row['front']} {row['len']} m: no lots")
            continue
        s = lots[0][2]
        T.notes["scale"].append(round(s, 3))
        row["lots"] = []
        for (p, at, sc) in lots:
            c = add(row["a"], row["dir"], at)
            idx = T.put(p["asset"], c[0], c[1], 0, ang(row["dir"]), variant=p["variant"] or "default", collide="building", scale=round(sc, 4),
                        tag=f"{row['block']}_{row['front']}", width=p["width"], depth=BLD_DEPTH, seed=p["seed"])
            T.used.append((p["key"], c[0], c[1]))
            b = {"idx": idx, "c": c, "t": row["dir"], "w": p["width"] * sc, "d": BLD_DEPTH * sc, "asset": p["asset"], "front": row["front"], "row": ri,
                 "sector": row["sector"], "zone": row["zone"]}
            T.buildings.append(b)
            row["lots"].append(b)

    # ---- 5. what the corner rule left open: courts, garden gaps, yard walls ----------------------------------
    for i, c in enumerate(plan["courts"]):
        T.ground(f"court{i}", c["poly"], 0.0, "cobble_granite" if not c.get("lane") else "sett_basalt", wet=0.5, step=0.7)
        T.high.append(c["poly"])
    for i, g in enumerate(plan["gaps"]):
        a, b = g["a"], g["b"]
        L = norm(sub(b, a))
        t = unit(sub(b, a))
        face = mul(left(t), -1.0)                                       # the street side (the block is on the left of a -> b)
        m = mid(a, b)
        if g["kind"] == "garden":
            if g["k"] == P["hall"] % N and L >= 6.0:
                # the bend that faces the boulevard from the far gate: the star monument, set in the garden wall
                T.put("monument_star", m[0], m[1], 0, frot(face), variant="compact_rose", collide="building", tag="vista_monument",
                      width=round(min(10.0, max(6.0, L)), 2), seed=3)
            else:
                T.run("wall_stone_run", a, b, 0, tag="garden_gap", height=2.7, thickness=0.45, variant="ashlar_gate_piers", maxlen=14.0)
                wf = add(m, face, 0.24)
                T.put("wall_fountain", wf[0], wf[1], 0, frot(face), variant="*", collide="auto", tag="vista_fountain", seed=1 + g["k"] % 3, lanterns=2)
            for sgn in (-1, 1):                                          # two cypresses behind the wall, either side of its middle
                p = add(add(m, face, -2.6), t, sgn * min(2.2, L / 3))
                T.put("tree_cypress", p[0], p[1], -0.03, G.uniform(0, 360), variant=["tall_spire", "old_ragged"], collide="none", tag="garden_gap",
                      seed=1 + (g["k"] + sgn) % 3)
        elif g["kind"] == "yard":
            T.run("wall_stone_run", a, b, 0, tag="yard_wall", height=2.4, thickness=0.42, maxlen=14.0)
            if L > 2.2:
                p = add(m, face, 0.03)
                T.put("ivy_patch", p[0], p[1], 0, frot(face), variant=["young", "old_leaning"], collide="none", tag="yard_ivy",
                      width=round(min(L - 0.6, 2.6), 2), height=2.3, seed=1 + i % 3)
        else:
            # the back line of an outer block: a garden wall along the wall lane, a gate in its middle
            gw = 2.4
            if L > 9.0:
                ga, gb = add(m, t, -gw / 2 - 0.5), add(m, t, gw / 2 + 0.5)
                T.run("wall_stone_run", a, ga, 0, tag="rear_wall", height=2.2, thickness=0.42, variant=["brick_garden", "default"], maxlen=13.0)
                T.run("wall_stone_run", gb, b, 0, tag="rear_wall", height=2.2, thickness=0.42, variant=["brick_garden", "default"], maxlen=13.0)
                T.put("iron_gate", m[0], m[1], 0, frot(face), variant=["garden_small", "dip_plain"], tag="rear_gate", width=gw, height=2.0,
                      intensity=14.0, seed=1 + i % 3)
            else:
                T.run("wall_stone_run", a, b, 0, tag="rear_wall", height=2.2, thickness=0.42, maxlen=13.0)

    # ---- 6. block ground and the trees of the yards (their crowns show over the roofs and the garden walls) ---
    for b in plan["blocks"]:
        T.ground("block_" + b["name"], b["poly"], -0.03, "soil" if b["zone"] == "outer" else "gravel", step=3.0, bump=0)
        Rb = T.rng("yard", b["name"])
        poly, n = b["poly"], len(b["poly"])
        want = 6 if b["zone"] == "inner" else 2
        got, tries = [], 0
        cx, cy = centroid(poly)
        ext = max(norm(sub(p, (cx, cy))) for p in poly)
        while len(got) < want * len(b.get("span", [1])) and tries < 6000:
            tries += 1
            p = (cx + Rb.uniform(-ext, ext), cy + Rb.uniform(-ext, ext))
            if not inside(poly, p):
                continue
            dmin = min(PL.seg_dist(p, poly[i], poly[(i + 1) % n]) - (BLD_DEPTH + 2.4 if b["fronts"][i] != "rear" else 2.6) for i in range(n))
            if dmin < 0 or any(norm(sub(p, q)) < 8.5 for q in got):
                continue
            if any(norm(sub(p, f["pos"])) < f["width"] / 2 + 12.0 for f in plan["features"]):
                continue
            got.append(p)
            T.put("tree_plane", p[0], p[1], -0.03, Rb.uniform(0, 360), variant=theme(b["sector"])["tree"] + ["veteran_broad"], collide="none",
                  tag="yard_tree", seed=1 + len(got) % 3)

    # ---- 7. the wall: runs with a tower on every bend and in the middle of every side, gates on the cardinals ----
    WV = [mul(U(k), RW) for k in range(N)]
    GF = P["gate_w"] / 2 + 2.2                                        # where a run stops beside a gate (along the wall line)
    for k in range(N):
        k1 = (k + 1) % N
        m = mid(WV[k], WV[k1])
        t = unit(sub(WV[k], WV[k1]))                                    # runs go clockwise: their front (-Y) looks at the town
        a = add(WV[k1], t, GF) if k1 in plan["cardinal"] else WV[k1]
        b = add(WV[k], t, -GF) if k in plan["cardinal"] else WV[k]
        for (p, q, tower, tg) in ((a, m, "both_ends" if k1 in plan["cardinal"] else "end", "a"), (m, b, "end", "b")):
            c = mid(p, q)
            T.put("city_wall_run", c[0], c[1], 0, ang(sub(q, p)), variant=None, collide="auto", tag=f"wall{k}{tg}", length=round(norm(sub(q, p)), 2),
                  height=8.0, thickness=P["wall_t"], tower=tower, lanterns=4, ivy=0.4, seed=1 + (2 * k + (tg == "b")) % 4)
    for k in plan["cardinal"]:
        p = WV[k]
        T.put("gate_arch_town", p[0], p[1], 0, frot(U(k)), variant=["grand_slate", "battlement", "plain_wallwalk"] if k else "grand_slate", collide="passage",
              tag=f"gate{k}", width=P["gate_w"], depth=P["gate_d"], passage_width=P["gate_pass"], height=9.5,
              sign_text=("LANTERN CITY" if k == 0 else ["NORTH GATE", "EAST GATE", "WEST GATE"][(k // (N // 4)) % 3]), seed=1 + k)
    # the wall lane: the paving between the blocks' back line and the wall, sector by sector
    ar, aw = plan["wall"]["rear_apothem"], plan["wall"]["face_apothem"]
    for k in range(N):
        k1 = (k + 1) % N
        ch = math.cos(math.radians(half))
        quad = [mul(U(k), ar / ch), mul(U(k1), ar / ch), mul(U(k1), (aw + 0.4) / ch), mul(U(k), (aw + 0.4) / ch)]
        T.ground(f"wall_lane{k}", quad, 0.0, "cobble_granite", wet=0.55, step=0.7)
        T.high.append([mul(U(k), (ar - 0.3) / ch), mul(U(k1), (ar - 0.3) / ch), mul(U(k1), (aw + 0.2) / ch), mul(U(k), (aw + 0.2) / ch)])

    # ---- 8. outside: the approach to the main gate, the fields, the roofs beyond ------------------------------
    AP = P["approach"]
    for k in plan["cardinal"]:
        Lr = AP if k == 0 else 12.0
        a, b = mul(U(k), RW + P["gate_d"] / 2), mul(U(k), RW + P["gate_d"] / 2 + Lr)
        c = mid(a, b)
        T.put("street_run", c[0], c[1], 0, ang(sub(b, a)), collide="none", tag=f"approach{k}", length=round(Lr, 2), width=12.0, walk_l=3.0, walk_r=3.0,
              kerb=KERB, carriage="cobble_granite", end_a="table", seed=2)
        T.high.append(strip(a, b, -6.0, 6.0, P["gate_d"] + 2.0, 0.0))
        T.low.append(strip(a, b, -3.0, 3.0, -2.5, 0.0))
        T.keep.append((strip(a, b, -3.2, 3.2, P["gate_d"] + 4.0, 0.0), f"approach{k}"))
        # the gate's floor
        T.ground(f"gate_floor{k}", strip(mul(U(k), RW - P["gate_d"] / 2 - 1.2), a, -P["gate_w"] / 2, P["gate_w"] / 2), 0.0, "flagstone_york", wet=0.2, step=0.7)
        if k == 0:                                                     # an avenue of planes along the approach
            for i in range(int(Lr // 8)):
                for sgn in (-1, 1):
                    p = add(mul(U(k), RW + 7.0 + i * 8.0), left(U(k)), sgn * 8.2)
                    T.put("tree_plane", p[0], p[1], -0.05, G.uniform(0, 360), variant=["veteran_broad", "autumn"], collide="circle:0.5", tag="approach_tree",
                          seed=1 + (i + (sgn > 0)) % 3)
                    if i % 2 == 0:
                        q = add(mul(U(k), RW + 11.0 + i * 8.0), left(U(k)), sgn * 3.6)
                        T.put("lamp_post_gas", q[0], q[1], 0, frot(mul(left(U(k)), -sgn)), variant="plinth", tag="approach_lamp", r=0.6,
                              intensity=tl.LAMP_CD(12.0), seed=2)
    OUT = P["outside"]
    ch = math.cos(math.radians(half))
    for k in range(N):
        k1 = (k + 1) % N
        T.ground(f"field{k}", [mul(U(k), (plan["wall"]["face_apothem"] + 0.2) / ch), mul(U(k1), (plan["wall"]["face_apothem"] + 0.2) / ch),
                               mul(U(k1), RW + OUT), mul(U(k), RW + OUT)], -0.08, "soil", step=6.0, bump=0)
    # roofs beyond the wall: a row behind the middle of every side and one across each approach, a castle on the main axis
    near = ["default"] + [n for n, v in tl._VARIANT.get("backdrop_row", {}).items() if isinstance(v, dict) and v.get("layer", "near") != "far"] \
        if tl.asset_spec("backdrop_row") else ["default"]
    for k in range(N):
        for (dirn, dist, ln, sd) in ((UM(k), RW * ch + 34.0, 46.0, 11 + k), (U(k), RW + (AP + 26.0 if k == 0 else 44.0), 40.0, 31 + k)):
            p = mul(dirn, dist)
            T.put("backdrop_row", p[0], p[1], -0.08, frot(mul(dirn, -1.0)), variant=near, collide="none", tag="backdrop", length=ln, lamps=1, spill=22.0, seed=sd)
    p = mul(U(P["hall"] % N), RW + 190.0)
    T.put("castle_far", p[0], p[1], -0.08, frot(mul(U(P["hall"] % N), -1.0)), variant="cathedral", collide="none", tag="far_castle", height=38.0,
          floodlit=0.3, haze=0.85, seed=4)

    # ---- 9. street furniture: lamps on the module of their street, trees between, benches under trees ---------
    for s in plan["streets"]:
        if s["cls"] not in LAMP:
            continue
        asset, var, pitch, mode = LAMP[s["cls"]]
        a, b = s["a"], s["b"]
        L = norm(sub(b, a))
        t = unit(sub(b, a))
        n = left(t)
        off = s["carriage"] / 2 + 0.62
        m0 = 4.2 if s.get("end_a") != "table" else 6.0
        m1 = 4.2 if s.get("end_b") != "table" else 5.0
        cnt = max(1, int(round((L - m0 - m1) / pitch)) + 1)
        cd = tl.LAMP_CD(s["width"])
        th = theme(s["k"])
        for i in range(cnt):
            at = m0 + (L - m0 - m1) * (i / (cnt - 1) if cnt > 1 else 0.5)
            sides = (1, -1) if mode == "pairs" else ((1,) if i % 2 == 0 else (-1,))
            for sgn in sides:
                p = add(add(a, t, at), n, sgn * off)
                kw = {"intensity": round(cd / (2 if var == "twin" else 1), 1)}
                if asset == "lamp_post_globe":
                    kw = {"intensity": round(cd / 3, 1)}
                T.put(asset, p[0], p[1], 0, frot(mul(n, -sgn)), variant=var or "default", tag=f"{s['cls']}_lamp", r=0.55, road=False, seed=1 + (s["k"] % 2), **kw)
            if s["cls"] == "boulevard" and i + 1 < cnt:
                # a tree in the middle of every bay between two lamps, both sides; a bench under every other one
                at2 = at + (L - m0 - m1) / (cnt - 1) / 2
                for sgn in (1, -1):
                    p = add(add(a, t, at2), n, sgn * (s["carriage"] / 2 + 1.05))
                    ti = T.put("tree_plane", p[0], p[1], 0, G.uniform(0, 360), variant=["young_slender", "pollard"], collide="circle:0.35", tag="boulevard_tree",
                               r=0.9, road=False, height=8.0, crown_width=5.0, seed=1 + (i + s["k"]) % 3)
                    if ti is not None:
                        T.put("tree_grate", p[0], p[1], 0, ang(t), variant=["round_scroll", "small_plain"], collide="none", tag="tree_grate", size=1.3, seed=1)
                    if i % 2 == 0:
                        q = add(add(a, t, at2 + 2.6), n, sgn * (s["carriage"] / 2 + 0.95))
                        T.put("bench_park", q[0], q[1], 0, frot(mul(n, sgn)), variant=["painted_green", "serpent_long"], tag="boulevard_bench", r=0.9, road=False,
                              seed=1 + i % 2)
    # lanes: a wall lantern on every other party wall, the two sides in turn; bollards at the lane's mouth
    for row in plan["rows"]:
        lots = row.get("lots") or []
        if row["front"] == "lane":
            for i in range(1, len(lots)):
                if (i + (1 if "a" in row["block"][-1:] else 0)) % 2:
                    continue
                b0 = lots[i]
                p = add(b0["c"], b0["t"], -b0["w"] / 2)
                face = mul(left(b0["t"]), -1.0)
                p = add(p, face, 0.02)
                T.put("wall_lantern", p[0], p[1], 2.75, frot(face), variant=["swan_hanging", "gallows_forged", "swan_standing"], collide="none", tag="lane_lantern",
                      intensity=round(tl.LAMP_CD(C["lane"]["width"]), 1), seed=1 + i % 3)
    for j in plan["junctions"]:
        if j["kind"] != "ring_lane":
            continue
        arm = j["arms"]["n"]
        for sgn in (-1, 1):
            p = add(add(j["pos"], arm["axis"], arm["reach"] - 0.9), left(arm["axis"]), sgn * (arm["width"] / 2 - 0.55))
            T.put("bollard", p[0], p[1], 0, 0, variant=["octagon_acorn", "plain_ball"], tag="lane_bollard", r=0.3, road=False, seed=1)

    # ---- 10. the plaza: set out from its centre and its radii ---------------------------------------------------
    RB = round(RIN * 0.66, 2)                                         # the ring the lamps and benches stand on: the floor's inner sett band
    for k in range(N):
        o = UM(k)                                                      # between two radii: a twin lamp, flanked by a pair
        p = mul(o, RB)
        T.put("lamp_post_gas", p[0], p[1], 0, frot(mul(o, -1.0)), variant="twin", tag="ring_lamp", r=0.6, intensity=round(tl.LAMP_CD(18.0) / 2, 1), seed=1)
        for sgn in (-1, 1):
            q = rot2d(p, sgn * 9.0)
            if k % 2 == 0:
                T.put("bench_park", q[0], q[1], 0, frot(mul(unit(q), -1.0)), variant="serpent_long", tag="ring_bench", r=1.0, seed=1)
            else:
                T.put("planter_urn", q[0], q[1], 0, 0, variant="flower_tazza", tag="ring_urn", r=0.5, scale=1.15, seed=1 + (sgn > 0))
    # either side of every avenue mouth: a lantern tree in the corner court, and a globe lamp on the plaza's edge
    for k in plan["inner"]:
        for sgn in (-1, 1):
            p = add(mul(U(k), pz["mouth_r"] + 3.6), left(U(k)), sgn * (pz["mouth"] / 2 + 1.5))
            T.put("tree_ornamental", p[0], p[1], 0, G.uniform(0, 360), variant=["vase_white", "clipped_ball"], collide="circle:0.4", tag="mouth_tree", r=0.9,
                  road=False, lanterns=2, seed=1 + k % 2)
            q = add(mul(U(k), pz["mouth_r"] - 1.6), left(U(k)), sgn * (pz["mouth"] / 2 + 0.2))
            T.put("lamp_post_globe", q[0], q[1], 0, frot(mul(U(k), 1.0)), variant="single_tall", tag="mouth_lamp", r=0.5, road=False,
                  intensity=round(tl.LAMP_CD(14.0), 1), seed=1)
            q = add(mul(U(k), pz["mouth_r"] - 0.6), left(U(k)), sgn * 1.6)
            T.put("bollard", q[0], q[1], 0, 0, variant="octagon_acorn", tag="mouth_bollard", r=0.3, road=False, seed=1)
    # in front of the features: what each of them is there for
    for f in plan["features"]:
        o, tt = f["face"], left(f["face"])
        base = f["pos"]
        w = f["width"]
        asset = T.items[feat[f["k"]]]["asset"] if feat.get(f["k"]) is not None else None
        if f["kind"] == "hall":
            for sgn in (-1, 1):
                p = add(add(base, o, 2.4), tt, sgn * (w / 2 - 2.2))
                T.put("lamp_post_globe", p[0], p[1], 0, frot(o), variant="five_grand", tag="hall_lamp", r=0.7, intensity=round(tl.LAMP_CD(16.0) / 2, 1), seed=1)
                p = add(add(base, o, 2.6), tt, sgn * (w / 2 - 6.2))
                T.put("flower_bed", p[0], p[1], 0, frot(o), variant="round_moonlight", collide="auto", tag="hall_bed", r=1.3, seed=1)
        elif asset == "cafe_gallery":
            # the terrace: tables in two rows under two parasols, a candle lantern on every table
            for i in range(-2, 3):
                for rw in (0, 1):
                    p = add(add(base, o, 2.3 + rw * 2.5), tt, i * 2.3 + (0.6 if rw else 0.0))
                    ti = T.put("cafe_table", p[0], p[1], 0, G.uniform(0, 360), variant=["bistro_cloth", "wine_wrought"], tag="terrace_table", r=0.75, seed=1 + (i + rw) % 3)
                    if ti is None:
                        continue
                    T.put("table_lantern", p[0], p[1], 0.73, G.uniform(0, 360), variant="*", collide="none", tag="terrace_candle", on=ti, intensity=1.6, seed=1 + i % 2)
                    for ci in range(2 + (i + rw) % 2):
                        a_ = G.uniform(0, 360) if False else (ci * 137.0 + i * 40.0 + rw * 70.0)
                        q = add(p, D(a_), 0.72)
                        T.put("cafe_chair", q[0], q[1], 0, frot(mul(D(a_), -1.0)), variant=["iron_heart", "bentwood_black"], tag="terrace_chair", seed=1 + ci % 2)
            for sgn in (-1, 1):
                p = add(add(base, o, 3.6), tt, sgn * 3.4)
                T.put("parasol", p[0], p[1], 0, 0, variant="bistro_stripe", collide="circle:0.2", tag="terrace_parasol", diameter=3.4, seed=1)
        else:
            for sgn in (-1, 1):
                p = add(add(base, o, 1.1), tt, sgn * (w / 2 - 1.0))
                T.put("planter_box", p[0], p[1], 0, frot(o), variant=["topiary_cone", "ball_cream"], tag="feature_planter", r=0.5, seed=1)
                if asset == "hotel":
                    p = add(add(base, o, 2.6), tt, sgn * (w / 2 - 2.6))
                    T.put("lamp_post_globe", p[0], p[1], 0, frot(o), variant="single_tall", tag="hotel_lamp", r=0.5, intensity=round(tl.LAMP_CD(12.0), 1), seed=1)

    # ---- 11. the corner courts: one kit per kind of corner, the same on both sides of a street ------------------
    for i, c in enumerate(plan["courts"]):
        if c.get("lane"):
            continue
        g = centroid(c["poly"])
        V = c["vertex"]
        if norm(V) < R0 + 8.0:
            continue                                                   # the plaza's mouths have their lantern trees
        face = unit(sub(V, g))
        if c["kind"] == "wedge":
            ti = T.put("tree_plane", g[0], g[1], 0, G.uniform(0, 360), variant=["pollard", "young_slender"], collide="circle:0.35", tag="court_tree", r=0.9,
                       road=False, height=7.5, crown_width=4.6, seed=1 + i % 3)
            if ti is not None:
                T.put("tree_grate", g[0], g[1], 0, ang(face), variant="round_scroll", collide="none", tag="tree_grate", size=1.3, seed=1)
        else:
            T.put("planter_urn", g[0], g[1], 0, 0, variant=["grand_cone", "fern_vase"], tag="court_urn", r=0.6, road=False, scale=1.2, seed=1 + i % 2)
            p = add(g, face, -1.5)
            T.put("bench_stone", p[0], p[1], 0, frot(face), variant=["backless_paw", "plain_mossy"], tag="court_bench", r=0.9, road=False, seed=1 + i % 2)

    # ---- 12. goods at party walls: where two houses meet there is never a door or a window ------------------------
    GR = T.rng("goods")
    for row in plan["rows"]:
        lots = row.get("lots") or []
        zone = {"plaza": "plaza", "avenue": "avenue", "lane": "lane"}.get(row["front"], "ring")
        chance = ZONES[zone]["goods"] * P["density"]
        pal = theme(row["sector"])["goods"] if row["zone"] == "outer" else ["planter_box", "flower_pots", "bicycle", "barrel", "litter_bin", "crate_stack"]
        for i in range(1, len(lots)):
            if GR.random() > chance:
                continue
            b0 = lots[i]
            face = mul(left(b0["t"]), -1.0)
            base = add(b0["c"], b0["t"], -b0["w"] / 2)
            for j in range(1 + (GR.random() < 0.4)):
                p = add(add(base, face, 0.5 + 0.1 * j), b0["t"], (j * 0.95 - 0.3) * (1 if GR.random() < 0.5 else -1))
                ii = T.put(GR.choice(pal), p[0], p[1], 0, frot(face) + GR.uniform(-8, 8), variant="*", tag="goods", r=0.5, scale=round(GR.uniform(0.92, 1.08), 2),
                           seed=1 + GR.randrange(3))
                if ii is not None:
                    T.items[ii]["prop"] = True

    # ---- 13. what the buildings offer on their sockets (when they have been built once) ---------------------------
    RS = T.rng("fitout")
    for b in list(T.buildings):
        idx = b["idx"]
        if idx is None:
            continue
        asset = T.items[idx]["asset"]
        shop = asset.startswith("shop_") or asset in ("cafe_gallery", "hotel")
        signs = [q for q in T.sockets(idx, "sign") if q["name"] in ("sign", "sign_front", "hanging_sign")]
        if signs and asset != "clock_tower_hall" and (shop or RS.random() < 0.3) and b["front"] != "lane":
            T.fit(idx, signs[0], "hanging_sign", tag="sign", variant="tailor_scissors" if asset == "shop_tailor" else RS.choice(SIGNS),
                  lamp="swan" if b["front"] in ("plaza", "avenue") else "none", seed=RS.randrange(1, 4))
        if shop and b["front"] in ("plaza", "avenue", "boulevard"):
            for q in T.sockets(idx, "awning")[:1]:
                T.fit(idx, q, "awning", tag="awning", width=round(min(5.0, max(1.6, q["props"].get("width", 3.0))), 2), seed=RS.randrange(1, 4))
        boxes = T.sockets(idx, "window_box")
        for q in boxes[:2 if b["front"] != "lane" else 3]:
            T.fit(idx, q, "window_box", tag="window_box", width=round(min(1.8, max(0.5, q["props"].get("width", 0.9))), 1), seed=RS.randrange(1, 4))
    # banners: the lamps of the avenues and of the plaza fly the town's crimson, a sector's streets its own colour
    for li, it in enumerate(list(T.items)):
        if it["asset"] in ("lamp_post_gas", "lamp_post_globe") and it["tag"] in ("avenue_lamp", "ring_lamp", "boulevard_lamp"):
            for q in T.sockets(li, "banner")[:1]:
                if q["z"] - it["pos"][2] >= 2.8:
                    sect = int(((ang(it["pos"][:2]) + 90.0) % 360.0) // step) % N
                    T.fit(li, q, "banner_crown", tag="lamp_banner", width=0.5, drop=1.0,
                          variant="crimson_fleur" if it["tag"] != "boulevard_lamp" else theme(sect)["banner"], seed=2)

    # ---- 14. review cameras and the spawn ----------------------------------------------------------------------
    e = EYE
    T.spawn = {"pos": [0.0, round(-(RW + AP - 5.0), 2), e], "yaw": 0.0}
    a1 = plan["ring_apothem"]
    T.shot("01_approach", (0.8, -(RW + AP - 8.0), e), (0, -RW, 5.0), 60, "arrival: the approach, the main gate, the tower over it")
    T.shot("02_boulevard", (0.6, -(RW - 9.0), e), (0, 0, 13.0), 58, "inside the gate: the boulevard runs at the tower")
    T.shot("03_avenue", (-1.2, -(R1 - 7.0), e), (0, 0, 14.0), 60, "the main avenue: twin lamps, shop fronts, the tower, the hall behind")
    T.shot("04_plaza_south", (1.0, -(R0 - 2.5), e), (0, 6.0, 12.0), 68, "entering the plaza")
    c7, c1 = mul(U(7), R0 * 0.55), mul(U(1), R0 * 0.55)
    T.shot("05_cafe", (c7[0] * 0.25, c7[1] * 0.25 - 3.0, e), (U(7)[0] * R0, U(7)[1] * R0, 3.0), 62, "across the plaza to the cafe terrace")
    T.shot("06_hall", (9.5, -6.0, e), (0, R0, 9.0), 66, "past the tower's foot to the hall")
    T.shot("07_plaza_back", (3.0, 21.5, e), (0, -4.0, 11.0), 72, "from the hall's door back over the plaza")
    r2 = mul(U(2), R1)
    T.shot("08_ring", (r2[0] - 1.2, r2[1] + 4.0, e), tuple(mul(UM(2), a1)) + (4.0,), 62, "along the ring from the east crossing")
    j = mul(UM(1), a1)
    T.shot("09_lane", (j[0], j[1], e), tuple(mul(UM(1), RW)) + (6.0,), 58, "a lane: wall lanterns, the wall tower at its end")
    d3 = mul(U(3), R1 + 9.0)
    T.shot("10_street_in", (d3[0], d3[1], e), (0, 0, 14.0), 58, "a diagonal street looking in: the fountain in the garden wall, the tower above")
    T.shot("11_street_out", tuple(mul(U(3), R1 + 6.0)) + (e,), tuple(mul(U(3), RW)) + (7.0,), 58, "the same street looking out: the wall tower closes it")
    n4 = mul(U(4), RW - 10.0)
    T.shot("12_north", (n4[0] + 0.8, n4[1], e), tuple(mul(U(4), R1 - 6.0)) + (5.0,), 56, "from the north gate: the star monument closes the boulevard")
    wl = mul(UM(5), (ar + aw) / 2)
    T.shot("13_wall_lane", (wl[0], wl[1], e), tuple(add(wl, left(UM(5)), 30.0)) + (4.0,), 62, "the lane inside the wall")
    T.shot("14_overview", (38.0, -(RW + 62.0), 78.0), (0.0, -6.0, 6.0), 50, "the city from above the main gate")

    # ---- 15. walkable regions ---------------------------------------------------------------------------------
    for k in plan["cardinal"]:
        T.high.append(strip(mul(U(k), RW - P["gate_d"] / 2 - 1.5), mul(U(k), RW + P["gate_d"] / 2 + 0.5), -P["gate_pass"] / 2 + 0.1, P["gate_pass"] / 2 - 0.1))
    for i, (x0, y0, x1, y1, lv) in enumerate(raster(T.high, T.low)):
        T.regions.append({"name": f"w{i}", "rect": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], "z": 0.0 if lv == 1 else -KERB})

    # what stands on the plaza stands on its floor, which is domed
    for it in T.items:
        if it["pos"][2] == 0.0 and it.get("collide") not in ("building", "passage") and it["asset"] not in ("plaza_round", "street_run", "street_junction") \
                and "attach" not in it and "on" not in it:
            zz = plaza_z(it["pos"][:2])
            if zz:
                it["pos"][2] = round(zz, 3)
    sc = T.notes["scale"]
    res = {
        "seed": seed, "params": {k: v for k, v in P.items() if not isinstance(v, dict)}, "items": T.items, "regions": T.regions, "terrain": T.terrain,
        "shots": T.shots, "spawn": T.spawn, "missing": T.missing, "blockouts": T.blockouts,
        "frame": {"centre": [0, 0], "r_plaza": R0, "r_ring": R1, "r_wall": RW},
        "placement": {"stairs": [], "routes": [], "keep": [[list(map(float, p)) for p in poly] for poly, _ in T.keep], "props": sum(1 for it in T.items if it.get("prop")),
                      "nudged": [], "dropped": T.notes["dropped"], "sight": [], "unbuilt": T.unbuilt,
                      "buildings": len(T.buildings), "rows": len([r for r in plan["rows"] if r.get("lots")]), "row_notes": T.notes["rows"],
                      "scale": [min(sc), max(sc)] if sc else []},
    }
    return res


if __name__ == "__main__":
    import json
    t = generate(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    used = {}
    for it in t["items"]:
        used[it["asset"]] = used.get(it["asset"], 0) + 1
    print(json.dumps({"items": len(t["items"]), "regions": len(t["regions"]), "assets": dict(sorted(used.items(), key=lambda kv: -kv[1])),
                      "missing": t["missing"], "placement": {k: v for k, v in t["placement"].items() if k not in ("keep", "stairs", "routes")}}, indent=1))
