#!/usr/bin/env python3
"""Serial vision: what a walker sees, street by street, as numbers (host python, stdlib only).

    python3 city/score.py [out/city/layout.json] [--worst 12] [--json out/city/score.json]

A plan can be correct and still be dull to walk. This walks every street of a layout in both directions, stops every
STEP metres, and scores the view from eye height on six things a townscape is read by. Each is 0..1; a street's score
is the mean over its stops, the city's the mean over its streets weighted by length. The report names the worst
stops and why, so a rule can be changed and the walk repeated - or a seed chosen: `--seeds 1,2,3,..` lays the
city out for each and ranks them.

  closure    the view ends ON something. The ray down the street's axis is followed to the first thing it meets:
             a landmark, gate, tower or monument 1.0; a feature set in a wall (fountain) 0.9; a house front 0.7;
             a plain wall 0.45; nothing within REACH 0.0. Scaled down when the stop is further than the eye
             resolves it (beyond 140 m).
  enclosure  the street section holds the walker: mean height of the fronts within 25 m over the width between
             them. 1.0 for 0.6 - 1.6 (the proportions of old town streets), falling off to 0 at 0.2 and at 3.
  rhythm     the lamps ahead stand on a beat: 1 - the coefficient of variation of the gaps between the lamps
             within 45 m along the axis (0 when fewer than two are in view).
  variety    no clones in one look: of the house fronts within 40 m in the view cone, the share that is the only
             one of its prototype, times the share of asset families present (out of 4).
  light      warm pools, not a flood and not a void: candela of the lamps within 22 m against what the width asks
             for (LAMP_CD of the width per 12 m of street). 1.0 between 0.6x and 1.8x of that.
  foreground something to pass close by, nothing in the way: 1.0 when 1 - 5 pieces of furniture or goods stand
             3 - 14 m ahead off the axis and none stands within 3 m of the eye or on the axis itself.
"""
import importlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan as PL  # noqa: E402
from plan import add, sub, mul, dot, cross, norm, unit, left  # noqa: E402

STEP = 6.0
REACH = 260.0
EYE_CONE = math.cos(math.radians(31.0))
LANDMARK = {"tower_keep_ornate", "clock_tower_hall", "gate_arch_town", "monument_star", "city_wall_run", "castle_far", "fountain_tiered",
            "statue_figure", "bandstand"}
FEATURE = {"wall_fountain", "well_stone", "street_clock"}
LAMPS = {"lamp_post_gas": 60.0, "lamp_post_globe": 34.0 * 3, "wall_lantern": 30.0, "gate_pier": 24.0, "iron_gate": 30.0}
FLAT = {"street_run", "street_junction", "plaza_round", "tree_grate", "drain_cover", "paving_patch", "pavement_weeds", "backdrop_row", "castle_far"}
STOREY = 3.05
NAMES = ("closure", "enclosure", "rhythm", "variety", "light", "foreground")


def lamp_cd(span):
    return max(22.0, min(60.0, 3.4 * span))


def _storeys(it, cache={}):
    k = (it["asset"], it.get("variant"))
    if k not in cache:
        st = (it.get("params") or {}).get("storeys")
        if st is None:
            try:
                sys.path.insert(0, HERE)
                L = importlib.import_module("layout")
                schema, _ = L.tl.asset_spec(it["asset"])
                ov = L.tl._VARIANT.get(it["asset"], {}).get(it.get("variant") or "", {}) or {}
                st = ov.get("storeys", (schema.get("storeys") or {}).get("default", 2))
            except Exception:
                st = 2
        cache[k] = st
    return cache[k]


def scene(layout):
    """what the views are tested against: oriented boxes (cx, cy, ux, uy, hx, hy, height, kind, proto, asset), lamps, small things"""
    boxes, lamps, small = [], [], []
    for it in layout["items"]:
        a, (x, y, z), r, s = it["asset"], it["pos"], it["rot"], it.get("scale", 1.0)
        P = it.get("params") or {}
        ux, uy = PL.D(r)
        proto = (a, it.get("variant"), P.get("seed"))
        if it.get("collide") == "building":
            w, d = P.get("width", 6.0) * s, P.get("depth", 8.0) * s
            cx, cy = x - uy * d / 2, y + ux * d / 2
            kind = "landmark" if a in LANDMARK else "house"
            h = P.get("height") or (STOREY * _storeys(it) + 1.2) * s
            boxes.append((cx, cy, ux, uy, w / 2, d / 2, h, kind, proto, a))
        elif it.get("collide") == "passage" or a == "city_wall_run":
            w, d = P.get("width", P.get("length", 8.0)), P.get("depth", P.get("thickness", 2.0))
            boxes.append((x, y, ux, uy, w / 2, d / 2, P.get("height", 8.0), "landmark", proto, a))
        elif a == "tower_keep_ornate" or a in ("fountain_tiered", "statue_figure", "bandstand"):
            w = P.get("width", P.get("diameter", 4.0))
            boxes.append((x, y, 1.0, 0.0, w / 2, w / 2, P.get("height", 6.0), "landmark", proto, a))
        elif a in ("wall_stone_run", "iron_gate"):
            L = P.get("length", P.get("width", 2.0))
            boxes.append((x, y, ux, uy, L / 2, 0.25, P.get("height", 2.2), "wall", proto, a))
        elif a in FEATURE:
            boxes.append((x, y, ux, uy, 0.9, 0.5, 2.8, "feature", proto, a))
        if a in LAMPS and z < 4.0:
            n = {"twin": 2, "triple": 3}.get(it.get("variant") or "", 1)
            lamps.append((x, y, P.get("intensity", LAMPS[a]) * (n if a == "lamp_post_gas" else 3 if a == "lamp_post_globe" else 1)))
        elif a not in FLAT and it.get("collide") not in ("building", "passage") and "attach" not in it and "on" not in it and z < 1.0 \
                and a not in ("city_wall_run", "wall_stone_run", "tree_plane", "tree_cypress"):
            small.append((x, y, a))
    return boxes, lamps, small


def ray(boxes, p, u, skip=0.5):
    """the first box the ray p + t u meets: (t, box) or (None, None)"""
    best, hit = None, None
    for b in boxes:
        cx, cy, ux, uy, hx, hy = b[:6]
        ox, oy = p[0] - cx, p[1] - cy
        lo = (ox * ux + oy * uy, -ox * uy + oy * ux)          # the ray in the box's frame
        ld = (u[0] * ux + u[1] * uy, -u[0] * uy + u[1] * ux)
        t0, t1 = -1e18, 1e18
        ok = True
        for o_, d_, h in ((lo[0], ld[0], hx), (lo[1], ld[1], hy)):
            if abs(d_) < 1e-9:
                if abs(o_) > h:
                    ok = False
                    break
                continue
            a, c = (-h - o_) / d_, (h - o_) / d_
            if a > c:
                a, c = c, a
            t0, t1 = max(t0, a), min(t1, c)
        if ok and t0 <= t1 and t1 > skip:
            t = max(t0, 0.0)
            if t > skip and (best is None or t < best):
                best, hit = t, b
    return best, hit


def band(x, lo0, lo1, hi1, hi0):
    if x <= lo0 or x >= hi0:
        return 0.0
    if x < lo1:
        return (x - lo0) / (lo1 - lo0)
    if x > hi1:
        return (hi0 - x) / (hi0 - hi1)
    return 1.0


def view(S, p, u, width):
    boxes, lamps, small = S
    n = left(u)
    out = {}
    # closure
    t, hit = ray(boxes, p, u)
    if hit is None or t > REACH:
        out["closure"], what = 0.0, "nothing"
    else:
        base = {"landmark": 1.0, "feature": 0.9, "house": 0.7, "wall": 0.45}[hit[7]]
        if hit[7] == "wall":                                     # a wall with a feature set in it is read as the feature
            t2, h2 = ray([b for b in boxes if b[7] == "feature"], p, u)
            if h2 is not None and abs(t2 - t) < 2.0:
                base = 0.9
        out["closure"], what = base * (1.0 if t < 140.0 else max(0.4, 1.0 - (t - 140.0) / 200.0)), f"{hit[9]} at {t:.0f} m"
    # enclosure, variety
    hs, protos, fams = [], [], set()
    for b in boxes:
        if b[7] != "house":
            continue
        v = (b[0] - p[0], b[1] - p[1])
        dd = norm(v)
        if dd < 25.0 and abs(dot(v, n)) < width / 2 + b[5] * 2 + 3.0:
            hs.append(b[6])
        if 2.0 < dd < 40.0 and dot(v, u) / dd > EYE_CONE:
            protos.append(b[8])
            fams.add(b[9])
    out["enclosure"] = band((sum(hs) / len(hs)) / width, 0.2, 0.6, 1.6, 3.0) if hs else 0.0
    if protos:
        single = sum(1 for q in protos if protos.count(q) == 1) / len(protos)
        out["variety"] = single * min(1.0, len(fams) / 4.0)
    else:
        out["variety"] = 0.0
    # rhythm, light
    ahead = sorted(dot((lx - p[0], ly - p[1]), u) for (lx, ly, _) in lamps
                   if 0.0 < dot((lx - p[0], ly - p[1]), u) < 45.0 and abs(dot((lx - p[0], ly - p[1]), n)) < width / 2 + 1.0)
    gaps = [b - a for a, b in zip(ahead, ahead[1:]) if b - a > 1.5]         # (a pair across the street is one beat)
    if len(gaps) >= 2:
        m = sum(gaps) / len(gaps)
        cv = math.sqrt(sum((g - m) ** 2 for g in gaps) / len(gaps)) / m
        out["rhythm"] = max(0.0, 1.0 - cv * 2.0)
    else:
        out["rhythm"] = 0.5 if gaps else 0.0
    cd = sum(c for (lx, ly, c) in lamps if math.hypot(lx - p[0], ly - p[1]) < 22.0)
    want = lamp_cd(width) * (44.0 / 12.0)
    out["light"] = band(cd / want, 0.15, 0.6, 1.8, 4.0)
    # foreground
    near = block = 0
    for (sx, sy, a) in small:
        v = (sx - p[0], sy - p[1])
        f, s = dot(v, u), abs(dot(v, n))
        if 0.0 < f < 3.0 and s < 1.2:
            block += 1
        elif 3.0 <= f < 14.0 and s < 0.8:
            block += 1
        elif 3.0 <= f < 14.0 and s < width / 2 + 2.0:
            near += 1
    out["foreground"] = 0.0 if block else (1.0 if 1 <= near <= 5 else 0.6 if near <= 9 and near else 0.35)
    return out, what


def walk(layout, plan=None):
    plan = plan or PL.plan({k: v for k, v in (layout.get("params") or {}).items() if k in PL.PARAMS})
    S = scene(layout)
    streets, stops = [], []
    for s in plan["streets"]:
        a, b = s["a"], s["b"]
        L = norm(sub(b, a))
        t = unit(sub(b, a))
        acc = {k: 0.0 for k in NAMES}
        cnt = 0
        for direction, u in (("out", t), ("in", mul(t, -1.0))):
            k = max(1, int(L // STEP))
            for i in range(k):
                p = add(a, t, (i + 0.5) * L / k)
                sc, what = view(S, p, u, s["width"])
                for n_ in NAMES:
                    acc[n_] += sc[n_]
                cnt += 1
                stops.append({"street": s["name"], "dir": direction, "pos": [round(p[0], 1), round(p[1], 1)], "score": round(sum(sc.values()) / len(sc), 3),
                              "ends_on": what, **{k_: round(v, 2) for k_, v in sc.items()}})
        row = {k_: round(v / cnt, 3) for k_, v in acc.items()}
        row.update(name=s["name"], cls=s["cls"], len=round(L, 1), score=round(sum(acc.values()) / cnt / len(NAMES), 3))
        streets.append(row)
    tot = sum(s["len"] for s in streets)
    city = {k_: round(sum(s[k_] * s["len"] for s in streets) / tot, 3) for k_ in NAMES + ("score",)}
    return {"city": city, "streets": streets, "stops": stops}


def report(res, worst=10):
    c = res["city"]
    out = [f"city {c['score']:.3f}   " + "  ".join(f"{k} {c[k]:.2f}" for k in NAMES)]
    by = {}
    for s in res["streets"]:
        by.setdefault(s["cls"], []).append(s)
    for cls, ss in by.items():
        n = sum(s["len"] for s in ss)
        out.append(f"  {cls:<10} {len(ss):>2} streets {n:6.0f} m  {sum(s['score'] * s['len'] for s in ss) / n:.3f}   " +
                   "  ".join(f"{k} {sum(s[k] * s['len'] for s in ss) / n:.2f}" for k in NAMES))
    out.append(f"worst {worst} stops:")
    for st in sorted(res["stops"], key=lambda q: q["score"])[:worst]:
        low = sorted(NAMES, key=lambda k: st[k])[:2]
        out.append(f"  {st['score']:.2f}  {st['street']:<9} {st['dir']:<3} at {st['pos']}  ends on {st['ends_on']};  weakest: " +
                   ", ".join(f"{k} {st[k]:.2f}" for k in low))
    return "\n".join(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    worst = int(args[args.index("--worst") + 1]) if "--worst" in args else 10
    if "--seeds" in args:
        os.environ.setdefault("TSQ_ASSET_DIR", "release")
        L = importlib.import_module("layout")
        rank = []
        for sd in args[args.index("--seeds") + 1].split(","):
            res = walk(L.generate(int(sd)))
            rank.append((res["city"]["score"], int(sd), res["city"]))
            print(f"seed {sd}: {res['city']['score']:.3f}  " + "  ".join(f"{k} {res['city'][k]:.2f}" for k in NAMES), flush=True)
        print("best seed:", max(rank)[1])
        sys.exit(0)
    path = next((a for a in args if a.endswith(".json") and args[args.index(a) - 1] != "--json"), os.path.join(os.path.dirname(HERE), "out", "city", "layout.json"))
    res = walk(json.load(open(path)))
    print(report(res, worst))
    if "--json" in args:
        json.dump(res, open(args[args.index("--json") + 1], "w"), indent=1)
