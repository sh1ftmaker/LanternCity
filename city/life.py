#!/usr/bin/env python3
"""What the walk page's life layer (web/engine/life*.js: rain, townsfolk, sound) needs to know about the city that
the bake does not carry: where the streets run and how wide they are, and where the things stand that people and
sounds gather at. Read off the plan and the layout, written small.

    python3 city/life.py            # out/city/layout.json -> web/life/city.json

Frame: the town's (x east, y north, z up, metres); `face` is the unit vector a thing's front looks along.
"""
import os
import sys
import json
import math

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import plan as PL  # noqa: E402

SPOTS = {   # asset -> kind of place
    "bench_park": "bench", "bench_stone": "bench", "cafe_chair": "chair", "cafe_table": "table",
    "wall_fountain": "fountain", "monument_star": "monument", "hanging_sign": "sign", "awning": "awning",
    "lamp_post_gas": "lamp", "lamp_post_globe": "lamp", "wall_lantern": "lamp",
    "tree_plane": "tree", "tree_cypress": "tree", "tree_ornamental": "tree",
    "gate_arch_town": "gate", "tower_keep_ornate": "tower", "clock_tower_hall": "hall", "cafe_gallery": "cafe",
    "hotel": "hotel", "shop_corner": "shop", "shop_luggage": "shop", "shop_tailor": "shop", "warehouse": "warehouse",
    "house_timber": "house", "house_stone": "house", "townhouse_narrow": "house", "tower_house": "house",
    "bicycle": "bicycle", "hand_cart": "cart", "flower_bed": "garden",
}


def r3(v):
    return [round(float(c), 3) for c in v]


def main():
    layout = json.load(open(os.path.join(ROOT, "out", "city", "layout.json")))
    P = PL.plan(layout.get("params"))
    out = {
        "frame": layout["frame"],
        "plaza": {"radius": P["plaza"]["radius"], "apothem": round(P["plaza"]["apothem"], 3),
                  "verts": [r3(v) for v in P["plaza"]["verts"]], "mouths": P["plaza"]["mouths"]},
        # a street: centre line a -> b, full width between the building lines, the carriageway in its middle
        # (width == carriage: a lane, no pavements). Pavements are at z 0, carriageways at -0.12.
        "streets": [{"name": s["name"], "cls": s["cls"], "a": r3(s["a"]), "b": r3(s["b"]), "width": s["width"],
                     "carriage": s["carriage"]} for s in P["streets"]],
        "junctions": [r3(j["pos"]) for j in P["junctions"]],
        "ends": [{"kind": e["kind"], "street": e["street"], "pos": r3(e["pos"]), "out": r3(e["out"])} for e in P["ends"]],
        "wall": {"radius": P["wall"]["radius"], "verts": [r3(v) for v in P["wall"]["verts"]]},
        "spots": {},
    }
    for it in layout["items"]:
        kind = SPOTS.get(it["asset"])
        if not kind:
            continue
        a = math.radians(it["rot"] - 90.0)
        s = {"pos": r3(it["pos"]), "face": [round(math.cos(a), 4), round(math.sin(a), 4)]}
        p = it.get("params") or {}
        for k in ("width", "height"):
            if k in p:
                s[k] = round(p[k] * it.get("scale", 1.0), 2)
        if kind in ("lamp", "tree", "shop", "house", "bench", "sign"):
            s["asset"] = it["asset"]
        out["spots"].setdefault(kind, []).append(s)
    dst = os.path.join(ROOT, "web", "life", "city.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("life:", dst, os.path.getsize(dst), "bytes;", {k: len(v) for k, v in out["spots"].items()})


if __name__ == "__main__":
    main()
