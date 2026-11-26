#!/usr/bin/env python3
"""The city plan as a drawing (stdlib only): python3 city/view.py [out.svg] [--layout out/city/layout.json] [--set k=v,..]

Draws the plan (city/plan.py): streets, junction plates, blocks, rows, courts, gaps, features, the wall; and, with
--layout, what the layout generator put on it: building footprints by asset, lamps, trees, props, cameras.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan as PL  # noqa: E402

COL = {"avenue": "#c9b79a", "boulevard": "#bfb49c", "ring": "#b3aa98", "street": "#a9a294", "lane": "#9a9488"}
BCOL = {"house_timber": "#b5651d", "house_stone": "#9a9a8a", "townhouse_narrow": "#c98f6b", "shop_corner": "#d4a017", "shop_luggage": "#c2703d",
        "shop_tailor": "#b84a62", "tower_house": "#7d6b8f", "warehouse": "#8b4a3a", "hotel": "#3f6b8f", "cafe_gallery": "#4f8f5a",
        "arcade_passage": "#6f6f4f", "clock_tower_hall": "#2f4f7f", "tower_keep_ornate": "#7f2f2f", "gate_arch_town": "#5f5f5f",
        "monument_star": "#d48f17", "backdrop_row": "#3a3f55", "castle_far": "#2a2f45"}


def svg(plan, layout=None, size=1800, pad=14.0, labels=True):
    R = plan["wall"]["radius"] + pad
    ext = R
    if layout:
        for it in layout["items"]:
            ext = max(ext, abs(it["pos"][0]) + 6, abs(it["pos"][1]) + 6)
        ext = min(ext, R + 80)
    k = size / (2 * ext)
    X = lambda p: f"{(p[0] + ext) * k:.1f},{(ext - p[1]) * k:.1f}"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}" font-family="sans-serif">',
         f'<rect width="{size}" height="{size}" fill="#1b2230"/>']
    poly = lambda pts, **a: o.append('<polygon points="' + " ".join(X(p) for p in pts) + '" ' + " ".join(f'{n.replace("_", "-")}="{v}"' for n, v in a.items()) + '/>')
    line = lambda a, b, **at: o.append(f'<polyline points="{X(a)} {X(b)}" ' + " ".join(f'{n.replace("_", "-")}="{v}"' for n, v in at.items()) + ' fill="none"/>')
    circ = lambda p, r, **at: o.append(f'<circle cx="{(p[0] + ext) * k:.1f}" cy="{(ext - p[1]) * k:.1f}" r="{max(r * k, 0.8):.1f}" ' + " ".join(f'{n.replace("_", "-")}="{v}"' for n, v in at.items()) + '/>')
    text = lambda p, s, sz=11, fill="#dfe6f0": o.append(f'<text x="{(p[0] + ext) * k:.1f}" y="{(ext - p[1]) * k:.1f}" font-size="{sz}" fill="{fill}" text-anchor="middle">{s}</text>')

    # wall lane (the ring between the blocks' back line and the wall), blocks, plaza
    wv = plan["wall"]["verts"]
    poly(wv, fill="#57534a", stroke="none")
    for b in plan["blocks"]:
        poly(b["poly"], fill="#2c3a2e" if b["zone"] == "outer" else "#33402f", stroke="#0e1410", stroke_width=1)
    pz = plan["plaza"]
    poly(pz["verts"], fill="#b9ad96", stroke="none")
    for s in plan["streets"]:
        t = PL.unit(PL.sub(s["b"], s["a"]))
        n = PL.left(t)
        h = s["width"] / 2
        poly([PL.add(s["a"], n, h), PL.add(s["b"], n, h), PL.add(s["b"], n, -h), PL.add(s["a"], n, -h)], fill=COL[s["cls"]], stroke="none")
        if s["carriage"] < s["width"]:
            h = s["carriage"] / 2
            poly([PL.add(s["a"], n, h), PL.add(s["b"], n, h), PL.add(s["b"], n, -h), PL.add(s["a"], n, -h)], fill="#6f6a62", stroke="none")
    for j in plan["junctions"]:
        poly(j["outline"], fill="#7d776c", stroke="#4a463f", stroke_width=0.6)
    for c in plan["courts"]:
        poly(c["poly"], fill="#8fae7a" if c["kind"] == "tip" else "#a3b98f", stroke="none")
    for g in plan["gaps"]:
        line(g["a"], g["b"], stroke={"garden": "#7fe07f", "yard": "#e0c07f", "rear": "#8f7f5f"}[g["kind"]], stroke_width=2.5 if g["kind"] != "rear" else 1.5)
    # the wall
    for i in range(len(wv)):
        line(wv[i], wv[(i + 1) % len(wv)], stroke="#d8d0c0", stroke_width=max(2.0, plan["params"]["wall_t"] * k))
    for e in plan["ends"]:
        circ(e["pos"], 3.2 if e["kind"] != "gate" else 4.5, fill="#e06f4f" if e["kind"] == "gate" else "#d8d0c0")
    if not layout:
        d = plan["params"]["depth"]
        for r in plan["rows"]:
            n = PL.left(r["dir"])
            poly([r["a"], r["b"], PL.add(r["b"], n, d), PL.add(r["a"], n, d)], fill="#a0522d", fill_opacity=0.55, stroke="#f0d8b0", stroke_width=0.8)
            for end, p in (("start", r["a"]), ("end", r["b"])):
                if r[end] == "owner":
                    circ(p, 0.9, fill="#ffd24f")
        for f in plan["features"]:
            t = PL.left(f["face"])
            w, dd = f["width"], (12.0 if f["kind"] == "hall" else d)
            p = f["pos"]
            poly([PL.add(p, t, w / 2), PL.add(p, t, -w / 2), PL.add(PL.add(p, t, -w / 2), f["face"], -dd), PL.add(PL.add(p, t, w / 2), f["face"], -dd)],
                 fill="#2f4f7f" if f["kind"] == "hall" else "#7d6b8f", stroke="#fff", stroke_width=0.8)
    else:
        lamps = 0
        for it in layout["items"]:
            a, (x, y, z), rt, s = it["asset"], it["pos"], it["rot"], it.get("scale", 1.0)
            P = it.get("params") or {}
            W = lambda lx, ly: PL.add((x, y), PL.rot((lx * s, ly * s), rt))
            if it.get("collide") == "building":
                w, dd = P.get("width", 6.0), P.get("depth", 8.0)
                poly([W(-w / 2, 0), W(w / 2, 0), W(w / 2, dd), W(-w / 2, dd)], fill=BCOL.get(a, "#888"), stroke="#10141c", stroke_width=0.7)
                line(W(-w / 2 + 0.3, 0.25), W(w / 2 - 0.3, 0.25), stroke="#ffe9b0", stroke_width=1.2)
            elif it.get("collide") == "passage":
                w, dd = P.get("width", 6.0), P.get("depth", 4.0)
                poly([W(-w / 2, -dd / 2), W(w / 2, -dd / 2), W(w / 2, dd / 2), W(-w / 2, dd / 2)], fill=BCOL.get(a, "#888"), stroke="#fff", stroke_width=0.7)
            elif a in ("street_run", "street_junction", "plaza_round"):
                continue
            elif a == "city_wall_run":
                continue
            elif a == "backdrop_row":
                w, dd = P.get("length", 20.0), P.get("depth", 8.0)
                poly([W(-w / 2, -dd / 2), W(w / 2, -dd / 2), W(w / 2, dd / 2), W(-w / 2, dd / 2)], fill="#2c3145", stroke="#454b66", stroke_width=0.6)
            elif a.startswith("lamp_post") or a in ("wall_lantern", "gate_pier", "brazier"):
                circ((x, y), 3.2, fill="#ffcf6a", fill_opacity=0.16)
                circ((x, y), 0.35, fill="#ffdf8a")
                lamps += 1
            elif a.startswith("tree_") or a in ("topiary",):
                circ((x, y), {"tree_plane": 3.2, "tree_cypress": 1.0, "tree_ornamental": 2.0}.get(a, 0.6), fill="#3f8f4f", fill_opacity=0.55, stroke="#1f4f2f", stroke_width=0.5)
            elif a in ("wall_stone_run", "iron_railing", "balustrade", "hedge_run", "iron_gate"):
                L = P.get("length", P.get("width", 2.0))
                line(W(-L / 2, 0), W(L / 2, 0), stroke="#cfc6b4" if a != "hedge_run" else "#5faf5f", stroke_width=1.6)
            elif a in ("fountain_tiered", "monument_star", "tower_keep_ornate", "well_stone", "bandstand", "statue_figure", "wall_fountain"):
                circ((x, y), P.get("diameter", P.get("width", 3.0)) / 2, fill=BCOL.get(a, "#6fc0e0"), stroke="#fff", stroke_width=0.8)
            elif "attach" in it or "on" in it or z > 1.5:
                continue
            else:
                circ((x, y), 0.3, fill="#e8a0c0")
        for sh in layout.get("shots", []):
            p, t = sh["pos"], sh["target"]
            line(p, (p[0] + (t[0] - p[0]) * 0.35, p[1] + (t[1] - p[1]) * 0.35), stroke="#6fd0ff", stroke_width=1.2)
            circ(p, 0.8, fill="#6fd0ff")
    if labels:
        for s in plan["streets"]:
            text(PL.mid(s["a"], s["b"]), s["name"], 9, "#20242c")
    o.append("</svg>")
    return "\n".join(o)


if __name__ == "__main__":
    args = sys.argv[1:]
    out = next((a for a in args if a.endswith(".svg")), "out/city/plan.svg")
    ov = {}
    if "--set" in args:
        for pair in args[args.index("--set") + 1].split(","):
            kk, v = pair.split("=", 1)
            ov[kk] = float(v)
    layout = json.load(open(args[args.index("--layout") + 1])) if "--layout" in args else None
    if layout:
        ov = {**{kk: v for kk, v in (layout.get("params") or {}).items() if kk in PL.PARAMS}, **ov}
    p = PL.plan(ov)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    open(out, "w").write(svg(p, layout, labels="--no-labels" not in args))
    print(out, f"{len(p['streets'])} streets, {len(p['junctions'])} junctions, {len(p['blocks'])} blocks, {len(p['rows'])} rows "
          f"({sum(r['len'] for r in p['rows']):.0f} m of frontage), {len(p['courts'])} courts, {len(p['gaps'])} gaps, {len(p['features'])} features")
