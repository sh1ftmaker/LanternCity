# LanternCity: placing assets well at the scale of a city

LanternTown composes one square. Its rules ("derive everything from the plaza frame and the fountain", "one lamp
family per zone", "no lone singles", "cameras are part of the layout") are written for a space you can see across.
A city cannot be composed that way: nobody sees it whole, and a rule set written place by place does not scale past
a few places. `city/` is a second layout generator that keeps the town's principles and lifts them one level: the
*plan* is generated, and every placement rule reads the plan instead of naming a place.

```bash
TSQ_TOWN=city python3 tools/town.py all        # layout, builds, terrain, resolve -> out/city/town.json
python3 city/view.py out/city/plan.svg --layout out/city/layout.json     # the plan as a drawing
python3 city/score.py                           # walk every street, score every view
TSQ_TOWN=city python3 tools/town.py render      # the review shots -> out/renders/_city/
python3 tools/webbake.py --town city            # the baked build the walk page loads (/town/?town=city)
```

The city is a walled hub town, about 216 m across: an octagonal plaza with a tower at its centre, three avenues,
one ring street, eight outer radials (four end in a gate, four on a wall tower), a lane from the middle of every
ring side, a lane inside the wall. Seed 1: 209 buildings in 70 rows, 875 items of 55 assets, 312 distinct builds.

## The strategy: five scales, each derived from the one above

| Scale | Where | What is decided | From what |
|---|---|---|---|
| 1 city | `city/plan.py` | centre, plaza, avenues, ring, radials, lanes, wall | three radii and the number of radials |
| 2 district | `ZONES`, `THEMES` in `city/layout.py` | building families and heights, lamp family, banner colour, paving, loose goods | which street a front faces, which sector it lies in |
| 3 block | `plan.corner()`, `fill_row()` | rows of lots, who holds a corner, what becomes of the left-over wedges | the block's polygon and the rank of the streets round it |
| 4 street | section 9 of `generate()` | lamps, trees, benches, goods, bollards | the street's class, its length, the party walls of its rows |
| 5 place | sections 10 - 11 | the plaza's lamp ring, bench pairs, terrace, lantern trees; the corner courts | the place's own centre, radii and edges |

### 1. Every street ends on something

The plan is radial on a *polygonal* lattice. Ring and wall are polygons with their vertices on the radials, so
between two radials every building line is straight (a row of houses is a plain row) and every radial meets ring and
wall symmetrically (one parametric junction plate, `street_junction`, with a `sweep` for the bend).

What the form buys is closure, for nothing: an avenue runs at the centre tower one way and at a gate the other; a
diagonal street ends on a wall tower one way and, the other way, on the bend of the ring - which is closed by a
garden wall with a lit fountain in it, the centre tower above; a lane ends on a wall tower and on the ring's far
front. Only three of the eight radials enter the plaza. The other five are closed by a building that stands across
the plaza's corner and faces the centre (the hall on the main axis, then hotel, cafe, a tower house, a corner
shop: one anchor per quarter), so the plaza is a room with three doors, not a roundabout.

### 2. A front belongs to a district

A row never asks where it is; it asks what it fronts (plaza, avenue, ring, boulevard, street, lane) and which
sector it lies in. The front gives the base palette and the storey target (the plaza highest, the lanes lowest:
the skyline rises to the centre), the sector's theme bends it (merchant stone, timber, trade brick and warehouses,
garden houses) and names the lane's paving, the trees, the banner colour and the goods that stand about.

### 3. Corners by rule, and no leftovers

Straight fronts on a polygon mean block corners that are not right angles, and rectangular houses do not fill
them. `plan.corner()` decides every corner from the turn of the building line and the rank of the two streets:

* **through** (under 12 degrees): the rows run on.
* **corner** (over 60 degrees): the row on the higher street owns the corner and gets a corner building (corner
  shop, tower house). At an obtuse block corner the other row begins where its flank touches the owner's back
  corner; at an acute one the owner also stops short so that its flank does not stand out into the side street.
  The wedge this leaves is paved and furnished as a **corner court** (a pollard plane in a grate, or an urn and a
  stone bench); what stays open behind it is closed by a yard wall with ivy.
* **bend** (12 - 60 degrees, where the ring bends with no radial on the inside): both rows stop where their backs
  touch; the gap between the fronts is a **garden gap**: a wall, a fountain or the star monument set in it,
  cypresses behind. It is exactly what a street from outside looks at.
* **chamfer** (a hollow corner: the plaza's own): a feature building across the corner, facing the open space.

The geometry's remainders are thereby the city's small places, the same kind at the same kind of corner, which is
what makes them read as designed.

Lots come from a pool of prototypes (asset, variant, seed: 60 building meshes for 209 buildings). A row is filled
so that it never repeats its neighbour, a prototype is not used again within 46 m (nor its asset + variant within
17 m), and the row is then scaled by a few per cent (0.94 - 1.01 here) to fit its front exactly: no slivers, no
one-off widths to build, and no two rows alike.

### 4. Furniture stands on the street's module

Lamps first, in the family of the street's class: twin gas lamps in facing pairs along an avenue, globe lamps in
pairs with a plane tree in every bay between them along a boulevard (a bench under every other tree), single gas
lamps in zigzag along the ring and the lesser streets, wall lanterns on the party walls of a lane. Counts follow
from the length (the module is stretched to fit, the first and last lamp keep their distance from the junction).
Loose goods stand where two houses meet - there is never a door or a window there - close to the wall, turned no
more than 8 degrees, from the sector's palette; nothing loose is put on a carriageway (a keep-out polygon per
street and junction, checked again at resolve time).

### 5. A place is set out from its own centre

The plaza floor (`plaza_round`) draws the plan: a stepped dais for the tower, flagged walks to the three avenue
mouths, two sett bands, a dark edge course. The layout reads the same numbers: eight twin lamps on the inner band
between the radii, each flanked by a pair (benches at four, urns at four), a lantern tree in the corner court
either side of every mouth, the cafe's terrace in two rows under two parasols with a candle on every table.

## Serial vision as a number (`city/score.py`)

A plan can be correct and dull to walk. The scorer walks every street both ways, stops every 6 m and scores the
view on six things (each 0 - 1): **closure** (what the axis ends on), **enclosure** (height of the fronts over the
width between them), **rhythm** (regularity of the lamps ahead), **variety** (no clones in one look, several
families), **light** (candela near the walker against what the width asks for), **foreground** (something to pass,
nothing in the way). It prints the mean per class of street and the worst stops with their two weakest terms, and
`--seeds 1,2,3` ranks seeds. It is how the first layout was read before a single asset was built: lanes and
diagonals scored 0 on closure until the wall existed (0.64 -> 0.88 for the city).

## New pieces

| | |
|---|---|
| `assets/city/street_run.py` | a street section between junctions: cambered carriageway, sett gutters, cut granite kerbs, flag pavements; with no pavements a lane dished to a kennel; butt or raised-table ends |
| `assets/city/street_junction.py` | the plate where up to four streets meet, side arms swept for a ring bending at a radial; kerbs round the corners, crossings, a rosette |
| `assets/city/plaza_round.py` | the plaza floor: dais, radial walks, ring bands, edge course; mouths cut where avenues enter |
| `assets/city/city_wall_run.py` | a run of the town wall seen from inside: blind arcade, wall-walk, lanterns, a tower over the joint of two runs |
| `tools/bl_terrain.py` kind `poly` | ground patches of any outline: block yards, corner courts, the wall lane |

Levels: z = 0 is the pavement at the building line (what buildings stand on); the carriageway lies 0.12 m lower.
The walk page's navigation takes axis-aligned rectangles only, so the layout rasterises the walkable polygons
(pavements and places at 0, carriageways at -0.12) into rectangles of half a metre (`raster()`).

## What it does not do yet

* One ring, one plaza. `r_ring` / `r_wall` / `radials` are parameters, but a second ring needs the block builder
  to split outer blocks (the corner rule and the row filler already take any polygon).
* No level changes, no water: the town's terrace, stairs, canal and bridge rules are not carried over.
* Doors are avoided by standing things at party walls, not by reading door sockets.
* The scorer measures the plan, not the picture: it knows fronts as boxes and lamps as points.

## Life: weather, townsfolk, sound (`web/engine/life*.js`)

The baked town is a still picture; the walk page lays a runtime layer over it that lights itself from the bake's
lantern list. `life.js` is the core (one eased weather state, `lightAt()` for the lanterns' light on a point, the
controls, an event bus); `city/life.py` writes the streets and spots it reads (`web/life/city.json`). Three parts:
`life_weather.js` (rain lit by the nearest lamps, rings and awning drips, mist, sheet lightning, moths, bats, leaves),
`life_people.js` (faceted period figures on a pavement graph: they stroll, stop at shop windows, sit when it is dry,
open umbrellas in rain and go home in a storm; two draw calls) and `life_audio.js` (placed sound, off until switched
on; files and credits in `web/life/audio/`). `?life=0` turns it off, `?weather=rain` holds a weather, `?people=N`.
It does not rain under an awning, in a gate's passage or on the cafe's terrace (boxes built from the spots, tested in
the rain's vertex stage). Figures are lit only by the lanterns no house hides from them (`sees()` against the tall
colliders, looked up again every 0.7 m walked; `?pp_occl=0` for the light as it was). The walker cannot pass through
someone who cannot step aside. On a phone in the hand every tier takes a smaller crowd and less rain (`?hand=0|1`).
