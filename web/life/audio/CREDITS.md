# LanternCity sound credits (`web/life/audio/`)

Played by `web/engine/life_audio.js`; nothing here is fetched until the visitor switches sound on, and then only
the files the moment needs. All 23 files are AAC-LC `.m4a`, 44.1 kHz, copied unchanged from the owner's
Lanternfall project (`data/audio/`, credits in its `fx/audio/CREDITS.md`). Each is one of:

1. **Synthesised or composed for Lanternfall** (numpy/scipy code in its `tools/audio/`: modal, additive and
   Karplus-Strong synthesis, filtered noise; no samples, sound fonts or AI audio generators; the melody of the waltz
   is an original Lanternfall theme), by the same owner as this project.
2. **CC0 1.0 (public domain dedication) field recordings from Freesound**, edited in Lanternfall (trimmed,
   filtered, loudness-normalised, looped with a 1.5 s crossfade or cut into single events). The licence was read on
   each sound's page when it was downloaded for Lanternfall. CC0 needs no attribution; the recordists are credited
   anyway. Licence text: `CC0-1.0.txt`.

Looped files carry 0.5 s of pre-roll and post-roll; they are looped on the decoded buffer between the loop points
given in `FILES` at the top of `life_audio.js` (all `[0.5, 0.5 + L]`), never with `<audio loop>`.

| file | what | heard as | source | licence |
|---|---|---|---|---|
| `bed_gap.m4a` | wind in the trees at night over a breeze through oak leaves (stereo loop, 28 s) | the night-air bed | [fs37873](https://freesound.org/people/philippe%20b/sounds/37873/) "vent nocturne dans les arbres" by philippe b; [fs435206](https://freesound.org/people/kvgarlic/sounds/435206/) "SummerWindThroughOakLeaves..." by kvgarlic | CC0 1.0 |
| `wind.m4a` | strong wind through big trees, powerful gusts (stereo loop, 24 s) | the gale on top of the bed in wind and storm | [fs454358](https://freesound.org/people/kyles/sounds/454358/) "wind heavy strong through big trees ..." by kyles | CC0 1.0 |
| `rain_open.m4a` | rain on paving (stereo loop, 16 s) | rain, full and (high-passed) as the drizzle hiss | synthesised (Lanternfall `tools/audio/weather.py`) | own work |
| `rain_roof.m4a` | rain drumming on a roof heard from close by (stereo loop, 14 s) | the eaves in narrow streets | synthesised (same) | own work |
| `thunder_1.m4a`, `thunder_2.m4a` | thunder rolls (stereo, 8 s) | thunder after lightning | synthesised (same) | own work |
| `fountain_loop.m4a` | a fountain in a square (mono loop, 11 s) | the four wall fountains | [fs618285](https://freesound.org/people/The_Runner_01/sounds/618285/) "Fountain Water.wav" by The_Runner_01 | CC0 1.0 |
| `crowd_sparse.m4a` | a plaza with people walking and talking (stereo loop, 15 s) | the murmur where few people are about | [fs461060](https://freesound.org/people/Juan.Solo/sounds/461060/) "Ambiente gente plaza ciudad // Crowd people square city" by Juan.Solo | CC0 1.0 |
| `crowd_murmur.m4a` | a large outdoor crowd's walla (stereo loop, 28 s) | the murmur where many are | [fs848976](https://freesound.org/people/Icortes92/sounds/848976/) "CRWDMisc_Walla Outdoor Large Crowd ..." by Icortes92 | CC0 1.0 |
| `rosewick_waltz.m4a` | a slow string waltz (3/4, violins, violas, cello, harp; mono loop, 26.7 s) | music from the cafe | composed and synthesised for Lanternfall | own work |
| `spire_bell_1.m4a` | a church-type bell on D3, three strokes (mono, 10 s) | the tower clock (the last stroke and its tail) | synthesised (modal) | own work |
| `footstep_stone_1..5.m4a` | boot steps on stone (mono) | the walker's steps, the townsfolk's | [fs521590](https://freesound.org/people/Fission9/sounds/521590/) "Hiking Boot Footsteps on Stone" by Fission9 | CC0 1.0 |
| `creak_1..3.m4a` | timber creaks (stick-slip pulses through wooden resonances; mono) | hanging signs in a gust | synthesised | own work |
| `owl_1.m4a` | owl hoots | an owl in a far tree | [fs465697](https://freesound.org/people/Breviceps/sounds/465697/) "Owl Hoot" by Breviceps | CC0 1.0 |
| `owl_3.m4a` | tawny owl hooting | the same | [fs745208](https://freesound.org/people/Patrick_Corra/sounds/745208/) "Tawny owl hooting" by Patrick_Corra | CC0 1.0 |
| `nightingale_1.m4a`, `nightingale_4.m4a` | nightingale song phrases | a nightingale in a far tree | [fs521035](https://freesound.org/people/smand/sounds/521035/) "Nightingale Song" by smand | CC0 1.0 |

Made in code, no file: the door shut down a street (latch click, damped wooden modes, a few late darker copies for
the street) and the splash of a wet step (`makeSynth()` in `life_audio.js`).
