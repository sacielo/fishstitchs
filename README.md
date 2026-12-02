# fishstitch - cube faces -> 2pi dome master

Stitch six cube-face renders into a 2π dome master (upper hemisphere) for dome
caving / fulldome. Input: six square images of **one camera at one point**, or
one ordinary rectangular render — see *One rectangular frame* below. Output:
equidistant fisheye (default, 180 deg, radius linear in polar angle, the 2π master)
or equirectangular, with per-face 90 deg roll corrections and a cross-face seam
blend baked in. Only numpy + Pillow. (Names: `fishstitch.py` is the stitcher,
`fishcubeIt.py` drives VisIt — the `It` is VisIt.)

## Use

```
./fishstitch.py -i input --suffix 0001 --check    # always look at this first
./fishstitch.py -i input --suffix 0001 -o out/dome.png          # fisheye 2pi master
./fishstitch.py -i input --suffix 0001 --proj equirect -o out/dome_eq.png
./fishstitch.py --rect input/sample30_0001.png --fov 30 --look 0,45 -o out/patch.png
```

`NNNN` is the number VisIt appends, one per run. Aim `--up` at whichever face
holds the content — e.g. the first set made with `fishcubeIt.py` here had empty
sky in `top` and 86% object in `bottom`, so `--up bottom` was the one.

`--fov` is the frame's full field of view (VisIt's `viewAngle`) and it is never guessed;
`--look az,el` puts the frame anywhere on the dome in world angles. A cube face *is* also a
90 deg rectilinear image, so `--rect input/top0001.png --fov 90` is a second way to try the
mode with committed data, and it must fill exactly 33% of the dome.

Images are ignored by default (`*.png`, `*.jpg`) with one exception: **the six cube faces
in `input/` are committed**. They are real `fishcubeIt.py` output, 1024², 120 KiB
together, and `fishcubeIt.py` hides the annotations while it renders (`axes3D`,
`databaseInfoFlag`, `legendInfoFlag`, `userInfoFlag`) so they carry no dataset name, no
time, no axis labels. That makes them the stitcher's real test input, which `test_inputs()`
now checks (24/24 seams under 0.02, worst 0.0088).

The three `sample30_*` frames are committed as well, and their annotations are left **in**
on purpose: the axes and the dataset/time text are the best fiducial there is for judging
whether a `--rect` patch is embedded and superposed correctly, and the problem setups that
made them are public. They are 1024×942 and 1024×957, 1.2 MB between them, bytes exact (a
lossless re-encode would save only 2–16%, which is not worth rewriting real renders for).
Their `--fov` is VisIt's `viewAngle`, 30°, which is the *vertical* angle — what `--fov-on
height` assumes, so no flag is needed. `debug/mask_text.py` (the one tool here that also
needs scipy) will paint the text out if you want a frame without it, but it can only
guarantee that by covering 25–38% of the picture: without OCR a flat annotation glyph and
a flat-shaded scene look the same to a machine.

The folder keeps source and output apart: `input/` for source material, `out/` for
everything rendered, `debug/` for the brute-force orientation tool, the text censor and
`saveDome5.py` (the previous rig, kept for reference). `-i` defaults to `.`, so drop
`-i input` when you already sit in the folder holding the faces.

For batch loops over a whole archive, see *Handy loops*.

Face images are read as `<indir>/<face><suffix>.<ext>` with `<face>` in
top bottom front back left right (`bottom` is unused by a 2π dome).

| flag | default | meaning |
|---|---|---|
| `-i/--indir` | `.` | where the face images are |
| `--prefix/--suffix/--ext` | `''` / `''` / `png` | filename parts |
| `--size` | `0` | downscale each face to this before stitching (0 = native) |
| `-o/--out` | `dome2pi.png` | output file |
| `-W/--width` | `1024` | output width (fisheye square side; equirect is W x W/2) |
| `--proj` | `fisheye` | `fisheye` \| `equirect` |
| `--up` | `top` | face at the dome zenith — aim it at the content (`--up bottom` is fine, it just leaves `top` unused) |
| `--front` | `front` | face at azimuth centre — drawn at the fisheye's **bottom** edge |
| `--tilt` | `0` | degrees the dome's pole is off vertical; see *Tilted dome* |
| `--band` | `0` | seam blend width in degrees from each cube edge; 0 = exact seams |
| `--roll` | none | per-face roll, clockwise degrees: `top=90,front=-90` |
| `--mirror` | off | flip azimuth (fixes a left-right swapped render) |
| `--bg` | `75` | grey percent (0-100) of the pixels with no direction: the fisheye corners outside the circle; `0` = black |
| `--ss` | `1` | supersample factor, 2 = 4x samples then box-filter down |
| `--jobs` | `0` | processes for the row bands; `0` = every CPU we are allowed to use (capped at 16), `1` = serial |

## Face images

Six square PNGs named `<face><suffix>.<ext>`: the six views of one camera at
one point — yaw it 0/90/180/270 deg with up = scene up for `front/right/back/left`,
then pitch it +90/-90 deg for `top/bottom`. So each face is an ordinary
unmirrored photo (image right = look × up), 90 deg × 90 deg, square viewport.

E.g. a scene whose up axis is +Z, camera facing north with +Z up:

| file | camera looks | what is up in that image |
|---|---|---|
| frontNNNN.png | north | up (+Z) |
| rightNNNN.png | east | up (+Z) |
| backNNNN.png | south | up (+Z) |
| leftNNNN.png | west | up (+Z) |
| topNNNN.png | up | south (pitching up swings what was behind you to the top) |
| bottomNNNN.png | down | north |

Output orientation — the fisheye is a **first-person, up-looking** view, so what
`--front` sees is at the **bottom** edge (what is in front of you), its opposite
face at the top, `--up` at the centre, and `right` on the right. Azimuth therefore
runs front → right → back → left, which is counter-clockwise on screen and to the
right in the equirect. Equirect: row 0 = zenith, last row = horizon, width = 2π.
Pinned in pixels by `test_layout()` and, from a hand-built world (x=E, y=N, z=Up),
by `test_physical()`: a marker 45° up in the NE lands at row 173 col 173 of a
256² fisheye while all four flipped positions stay dark.

`fishcubeIt.py` sets exactly that rig in VisIt and saves the six files: `front`
is whatever you are looking at when you run it, and the scene up is your current
view up (force it with `W = np.array([0., 0., 1.])` near the bottom if you would
rather). It is **state neutral**: it reads live state with `Get*`, mutates live
copies, and restores everything (view, annotation flags, lights, save options)
at the end, so nothing you configured in the GUI gets stomped and you can run it
as many times as you like from any angle — each run is a fresh cube set. Name the
files for what each camera looks at, then pick the dome framing with `--up`/`--front` by name.

## Resolution

Nothing ties the output size to the face size: the dome is reprojected, so every
output pixel gathers from the faces wherever they happen to be. `-W` is free,
up or down, and does not have to be related to the face size at all. What is not
free is information:

* `W ≈ 2 × face size` is where dome pixels and face texels match for a 2π
  fisheye, so from 1024px faces `-W 2048` is the master worth rendering. Above
  that you are only interpolating (perfectly fine if something downstream wants a
  fixed 4K canvas); below it you are throwing detail away.
* the gather is bilinear and does not prefilter, so a large downscale shimmers.
  For small outputs buy `--ss`: `-W 512 --ss 3` renders 1536 and area-averages it
  (`BOX`) — same trick makes a clean preview instead of an aliased thumbnail.
* `--size N` resamples the *faces* (LANCZOS, good in both directions). Use it if
  the six files are not all the same size — the stitcher needs one common `n` and
  now says so — or to cap memory when rendering from huge faces.
* an equidistant fisheye is inherently softest at the rim: a pixel at the horizon
  covers up to ~1.6× the solid angle of one at the zenith. That is the
  projection, not a bug, and `--ss` will not undo it.

## Tilted dome

A planetarium dome is usually tilted (often ~30°, pole tipped forward) rather than
vertical, so its master must be tilted by the same amount: pass `--tilt 30`.

What `--tilt t` does, exactly (measured in `test_tilt()`):

- the dome's pole (the image's centre axis) tips **away from `--front`**, i.e. toward
  the face drawn at the top edge;
- the horizon at that top edge drops inward from the rim by exactly `t`, and a wedge
  of ground below the horizon replaces it there — correct, since on the tilted side
  the dome surface really is below the room's floor line;
- the zenith appears `t` below the centre, on the centre column;
- the `--front`-side horizon leaves the frame: the frame always covers 2π about its
  own pole, so an equal wedge has to leave as the ground wedge enters.

Which side is north depends only on which face you name in `--front`, so if your
content's north is on the other side of the frame use `--tilt -30`. Judge it on a
small render (`-W 512`) before the master: the horizon line should sit `t` inside the
rim on the side you expect, and the ground wedge should be under it.

## One rectangular frame: `--rect`

Almost every VisIt render ever saved is a single rectangular window, not a cube
set. `--rect` reprojects one of those past frames into the dome:

```
./fishstitch.py --rect oldframe.png --fov 30 -W 2048 -o dome.png      # centred hero frame
./fishstitch.py --rect oldframe.png --fov 90 --look 90,45 --opaque    # placed, --bg filled
```

By default the frame lands **alone, pointing up the `--up` face**, upright, since that is
what a single frame is for; `--look` exists only to put it somewhere else. At `--tilt 0`
that is the image centre. On a tilted master the frame stays nailed to the world while the
master tips, so it lands `--tilt` degrees off the image centre, toward `--front` — at
`--tilt 30 -W 2048` that is 341 px down, the same displacement the true zenith undergoes
(`test_rect()` pins it against `test_tilt()`'s number, to 0.1 px). Building the frame's
pose in the tilted basis instead — which is what an earlier revision did — pins it to the
centre and silently turns `--tilt` into a no-op on this path. To put a frame *on the tilted
dome pole itself*, say so: `--look 180,60` for a `--tilt 30` dome. And by default everything inside the circle that the frame never
saw is **transparent** (RGBA, alpha 0), so the patch drops straight onto another element —
a cube dome, a sky, a title — with no grey rectangle to colour-match. The corners outside
the circle stay opaque `--bg`, so the file still reads as a dome, and `--bg` is left
*under* the transparency, so flattening yields the old opaque master. `--opaque` asks for
that outright. At `--ss > 1` the area-average is done premultiplied, so the patch edge
carries no grey halo. `test_rect()` pins which pixels are transparent, not just that an
alpha channel exists.

A rectilinear frame *is* the gnomonic patch the dome already uses, so this is the
same map, not a second one. `test_rect()` puts one scene through both paths and they
agree to **0.00 levels over 9080 px**, and a real 90° VisIt frame reproduces the cube
stitch of the same scene to **0.00 levels over 33k pixels** of high-contrast content.
That also settles what the PNGs cannot say: `viewAngle` is the **full** FOV on both
axes of a square save, the principal point is dead centre, and the convention is the
unmirrored one. So `--fov` takes the number straight out of VisIt, no conversion.

What it cannot do is invent what the frame never saw. It fills a rectangular patch and
leaves the rest transparent (`--opaque` for the old `--bg` fill), and it prints the
fraction, which is small: 90°×90° (a square save) is 33% of the dome, 30°×30° is 4.3% —
about 24 such frames to cover one dome. Overlapping them and blending is downstream work;
this tool does not stitch patches to each other.

| flag | default | meaning |
|---|---|---|
| `--rect` | — | the PNG/JPG to reproject, any aspect ratio (no cube faces are read) |
| `--fov` | *required* | the frame's full field of view = VisIt's `viewAngle` |
| `--fov-on` | `height` | for a non-square frame, which side `--fov` spans: `height`, `width` or `short`; the other follows the aspect ratio |
| `--look` | up `--up` | `az,el` in **world** degrees (no tilt in them) to aim the frame elsewhere: az from `--front` toward the right, el up from the horizon |
| `--roll-img` | `0` | extra roll of the frame about its own look axis |
| `--opaque` | off | fill what the frame never saw with `--bg` instead of leaving it transparent |

Three things the pixels cannot tell you, so they are flags:

- **Which axis `--fov` belongs to**, for a frame that is not square. For VisIt this is
  settled: `viewAngle` is the **vertical** angle, because `vtkCamera`'s
  `UseHorizontalViewAngle` defaults to 0 and VisIt never sets it (read in 3.5.0 and VTK
  9.3), so `--fov-on height` is the default and needs no thinking. A 1024×942 frame at 30°
  is then 30° tall and 32.6° across, 4.6% of the dome; forcing `width` makes it 30° wide,
  3.9%, and it lands as a frame slightly too wide for the scene. `short` is the same
  answer for a landscape frame and wrong for a portrait one, so keep it for frames whose
  renderer you do not know. `--fov` itself is required rather than defaulted because a
  wrong FOV rescales the whole patch silently and no PNG records it.
- **The horizon** (only when you place it with `--look`). At `el 0` the frame is centred
  on the horizon, so its bottom half is below the floor plane and simply not in a 2π dome.
  It says so when this happens; centring on the content (`--look az,45` for a 30° frame)
  keeps it all inside. Aiming up the `--up` face by default, this cannot happen.
- **Roll.** `--look` gives the no-roll pose — a plain yaw then pitch, which is what a
  camera rig does — and `--roll-img` adds the rest. This bites at `el ±90`: pitching up
  from `az 0` ends with the image's up pointing at `az 180`, so a frame nailed to the
  zenith that comes out upside down wants `--roll-img 180`. `test_rect()` pins it.

One assumption the geometry cannot escape: the frame must have been rendered from **the
same camera centre** as the dome it joins, so that it differs from the dome by a rotation
alone. VisIt's *rotate* does that. *Pan* and *zoom* translate and dolly, and two frames
taken at different camera positions then differ by parallax, not by a rotation — fitting
three different-view 30° frames against each other finds no rotation that aligns them,
correctly. Fine for a distant scene, visibly wrong close up, and no reprojection fixes it.

## Handy loops

Repeated runs of the same command with different flags — the flags are the part worth
remembering. Every one of these is what produced the numbers quoted above.

```bash
# Whole archive, checked then stitched. NNNN is what VisIt appends, one per run.
for s in $(ls input/front*.png | grep -o '[0-9]\{4\}' | sort -u); do
  ./fishstitch.py -i input --suffix $s --check                       # seams first, always
  ./fishstitch.py -i input --suffix $s --up bottom -W 2048 -o out/dome$s.png
  ./fishstitch.py -i input --suffix $s --proj equirect -W 4096 -o out/dome${s}_eq.png
  ./fishstitch.py -i input --suffix $s --up right -W 2048 -o out/dome${s}_right.png # other zenith
  ./fishstitch.py -i input --suffix $s --ss 2 -W 2048 -o out/dome${s}_ss2.png       # 4x samples
done

# The same master at three tilts, to pick the one matching the physical dome. Positive
# tips the pole away from --front, so +30/-30 are the two ways a 30 deg mount can lean.
for t in 0 +30 -30; do
  ./fishstitch.py -i input --suffix 0001 --up bottom --tilt $t -W 2048 -o out/dome_tilt$t.png
done

# Past rectangular frames as centred hero patches. --fov is the VisIt viewAngle, never
# guessed; the loop only covers the naming, and the frames here are a mix of .png/.jpg.
for n in 0001 0002 0003; do
  f=input/sample30_$n.png; [ -f "$f" ] || f=input/sample30_$n.jpg
  ./fishstitch.py --rect "$f" --fov 30 -W 2048 --jobs 0 -o out/dome_s30_$n.png
done

# The same frames on a tilted dome: the master tips and the frames do not, so each patch
# lands 30 deg (341 px here) off the image centre, toward --front. Keep --tilt identical
# in every layer you composite, or the layers mean different sky directions.
for n in 0001 0002 0003; do
  f=input/sample30_$n.png; [ -f "$f" ] || f=input/sample30_$n.jpg
  ./fishstitch.py --rect "$f" --fov 30 --tilt 30 -W 2048 -o out/dome_s30_${n}_tilt30.png
done
```

Compositing a transparent patch over anything is a straight-alpha *over*, and needs both
sides rendered at the same `--tilt`:

```bash
python3 -c "
import numpy as np; from PIL import Image
a = np.asarray(Image.open('out/dome_s30_0001.png'), np.float32); b = np.asarray(Image.open('out/dome0001.png'), np.float32)[..., :3]
a[..., 3:4] /= 255; Image.fromarray((a[..., :3] * a[..., 3:4] + b * (1 - a[..., 3:4])).astype('uint8')).save('out/showcase.png')"
```

## Dome movie

`domeMovie.py` captures one cube set per time state, so a dome movie is just numbered
directories: `DOME_OUT/sets/0007/front.png … bottom.png`. Author the picture
interactively (plots, materials, lights, orbit), **save the session**, and that
session is the handoff: the batch run restores it and reproduces your framing.

Interactive, one set for the current view and state (GUI → Commands → Python):

```
Source('C:/dome/domeMovie.py')            # windows
Source('/path/to/dome/domeMovie.py')      # linux
```

Batch, the occasional case, from this folder:

```
visit -nowin -ci -c domeMovie.py          # -ci: an error must not drop you into a shell
```

Env vars steer both: `DOME_SESSION=some.session` (restore it first), `DOME_OUT`
default `out/dome_run` (where `sets/` goes: a *local* path, not a cloud-synced folder), `DOME_SHARD="60 120"`
(a time range, so N processes each own a third of the movie; they write the same tree
and cannot collide, because one directory is the unit), `DOME_RIG` (the face renderer,
default `fishcubeIt.py`).

Why it is built this way:

* `fishcubeIt.py` is **sourced**, never inlined or edited, so its face table, its
  state-neutral undo and the `--check` contract stay in one file. It also dodges
  VisIt's `-movie` mangler (`bin/makemovie.py`), which rewrites every literal
  `SaveWindow()` into `MovieClassSaveWindow()` in the `-scriptfile` and *only* in the
  `-scriptfile` — inline the renderer there and the framework renames your six faces
  into one sequential family, `movie0001.png … movie1440.png`.
* `family = 0`, i.e. bare `front.png`. The family counter is per face *name* and does
  not reset per directory, so numbered faces drift under resume (set 2 = `0001`, set 3
  = `0002` …) and `--suffix` then silently reads the wrong faces. The directory carries
  the time, so `fishstitch.py -i sets/0007` needs no suffix.
* a set is skipped when its `_ok` marker exists, so a 4 a.m. crash costs six renders,
  not the job.
* each set gets a `pose.txt` (viewNormal, viewUp, focus, parallelScale, viewAngle,
  zoom, pan, time). Nothing else records the camera, and the archive frames already
  lost theirs once: that is why `--fov` has to be typed by hand under `--rect`.

Then stitch and encode. The master keeps the directory's name, so the numbering lines
up on its own:

```
for s in out/dome_run/sets/*; do ./fishstitch.py -i $s -W 2048 -o out/dome_run/domes/$(basename $s).png; done
ffmpeg -framerate 10 -i out/dome_run/domes/%04d.png -c:v libx264 -pix_fmt yuv420p out/dome_run/dome.mp4
```

`--check` the first set and the last one before committing to a long capture: a camera
move through a pole can flip a seam convention mid-movie, and two checks is cheap
insurance against 1440 renders. Use `--proj equirect` for the format most planetarium
encoders want; the fisheye is the projector-facing master.

Cost is 6 renders per frame, so a 240 frame movie is 1440 renders, and the face size
dominates that (4096 faces are 4× the pixels of 2048). Preview a handful of states with
`DOME_SHARD="0 8"` at small face size before the real pass.

If the camera itself moves during the movie, pin `W` and `F` inside `fishcubeIt.py`
(the lines under *the six face cameras*). Unpinned, each master's `front` follows
wherever you happened to be looking, the masters rotate relative to each other, and
`--tilt`/`--up`/`--front` stop meaning the same thing from frame to frame — silently
fatal once you composite `--rect` layers onto them.

Not scripted, on purpose: the GUI's Make Movie dialog. `MovieAttributes` and `MakeMovie`
have no presence in the VisIt Python module, and its movie template "sequences" are
compile-time C++ classes, so `visit -movie` (which is itself a shipped python script,
`bin/makemovie.py`) or your own loop are the only batch paths. Its `-start/-end/
-framestep` sharding only applies to the `-sessionfile` path, where makemovie owns the
loop; with `-scriptfile` your script owns it and `DOME_SHARD` is the equivalent.

## Seam check

```
./fishstitch.py --suffix NNNN --check
```

Every cube edge is sampled from both sides: rays along a face border are looked
up in the neighbouring face, and the two colours compared — for a correct cube
set the difference is only resampling noise, whatever the scene contains (so it
works on a plain-colour box, no test pattern needed). A wrong assignment, roll
or flip shows up as many bad seams with a big mean:

```
seam top ->front mean|diff| = 0.5053     <- content mismatch, not antialiasing
18/24 seams above 0.02 -> CONVENTION MISMATCH (faces rotated/flipped?)
```

A good set reports `0/24` with means around 0.001 — which is what one camera at
one point gives you, and then `--band 0` (the default) is the right output: a
cross-face dissolve necessarily displaces content near the seams (it skews
straight edges), so only reach for `--band 1..2` if the six faces differ in
exposure or registration. Note the seam check samples exactly *on* each hinge,
where both faces are in bounds, so it cannot see a bad interior blend: if the
check says 0/24 but the dome shows content kinking at the seams, blame `--band`. `debug/find_rolls.py` is the brute
force version: it tries all 48 world-axis relabellings × 4^6 face rolls and
prints the best mean; ~0.1 means no rigid arrangement fits at all, i.e. the six
images were not rendered as one cube (camera not at one point, FOV ≠ 90 deg,
viewport not square, or the faces were cropped/rotated on save).

Note a seam check can never detect a global left-right mirror (a mirrored rig
still produces six continuous faces) — get handedness right by construction, or
compare against an asymmetric scene you know.

## Tests

```
./test_fishstitch.py
./test_visit_rig.py
./test_dome_movie.py
```

`test_inputs()` is the only test that reads real data: it loads the six committed faces at
256² and runs `check()` on them, then pins the three `sample30` frames to the size, the
vertical-`--fov` reading and the dome coverage the README quotes, and fails if `input/`
grows a file nobody documented. The quoted figures are only trustworthy if the files they
were measured on are the ones in the repo.

`test_dome_movie.py` runs `domeMovie.py` against a fake `visit` module whose `Source()`
honours the save-window attributes it was handed, then checks the four things that break
a long capture: shard bounds, one directory per time state, six *bare*-named faces (a
numbered family drifts under resume and `--suffix` then reads the wrong faces), the `_ok`
skip marker, and the `pose.txt` sidecar. It finishes by running the real CLI with `-o`
into a directory that does not exist, because that is what the stitch loop does on frame
1 of every movie and PIL will not create it.

`test_visit_rig.py` runs `fishcubeIt.py` against a mock VisIt twice, orbiting
between runs. It demands the second run follows the new view, that the view is
restored afterwards, and that no *other* VisIt state got clobbered (background
colour, annotation flags including nested ones, lights, save options). It also
makes every `XXXAttributes()` constructor raise, since that is a constructor and
the VisIt Python session is persistent between runs, so it silently returns an
earlier run's values — only `Get*` is a query (which is why VisIt's own generated
scripts use `Get*`). Neither fact is testable without a running VisIt, hence the
mock. Two mutations of the script are caught by it: dropping the `deepcopy` in
`force()` (nested attributes alias, so the snapshot cannot be restored) and
reading any state through a constructor.

Synthetic cube (an axis-aligned box + a directional pattern, rendered through
the stitcher's own face basis) → seam check must pass; rolled-top synthetic →
seam check must fail (proves the check is sensitive); fisheye and equirect
orientation probes → the predicted texel must appear at the predicted pixel;
`fishcubeIt.py`'s face table is extracted and checked against the stitcher's,
including a determinant test that the two are not mirrored w.r.t. each other.
`test_rect()` renders one scene through the cube path *and* the single-frame path
and demands the two agree exactly (they do, to 0.00 levels), checks a rectangular
frame against an independently written gnomonic render, insists the untouched part
of the dome is exactly `--bg`, and requires that putting `--fov` on the wrong axis
visibly breaks registration — so the flags that can be wrong are the ones tested.

## Cost

Measured on the 1-core ARM / 474 MB box, faces 1024px, `--ss 1`, `--jobs 1`
(parallelism cannot help this box, see below):

| `-W` | rays | time | peak RSS |
|------|------|------|----------|
| 512 | 0.26 Mpx | 13 s | 84 MB |
| 1024 | 1.0 Mpx | 27 s | 101 MB |
| 2048 | 4.2 Mpx | 89 s | 107 MB |
| 4096 | 16.8 Mpx | 6 min | 156 MB |

So roughly 6 s of fixed cost (decoding the six PNGs) plus ~20 s per Mpx, where
rays = `-W`² × `--ss`² (equirect is half: `-W` × `-W/2`). Memory is nearly flat
with size because the output is rendered in row bands; the uint8 face stack and
the PNG decoders dominate it. Faces are kept as uint8, and only pixels near a cube
edge are ever sampled twice. So the ceiling here is patience, not RAM: `-W 4096`
from 1024px faces is 4x interpolation, but it does complete.

### Parallel rendering, and the thread defaults

Bands are pure functions of their arguments, so they are rendered in parallel by
default: `--jobs 0` (the default) means every CPU we are allowed to use, capped at
16; pass `--jobs 1` for serial. Both produce byte-identical files - verified for
fisheye and equirect, `--ss` 1/2, `-W` 256..640, `--jobs` 1/2/4 - and
`test_fishstitch.py` re-checks it over many small bands, because a wrong row
offset is the easy mistake in this kind of code.

A parallel render deliberately uses *smaller* bands (~4 per worker) than the
memory-sized ones: a band is both the memory bound and the work unit, so at small
`-W` one memory-sized band is the whole image and `--jobs` would silently do
nothing. Workers are forked, so the read-only face stack is shared rather than
copied; all each one adds is its own interpreter and band arena.

Two thread decisions are made for you, because both are things you would otherwise
have to remember at every invocation:

* the CPU count comes from `sched_getaffinity`, not `cpu_count`, so a slurm cpuset,
  cgroup quota or `taskset` limit is respected instead of overspawning and stalling;
* `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` are pinned to 1 before numpy
  is imported. The only matmul here is `(N,3) @ (3,6)`, far too small for BLAS
  threads to repay, and N workers each with a full BLAS pool would thrash the
  machine. `setdefault` is used, so your own `OMP_NUM_THREADS=…` still wins.

This box has one CPU (`nproc`, `cpu_count` and affinity all report 1), so it cannot
demonstrate a speedup; the parallelism is for the machine you render on. The six
PNG decodes and the final encode (~6 s) are serial, and that is the floor. Note
that an early version of this README misread `cpuinfo` on this box and claimed a
2-CPU/1-CPU mismatch: there is none, all three report 1.

## License

Apache-2.0, see `LICENSE`. Copyright 2026 sacielo. Every source file carries
`SPDX-License-Identifier: Apache-2.0`; `debug/saveDome5.py` does not, because it is the
script VisIt's own save-button generates rather than ours to license.
