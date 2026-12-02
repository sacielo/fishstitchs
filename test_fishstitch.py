#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-check for fishstitch.py: build 6 faces by ray-tracing a known box with
the stitcher's own face basis, then assert --check sees clean seams, and that it
REJECTS the same cube with one face rolled 90 deg."""
import fishstitch as cs      # first, so it pins BLAS threads before numpy loads them
import numpy as np

def blank(n=256):
  """A Cams with just the face basis, no images read from disk: every test here
  renders its own faces, so the suite runs on a bare checkout (cube sets are
  inputs and are deliberately not in the repo)."""
  c = cs.Cams.__new__(cs.Cams)
  for j, attr in enumerate('FUR'):
    setattr(c, attr, np.array([cs.FACE_FUR[k][j] for k in cs.FACE_NAMES], np.float32))
  c.IM, c.n = None, n
  return c

def scene(d, box=((0.10, 0.30), (0.80, 1.00), (0.10, 0.30)), col=(0.2, 0.8, 0.3)):
  """Colour for rays from the origin: box colour inside the AABB, else a fast
  directional pattern (continuous on the sphere for ANY consistent projection,
  varying fast enough that a rotated/flipped face lights up the seam check)."""
  lo = np.array(box, float).T[0]; hi = np.array(box, float).T[1]
  tn = np.zeros(d.shape[:-1]); tf = np.ones(d.shape[:-1]) * 1e9
  with np.errstate(divide='ignore', invalid='ignore'):
    for i in range(3):
      ta = lo[i] / d[..., i]; tb = hi[i] / d[..., i]
      tn = np.maximum(tn, np.minimum(ta, tb)); tf = np.minimum(tf, np.maximum(ta, tb))
  hit = (tf >= np.maximum(tn, 0)) & (tn > 0)
  p = 6.0
  sky = np.stack([0.5 + 0.5 * np.sin(p * d[..., 0] + k) for k in (0., 2.1, 4.2)], -1)
  sky *= np.stack([0.5 + 0.5 * np.cos(p * d[..., (k + 1) % 3]) for k in range(3)], -1)
  return np.where(hit[..., None], np.array(col, np.float32), sky.astype(np.float32))

def render(cams, n=256):
  """The 6 cube faces of that scene, drawn with the stitcher's own face basis."""
  t = np.linspace(-1 + 1e-3, 1 - 1e-3, n, dtype=np.float32)
  A, B = np.meshgrid(t, t)  # A = a (right), B = b (down)
  out = []
  for i in range(6):
    d = cams.F[i] + cams.R[i] * A[..., None] + cams.U[i] * (-B[..., None])
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    out.append(scene(d.astype(np.float32)).reshape(n, n, 3))
  return np.stack(out).astype(np.float32)

def probe(cams, IM):
  """End-to-end orientation test: stitch a small synthetic fisheye and check that
  pixels land on the texels the face basis says they must (centre + 4 oclock)."""
  w = 256
  im = np.asarray(cs.stitch(cams, w, 'fisheye', 'top', 'front', 5.0, 1), np.uint8)
  n = IM.shape[1]; h = (n - 1) / 2.
  F, U, R = cs.cams_front('top', 'front')
  it = cs.FACE_NAMES.index('top')
  ft, ut, rt = cams.F[it], cams.U[it], cams.R[it]     # basis of the face at the zenith
  for (px, py) in [(128, 128), (160, 128), (96, 128), (128, 160), (128, 96)]:
    X = 2 * (px + .5) / w - 1; Y = 2 * (py + .5) / w - 1     # pixel centre, as grid() sees it
    r = float(np.hypot(X, Y)); rho = r * np.pi / 2            # polar angle from zenith
    d = (np.sin(rho) / max(r, 1e-9)) * (X * R + Y * F) + np.cos(rho) * U
    f = float(d @ ft)
    a = float(d @ rt) / f; b = -float(d @ ut) / f             # texel that pixel must show
    want = cs.bilinear(IM, np.array([it]), np.array([a * h + h]), np.array([b * h + h]))[0]
    got = im[py, px].astype(np.float32) / 255.
    assert np.abs(got - want).max() * 255 <= 1.5, f'fisheye pixel {(px, py)} off: {got} vs {want}'
  print('fisheye orientation OK (centre + 4 clock positions map to the predicted texels)')

def probe_eq(cams, IM):
  """Same idea for the equirect master: zenith row must be the top face centre,
  and the horizon row must run front/right/back/left in that order, so a
  mirrored or rotated azimuth shows up immediately."""
  w = 256
  im = np.asarray(cs.stitch(cams, w, 'equirect', 'top', 'front', 5.0, 1), np.uint8)
  n = IM.shape[1]; h = (n - 1) / 2.; rows = im.shape[0]
  F, U, R = cs.cams_front('top', 'front')
  F, U, R = F.astype(np.float64), U.astype(np.float64), R.astype(np.float64)
  for (px, py, name) in [(128, 0, 'top'), (128, 127, 'front'), (191, 127, 'right'),
                         (128, 127, 'front'), (65, 127, 'left'), (0, 127, 'back')]:
    el = (1 - (py + .5) / rows) * np.pi / 2      # spec: row 0 = zenith, last row = horizon
    az = ((px + .5) / w * 2 - 1) * np.pi         # spec: full 2pi azimuth across the width
    d = np.sin(az) * np.cos(el) * R + np.cos(az) * np.cos(el) * F + np.sin(el) * U
    it = cs.FACE_NAMES.index(name)
    ft, ut, rt = cams.F[it].astype(np.float64), cams.U[it].astype(np.float64), cams.R[it].astype(np.float64)
    f = d @ ft
    assert f > 0.99, f'{name} not the nearest face at pixel {(px, py)} (f={f:.3f})'
    a = d @ rt / f; b = -d @ ut / f
    want = cs.bilinear(IM, np.array([it]), np.array([a * h + h]), np.array([b * h + h]))[0]
    got = im[py, px].astype(np.float32) / 255.
    assert np.abs(got - want).max() * 255 <= 1.5, f'equirect pixel {(px, py)} off: {got} vs {want}'
  print('equirect orientation OK (zenith = top, horizon runs front/right/back/left)')

def test_generator():
  """fishcubeIt.py's (look, up) table must match the stitcher's face basis, for any
  choice of scene axes, and must not be mirrored."""
  import os
  p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fishcubeIt.py')
  if not os.path.exists(p): print('no fishcubeIt.py here, skipping generator check'); return
  L = open(p).read().splitlines(); body = '\n'.join(L[L.index('# TABLE BEGIN') + 1:L.index('# TABLE END')])
  ns = {'np': np}; exec(compile(body, 'fishcubeIt.table', 'exec'), ns)
  for W, F in [((0, 1, 0.), (0, 0, 1.)), ((0, 0, 1.), (1, 0, 0.))]:
    W, F = np.array(W), np.array(F)
    E = np.stack([W, F, np.cross(F, W)], 1)                                 # generator axes: up, look, right
    P = np.stack([cs.FACE_FUR['top'][0], cs.FACE_FUR['front'][0], cs.FACE_FUR['front'][2]], 1)
    M = P @ np.linalg.inv(E)
    assert abs(np.linalg.det(M) - 1) < 1e-9, 'generator layout is mirrored w.r.t. the stitcher (det should be +1)'
    for name, look, up in ns['faces_for'](W, F):
      i = cs.FACE_NAMES.index(name)
      assert np.abs(M @ look - cs.FACE_FUR[name][0]).max() < 1e-9, f'{name} looks the wrong way'
      assert np.abs(M @ up - cs.FACE_FUR[name][1]).max() < 1e-9, f'{name} is rolled wrongly'
  print('generator fishcubeIt.py table matches the stitcher basis (and is not mirrored)')

def test_cpus():
  """Auto --jobs must count the CPUs we are allowed to use, not the CPUs the box
  has (slurm/cgroup/taskset), and still work where sched_getaffinity does not exist."""
  real = getattr(cs.os, 'sched_getaffinity', None)
  try:
    if real:                                        # fake a 3-CPU cgroup allowance
      cs.os.sched_getaffinity = lambda fd: {0, 1, 2}
      assert cs.cpus() == 3, 'cpus() ignored sched_getaffinity, so a CPU quota would be overrun'
    if hasattr(cs.os, 'sched_getaffinity'): del cs.os.sched_getaffinity
    assert cs.cpus() >= 1, 'cpus() must fall back to cpu_count where sched_getaffinity is absent'
  finally:
    if real: cs.os.sched_getaffinity = real

def test_parallel(c):
  """--jobs must not change one pixel: bands have to be genuinely independent."""
  import os
  cs.BAND_PX = 12000                                  # small bands, so the pool path runs cheaply
  a = np.asarray(cs.stitch(c, 256, 'fisheye', 'top', 'front', 0.0, 1), np.uint8)
  b = np.asarray(cs.stitch(c, 256, 'fisheye', 'top', 'front', 0.0, 1, jobs=0), np.uint8)
  cs.BAND_PX = 300000
  assert 256 * 256 // 12000 > 3, 'test too small to exercise the pool'
  assert (a == b).all(), '--jobs changed the image: bands are not independent (row offsets?)'
  print(f'parallel == serial over {len(range(0, 256, max(1, 12000 // 256)))} bands, {os.cpu_count()} core(s)')

def test_tilt():
  """A dome tilted t degrees off vertical needs its master tilted the same way: --tilt t
  tips the image's centre axis AWAY from --front, i.e. toward the face drawn at the top
  edge, so the horizon there drops inward by exactly t and the zenith moves by t the other
  way. Measured in pixels, because fisheye radius is linear in polar angle."""
  c = blank(256)
  IM = np.full((6, 256, 256, 3), 4, np.uint8)
  ib, it = cs.FACE_NAMES.index('back'), cs.FACE_NAMES.index('top')
  IM[ib, 126:131, 126:131] = (0, 255, 0)      # back face centre = the horizon at the top edge
  IM[it, 126:131, 126:131] = (255, 0, 0)      # top face centre = the zenith
  c.IM, c.n = IM, 256
  W, rad = 256, 128.0
  def spot(im, red):                          # the marker is the only saturated pixel of its kind
    m = im[..., 0] > 150 if red else im[..., 1] > 150
    m &= (im[..., 1] < 60) if red else (im[..., 0] < 60)
    return None if m.sum() == 0 else (ys := np.nonzero(m)[0].mean(), np.nonzero(m)[1].mean(), m.sum())
  for tilt in (0., 30., -30.):
    im = np.asarray(cs.stitch(c, W, 'fisheye', 'top', 'front', 0.0, 1, tilt=tilt), np.uint8)
    horizon, zenith = spot(im, red=False), spot(im, red=True)
    r_h = rad * (90 - tilt) / 90              # the top-edge horizon is t closer to the pole
    r_z = rad * abs(tilt) / 90                # the zenith sits t off the tilted pole
    want_h = (W / 2 - r_h, W / 2)
    want_z = (W / 2 + rad * tilt / 90, W / 2)      # the zenith drops by tilt, toward --front
    print('  tilt %+5.1f: top horizon %s (want row %.1f), zenith %s (want row %.1f)' % (
      tilt, 'gone' if horizon is None else 'row %5.1f col %5.1f' % horizon[:2], want_h[0],
      'none' if zenith is None else 'row %5.1f col %5.1f' % zenith[:2], want_z[0]))
    if r_h > rad * 1.02:
      assert horizon is None, 'tilting away should push that horizon past the rim, not keep it'
    else:
      assert horizon and abs(horizon[0] - want_h[0]) < 3 and abs(horizon[1] - want_h[1]) < 3, \
        '--tilt did not lower the top horizon by exactly tilt (or shifted it sideways)'
    assert zenith and abs(zenith[0] - want_z[0]) < 3 and abs(zenith[1] - W / 2) < 3, \
      'the zenith must move by tilt, the other way, and stay on the centre column'
  print('tilt OK (top horizon drops by exactly --tilt, zenith rises by the same, no sideways shift)')

def test_layout():
  """Pin where each face ends up in the output, in pixels, because the layout is the
  one thing every user must get right and no seam check can see it. The fisheye is a
  first-person up-looking view: --up at the centre, --front at the BOTTOM edge, its
  opposite at the top, and right on the right (proper handedness, not a mirror).
  Faces get pure hues, since an exact pure hue can only come from one face -- a
  bilinear mix of two never fakes one."""
  c = blank(256)
  HUE = {'top': (255,0,0), 'bottom': (0,255,0), 'front': (0,0,255),
         'back': (255,255,0), 'left': (0,255,255), 'right': (255,0,255)}
  IM = np.full((6, 256, 256, 3), 4, np.uint8)
  for name, hue in HUE.items(): IM[cs.FACE_NAMES.index(name), 118:139, 118:139] = hue
  c.IM, c.n = IM, 256
  def where(im, hue):                        # mean pixel of the exact-hue blob
    m = np.all(im == np.array(hue, np.uint8), axis=-1)
    return None if m.sum() == 0 else (np.nonzero(m)[0].mean(), np.nonzero(m)[1].mean())
  im = np.asarray(cs.stitch(c, 256, 'fisheye', 'top', 'front', 0.0, 1), np.uint8)
  want = {'front': (255, 128), 'back': (0, 128), 'right': (128, 255), 'left': (128, 0),
          'top': (128, 128)}                 # --front at the bottom, opposite at the top
  for name, (wr, wc) in want.items():
    got = where(im, HUE[name])
    assert got and abs(got[0] - wr) < 4 and abs(got[1] - wc) < 4, \
      f'fisheye: {name} at {got}, expected ({wr},{wc}) -- layout changed?'
  assert where(im, HUE['bottom']) is None, 'the face opposite --up must not be sampled by a 2pi dome'
  eq = np.asarray(cs.stitch(c, 256, 'equirect', 'top', 'front', 0.0, 1), np.uint8)
  rows = {n: where(eq, h) for n, h in HUE.items()}
  assert rows['top'] and rows['top'][0] < 6, f'equirect row 0 must be the zenith, top at {rows["top"]}'
  assert rows['front'] and abs(rows['front'][1] - 128) < 4, f'equirect centre column must be --front'
  assert rows['front'][0] > eq.shape[0] - 12, 'the horizon (--front centre) must sit at the last row'
  assert rows['right'] and abs(rows['right'][1] - 192) < 4, 'azimuth must run front/right/back/left'
  assert rows['left'] and abs(rows['left'][1] - 64) < 4, 'azimuth must run front/right/back/left'
  m = np.all(eq == np.array(HUE['back'], np.uint8), axis=-1)   # --front's opposite straddles the wrap
  assert m.any() and np.nonzero(m)[1].min() < 8 and np.nonzero(m)[1].max() > eq.shape[1] - 8, \
    "--front's opposite must sit at the azimuth seam, split across both edges"
  print('layout OK (fisheye: --up centre, --front bottom edge, right right; equirect as documented)')

def pytest_approx(x, tol=3.0):
  class Near:
    def __eq__(self, o): return abs(o - x) <= tol
  return Near()

def test_rect():
  """--rect reprojects one ordinary rectangular VisIt frame -- the shape of millions of
  past images -- into the dome. The synthetic cube's front face IS a 90 deg square
  rectilinear view of the same scene, so the same rays run through both paths and must
  agree wherever the patch reaches. Everything else must be exactly --bg: a 30 deg frame
  saw ~4% of the sphere and no code recovers the other 96%, so faking it is the bug."""
  W = 256
  def rect(arr, fov, fov_on='height', look=(0., 0.), roll=0., up='top', front='front'):
    r = cs.Rect(arr, fov, fov_on, look, roll, up, front)      # Rect takes an array as well as a file
    return np.asarray(cs.stitch(None, W, 'fisheye', up, front, 0.0, 1, rect=r), np.uint8), r
  def disc(im, rmax):
    ys, xs = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    return np.hypot(ys - im.shape[0] / 2 + .5, xs - im.shape[1] / 2 + .5) < rmax * im.shape[0] / 2
  def diff(a, b, m):
    return float(np.abs(a[..., 0].astype(int) - b[..., 0].astype(int))[m].mean())

  def gnomonic(w, h, look, up, hx, hy):
    """An INDEPENDENT rectilinear render of the same scene (a rectilinear frame is
    exactly x = tan, y = tan), so this checks sample_rect rather than agreeing with it."""
    L = look / np.linalg.norm(look); Uv = up - (up @ L) * L; Uv = Uv / np.linalg.norm(Uv)
    Rv = np.cross(L, Uv)
    x = (2 * (np.arange(w) + .5) / w - 1) * hx; y = (2 * (np.arange(h) + .5) / h - 1) * hy
    d = L + Rv * x[None, :, None] + Uv * (-y)[:, None, None]
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    return (scene(d.astype(np.float32)) * 255 + .5).astype(np.uint8)

  # Aim the patch at the zenith, where the top face photo IS a 90 deg rectilinear view of
  # the same scene, and compare against the cube path in a 38 deg disc -- inside the patch
  # and inside the top face's 45 deg of dominance. Note --look 0,90, not 180,90: a camera
  # pitched up from az 0 ends with its image-up pointing at -az, which is the el=+-90
  # gotcha -- here the top photo's own up is the back normal, so az 0 is the match.
  top = cs.FACE_NAMES.index('top'); F, U = cs.FACE_FUR['top'][0], cs.FACE_FUR['top'][1]
  ref = np.asarray(cs.stitch(c, W, 'fisheye', 'top', 'front', 0.0, 1), np.uint8)
  pat, r90 = rect(c.IM[top], 90., look=(0., 90.))
  d38 = disc(pat, 0.42)
  print(f'  90 deg frame, patch path vs cube path: mean |diff| {diff(pat, ref, d38):.2f} levels over {d38.sum()} px')
  assert diff(pat, ref, d38) < 3, 'the two paths are not the same gnomonic map'
  assert abs(r90.frag - 1 / 3) < 1e-3, f'a 90x90 deg frame is a third of 2pi, said {r90.frag:.4f}'
  bg = int(round(255 * .75))
  ring = (~disc(pat, 0.63)) & disc(pat, 0.99)             # inside the circle, outside the patch
  assert (pat[ring] == bg).all(), 'pixels the patch does not see must be exactly --bg, never smeared'
  p180, _ = rect(c.IM[top], 90., look=(0., 90.), roll=180.)
  assert diff(p180, pat[::-1, ::-1], d38) < 3, 'roll 180 is not a half turn about the look axis'

  # Alpha, for compositing under/over other showcase elements. "Has an alpha channel" is
  # not the property; WHICH pixels are transparent is, so compare the exact pixel set the
  # sampler selected, and keep the corners opaque --bg so the master still reads as a dome.
  r90b = cs.Rect(c.IM[top], 90., 'short', (0., 90.))
  a4 = np.asarray(cs.stitch(None, W, 'fisheye', 'top', 'front', 0.0, 1, rect=r90b, alpha=True), np.uint8)
  al = a4[..., 3]
  ys, xs = np.mgrid[0:W, 0:W]
  inc = np.hypot(ys - W / 2 + .5, xs - W / 2 + .5) < W / 2
  d, ok = cs.grid(W, (2 * (np.arange(W) + .5) / W - 1).astype(np.float32), 'fisheye', 'top', 'front')
  o = np.flatnonzero(ok); _, sel = cs.sample_rect(d[o], r90b)
  want = np.zeros(W * W, bool); want[o[sel]] = True; want = want.reshape(W, W) | ~inc.reshape(W, W)
  assert (al == 255).reshape(W, W).__eq__(want).all(), 'alpha must be opaque exactly where the frame reaches, plus the corners'
  assert (al[~inc] == 255).all() and (a4[~inc][:, :3] == bg).all(), 'outside the circle: opaque --bg as always'
  assert (a4[inc & (al == 0)][:, :3] == bg).all(), 'keep --bg under alpha 0, so a flatten still looks like the old master'
  assert ((al % 255) == 0).all(), 'at ss 1 alpha is 0 or 255, never a half-transparent seam'
  seen = np.nonzero((al == 255) & inc)
  assert abs(seen[0].mean() - W / 2) < 2 and abs(seen[1].mean() - W / 2) < 2, \
    'at tilt 0 a lone frame belongs at the image centre, under the --up direction'
  # The tilt then has to SHOW. The frame's pose is world referenced, so a 30 deg master
  # draws it 30 deg off the image centre toward --front; an equidistant fisheye puts 30 deg
  # at W/6 px. Measured differentially against the tilt 0 render, so the patch's own slight
  # projection asymmetry cancels. This is the assertion that would have caught the frame
  # being built in the tilted basis, which pinned it to the centre and made --tilt a no-op.
  a4t = np.asarray(cs.stitch(None, W, 'fisheye', 'top', 'front', 0.0, 1, tilt=30.,
    rect=cs.Rect(c.IM[top], 90., 'short', (0., 90.)), alpha=True), np.uint8)
  st = np.nonzero((a4t[..., 3] == 255) & inc)
  moved = st[0].mean() - seen[0].mean()
  assert abs(moved - W / 6) < 2, f'--tilt 30 moved the frame {moved:.1f} px down, expected {W / 6:.1f} (30 deg)'
  assert abs(st[1].mean() - seen[1].mean()) < 2, 'tilt tips in the --front plane, so no sideways slide'
  print(f'rect tilt OK (--tilt 30 moves a lone frame {moved:.1f} px off centre, expected {W / 6:.1f})')
  print('rect alpha OK (transparent exactly where the frame does not reach; corners stay opaque --bg)')

  wide = gnomonic(256, 128, np.array(F, float), np.array(U, float), 2 * np.tan(np.radians(15)), np.tan(np.radians(15)))
  d15 = disc(pat, 0.15)
  got, _ = rect(wide, 30., 'short', look=(0., 90.))
  wrong, _ = rect(wide, 30., 'width', look=(0., 90.))
  print(f'  2:1 frame at 30 deg: mean |diff| {diff(got, ref, d15):.2f} levels when the FOV is '
        f'put on the short side, {diff(wrong, ref, d15):.2f} when it is put on the width')
  assert diff(got, ref, d15) < 3, 'rectangular frame + FOV-on-short does not land on the scene'
  assert diff(wrong, ref, d15) > 10, '--fov-on is not actually changing the geometry'
  # The default is 'height' because VisIt's viewAngle is the VERTICAL angle (VTK's
  # UseHorizontalViewAngle defaults to 0 and VisIt never sets it). For this landscape
  # frame that is the same span as 'short', so it must fit just as well.
  rd = cs.Rect(wide, 30., look=(0., 90.))                       # the tool's own default
  assert abs(rd.fov_v - 30.) < 0.02, f'the default spans {rd.fov_v:.2f} deg vertically, not 30'
  dflt = np.asarray(cs.stitch(None, W, 'fisheye', 'top', 'front', 0.0, 1, rect=rd), np.uint8)
  assert diff(dflt, ref, d15) < 3, 'default --fov-on does not reproduce the vertical fit'
  print(f'  default --fov-on OK: 30 deg is the vertical span, {rd.fov_h:.1f} deg across the width')
  print('rect mode OK (one rectangular frame lands exactly where the cube path puts the same rays)')

def test_inputs():
  """The committed files in input/ are real VisIt output, so they pin what no synthetic
  face can: the on-disk layout the CLI actually reads, that a real set passes the seam
  test with the shipped defaults, and the exact numbers the README quotes for --rect.
  Also refuses to pass if input/ grows an undocumented file, so a swapped or resaved
  sample cannot quietly move the quoted figures."""
  import os, subprocess
  here = os.path.dirname(os.path.abspath(__file__)); d = os.path.join(here, 'input')
  if not os.path.exists(os.path.join(d, 'front0001.png')): print('no committed faces, skipping'); return
  c = cs.Cams(d, '', '0001', 'png', 256)
  res = cs.check(c); worst = max(e for e, _, _ in res)
  bad = [(round(e, 4), a, b) for e, a, b in res if e > 0.02]
  print(f'  committed faces: {len(res) - len(bad)}/{len(res)} seams under 0.02, worst {worst:.4f}')
  assert not bad, f'the committed faces fail the seam check: {bad[:3]}'
  tracked = subprocess.run(['git', 'ls-files', 'input'], capture_output=True, text=True).stdout.split()
  if not tracked: print('  tracked-file guard skipped: not a git checkout'); return
  allow = {f'input/{f}0001.png' for f in cs.FACE_NAMES} | {
    'input/sample30_0001.png', 'input/sample30_0002.jpg', 'input/sample30_0003.png'}
  extra = [t for t in tracked if t not in allow]
  assert not extra, f'committed input images nobody documented: {extra}'
  print(f'  committed inputs are the {len(tracked)} expected files, nothing else')

  # The three 30 deg frames are what the README quotes for --rect, so pin the numbers it
  # repeats: their size, that --fov 30 means 30 deg VERTICALLY by default, and the share
  # of the 2pi dome each one covers. If a frame is ever swapped or resaved, this moves.
  from PIL import Image
  for name, w, h, want in [('sample30_0001.png', 1024, 942, 4.6), ('sample30_0002.jpg', 1024, 957, 4.5),
                           ('sample30_0003.png', 1024, 957, 4.5)]:
    p = os.path.join(d, name)
    if not os.path.exists(p): continue
    r = cs.Rect(np.asarray(Image.open(p).convert('RGB')), 30.)      # the tool's own defaults
    assert (r.W, r.H) == (w, h), f'{name} is {r.W}x{r.H}, the README quotes {w}x{h}'
    assert abs(r.fov_v - 30.) < 0.05, f'{name}: --fov 30 spans {r.fov_v:.2f} deg vertically'
    assert r.fov_h > 30.5, f'{name}: a landscape frame must open wider across the width'
    assert abs(100 * r.frag - want) < 0.15, f'{name} covers {100 * r.frag:.2f}% of the dome, README says {want}%'
    print(f'  {name} {r.W}x{r.H}: 30 deg vertical = {r.fov_h:.1f} deg across, {100 * r.frag:.2f}% of 2pi')

def test_physical():
  """End-to-end orientation check in a real right-handed world (x=E, y=N, z=Up), with
  the six photos built by hand the way any camera makes them (right = look x up), and
  no reference to the stitcher's own table. Demands each marker sits at the pixel the
  first-person up-looking layout implies, and that the mirrored/rotated alternatives
  are dark -- a check that fails if the rig, the table or the grid is mirrored."""
  x, y, z = np.eye(3)
  cams_phys = {   # name: (look, up); each face is an ordinary unmirrored photo
    'front': (y, z), 'right': (x, z), 'back': (-y, z), 'left': (-x, z),
    'top': (z, -y), 'bottom': (-z, y)}
  def place(az, el):                                             # az from north, clockwise to east
    az, el = np.radians((az, el))
    return np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], np.float32)
  markers = {'NE 45 up': place(45, 45), 'NNE 70 up': place(22.5, 70)}   # neither mirrors the other
  n = 256; g = np.linspace(-1 + 1e-3, 1 - 1e-3, n, dtype=np.float32); A, B = np.meshgrid(g, g)
  IM = []
  for name in cs.FACE_NAMES:
    look, up = np.array(cams_phys[name], np.float32)[0], np.array(cams_phys[name], np.float32)[1]
    d = look + np.cross(look, up) * A[..., None] + up * (-B[..., None])
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)
    img = np.full(d.shape[:2], 4 / 255, np.float32)               # dark sky, ~6 deg marker blob
    for m in markers.values():
      img = np.maximum(img, np.clip(1 - (1 - d @ m) / (1 - np.cos(np.radians(6))), 0, 1))
    IM.append((np.clip(img, 0, 1) * 255).reshape(n, n, 1).repeat(3, 2).astype(np.uint8))
  c = blank(n); c.IM = np.ascontiguousarray(np.stack(IM))
  W = 256
  lum = np.asarray(cs.stitch(c, W, 'fisheye', 'top', 'front', 0.0, 1), float).reshape(W, W, 3).max(2)
  assert lum.max() > 200, 'no marker survived the stitch at all'
  for label, m in markers.items():
    az, el = np.arctan2(m[0], m[1]), np.arcsin(m[2])              # az from north, clockwise to east
    r = (90 - np.degrees(el)) / 90                                # equidistant: radius ~ polar angle
    X, Y = np.sin(az) * r, np.cos(az) * r                         # north DOWN, east right (up-looking)
    px, py = int((X + 1) / 2 * W), int((Y + 1) / 2 * W)
    near = lum[py - 6:py + 7, px - 6:px + 7].max()
    alt = max(lum[W - 1 - py - 6:W - py + 6, px - 6:px + 7].max(),      # north/south flipped
              lum[py - 6:py + 7, W - 1 - px - 6:W - px + 7].max())      # east/west flipped
    print(f'  {label:11s} -> row {py:3d} col {px:3d} bright {near:5.0f}  (flipped candidates {alt:5.0f})')
    assert near > 200, f'{label}: marker missing at the predicted pixel'
    assert alt < 100, f'{label}: marker also appears at a flipped position -> mirrored/rotated'
  print('physical orientation OK (first-person fisheye: north at the bottom, east right, no mirror)')

if __name__ == '__main__':
  c = blank()
  IM = (render(c) * 255 + .5).astype(np.uint8)  # faces are uint8, like the real ones
  assert abs(scene(np.array([[[0.2, 0.9, 0.2]]], np.float32))[0, 0, 0] - 0.2) < 1e-6, 'box check'
  c.IM, c.n = IM, IM.shape[1]
  print('synthetic cube, faces as rendered:')
  res = cs.check(c)
  assert max(e for e, _, _ in res) < 0.02, 'stitcher machinery is broken: clean cube flagged'
  probe(c, IM)
  probe_eq(c, IM)
  test_generator()
  test_inputs()
  test_cpus()
  test_parallel(c)
  test_tilt()
  test_layout()
  test_rect()
  test_physical()
  c.IM = np.stack([np.rot90(IM[0])] + list(IM[1:]))
  print('same cube, top face rolled 90 deg:')
  res = cs.check(c)
  assert max(e for e, _, _ in res) > 0.02, 'check() cannot see a rolled face'
  print('OK: machinery sound, check() sensitive to face orientation')
