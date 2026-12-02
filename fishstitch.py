#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cube-stitch: 6 planar cube faces -> 2pi dome master (fisheye or equirect).

Convention: the six images are ordinary UNMIRRORED camera views of the six
directions, laid out as a cube map. Each face is a camera with forward (look)
F, up U and right R = cross(F,U) below; the texel at (a,b) in [-1,1] (a right,
b down) shows direction normalize(F + a*R - b*U). Adjacent faces then join:
front's right edge = right's left edge, top's bottom edge = front's top edge.
Whatever axes your renderer used is irrelevant, the world axes below are
simply defined by the face names; only the mutual arrangement matters, so the
safe way to generate the six views is one camera at a fixed point: yaw it 0/90/
180/270 deg (up = scene up) for front/right/back/left, then pitch it +90/-90
deg for top/bottom. Zenith of the dome = --up face (default top), azimuth
centre = --front face; in the fisheye the image centre is the zenith and the
circle edge the horizon, in the equirect row 0 is the zenith, the last row the
horizon, width = 2pi. The 2pi patch is the hemisphere around --up, so aim --up
wherever the content is (--up bottom is perfectly fine, it just leaves the
opposite face unused). Pixels with no direction, i.e. the fisheye corners
outside the circle, get --bg grey, 75% by default. If the result comes out
left-right swapped, pass --mirror; if one face is spun, pass --roll name=deg.
Row bands are independent, so they are rendered in parallel by default (--jobs,
0 = every CPU we are allowed to use); the result is byte-identical to serial.
BLAS threads are pinned to 1, since our matmuls are 3-wide and workers would each
want a pool. Only time is parallelised, never the seam check.

  ./fishstitch.py --suffix 0001 --check                     # report first
  ./fishstitch.py --suffix 0001 --up bottom -o dome.png     # fisheye 2pi master
  ./fishstitch.py --suffix 0001 --up bottom --proj equirect -o dome_eq.png
"""
import argparse, os, sys

# Our matmuls are (N,3)@(3,6): far too small for BLAS threads to pay for themselves,
# and --jobs would otherwise multiply one BLAS pool per worker. Set before numpy
# imports BLAS, and inherited by forked workers. setdefault keeps the user's choice.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
  os.environ.setdefault(_v, '1')

import numpy as np
from PIL import Image

def cpus():
  """CPUs we may actually use, not CPUs the box has: a slurm cpuset, cgroup quota or
  taskset can all allow fewer than cpu_count() reports, and overspawning just stalls."""
  try: return len(os.sched_getaffinity(0))
  except (AttributeError, OSError): return os.cpu_count() or 1   # macOS, Windows

FACE_NAMES = ['top', 'bottom', 'front', 'back', 'left', 'right']
BAND_PX = 300000     # output pixels per row band: bounds peak memory, and is the work unit for --jobs
OPP = np.array([1, 0, 3, 2, 5, 4])  # opposite face of each entry above
FACE_FUR = {  # face: (look, up, right=cross(look,up)); axes are defined by the names
  'right':  ((-1, 0, 0), (0, 1, 0), (0, 0, -1)), 'left':   ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
  'top':    ((0, 1, 0), (0, 0, -1), (-1, 0, 0)), 'bottom': ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
  'front':  ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), 'back':   ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
}

class Cams:
  def __init__(self, indir, prefix, suffix, ext, size, roll=''):
    rolls = dict(p.split('=') for p in roll.split(',') if p)
    IM, F, U, R = [], [], [], []
    for name in FACE_NAMES:
      p = os.path.join(indir, f'{prefix}{name}{suffix}.{ext}')
      if not os.path.exists(p): sys.exit(f'missing face image: {p}')
      im = Image.open(p).convert('RGB')
      if size and im.size != (size, size): im = im.resize((size, size), Image.LANCZOS)
      if im.size[0] != im.size[1]: sys.exit(f'face image not square: {p}')
      if IM and im.size != IM[0].shape[:2][::-1]:
        sys.exit(f'faces differ in size ({IM[0].shape[0]} and {im.size[0]}); pass --size N to resample them to a common N')
      IM.append(np.asarray(im))          # kept as uint8: 4x smaller gather set
      k = int(-(int(rolls.get(name, 0)) // 90)) % 4  # --roll NAME=deg, clockwise
      if k: IM[-1] = np.rot90(IM[-1], k)
      f, u, r = FACE_FUR[name]
      F.append(f); U.append(u); R.append(r)
    self.IM, self.n = np.ascontiguousarray(np.stack(IM)), IM[0].shape[0]  # (6,n,n,3) uint8
    self.F, self.U, self.R = np.array(F, np.float32), np.array(U, np.float32), np.array(R, np.float32)

class Rect:
  """One ordinary rectangular VisIt render (any aspect, any FOV, any pose) as a dome
  patch. Millions of past frames are exactly this, so they become usable: the map
  below is the gnomonic one project() already uses, with a real FOV, an arbitrary
  centre and a rectangular frame. It cannot invent the ~96% of the sphere a 30 deg
  frame never saw -- it fills a patch and leaves the rest transparent (--opaque: --bg).
  --look is a world direction, so a tilted master draws the frame off its own centre."""
  def __init__(self, src, fov, fov_on='height', look=(0., 0.), roll=0.,
               up='top', front='front', mirror=False):
    if isinstance(src, np.ndarray): im = Image.fromarray(np.ascontiguousarray(src)).convert('RGB')
    else:
      if not os.path.exists(src): sys.exit(f'missing image: {src}')
      im = Image.open(src).convert('RGB')
    self.W, self.H = im.size
    if min(im.size) < 8: sys.exit(f'rect image is {im.size}, too small to reproject')
    self.IM = np.ascontiguousarray(np.asarray(im)[None])          # (1,H,W,3) uint8
    th = np.tan(np.float32(np.radians(fov / 2.)))                 # half-angle tangent
    k = max(self.W, self.H) / min(self.W, self.H)                 # aspect, long over short
    # Default is 'height' because VisIt's viewAngle IS the vertical angle: vtkCamera's
    # UseHorizontalViewAngle defaults to 0 and VisIt never sets it (checked in 3.5.0 and
    # VTK 9.3). 'short' is the same answer for a landscape frame and wrong for a portrait
    # one, which is why it is only for a frame whose provenance you do not know.
    if fov_on == 'short': hx, hy = (th, th * k) if self.W <= self.H else (th * k, th)
    elif fov_on == 'width': hx, hy = th, th * self.H / self.W      # the other side follows the
    else: hx, hy = th * self.W / self.H, th                         # aspect (rectilinear: tan ratio = pixel ratio)
    self.hx, self.hy = np.float32(hx), np.float32(hy)
    self.fov_h = float(2 * np.degrees(np.arctan(hx)))           # the frame's real angular
    self.fov_v = float(2 * np.degrees(np.arctan(hy)))           # size, after --fov-on decided
    # The frame's pose is WORLD referenced: --look az,el is measured from the --up and
    # --front faces, with no tilt in it. Tilt belongs to the master (grid()), which is
    # what tips the content. Folding tilt in here instead would nail the frame to the
    # tilted pole, so it would sit at the image centre whatever the tilt and the tilt
    # would visibly do nothing -- the frame has to move off centre by exactly --tilt.
    F, U, R = cams_front(up, front)
    if mirror: R = -R                                             # it mirrors where --look points too
    az, el = np.radians(np.float32(look))
    h = np.cos(az) * F + np.sin(az) * R                            # the horizontal it is aimed along
    self.L = (np.cos(el) * h + np.sin(el) * U).astype(np.float32)
    u0 = np.cos(el) * U - np.sin(el) * h                           # no-roll up = a pure yaw/pitch rig,
    r0 = np.cross(self.L, u0)                                      # well defined at el = +-90 too
    c, sn = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    self.U, self.R = (c * u0 + sn * r0).astype(np.float32), (c * r0 - sn * u0).astype(np.float32)
    a, b = np.arctan(self.hx), np.arctan(self.hy)                 # solid angle of a rectangular
    self.frag = float(4 * np.arcsin(np.sin(a) * np.sin(b)) / (2 * np.pi))   # pyramid / 2pi

def sample_rect(d, p):
  """Unit dirs (N,3) -> rgb (N,3) and the indices this patch actually sees. Gnomonic:
  texel offset = (d.R)/(d.L) scaled by the frame's half-width tangent, i.e. project()
  with a FOV that is not 90 deg. Rays behind the camera or outside the frame get
  nothing, which is the honest answer, not a clamp."""
  t = d @ p.L
  vis = np.flatnonzero(t > 1e-6)
  v = np.zeros((len(d), 3), np.float32)
  if not len(vis): return v, vis
  s = d[vis]; tt = t[vis]
  u = ((s @ p.R) / tt / p.hx + 1) * .5 * (p.W - 1)
  w = (-(s @ p.U) / tt / p.hy + 1) * .5 * (p.H - 1)
  keep = (u >= 0) & (u <= p.W - 1) & (w >= 0) & (w <= p.H - 1)
  sel = vis[keep]
  if len(sel):
    uu = np.clip(u[keep], 0, p.W - 1.001); vv = np.clip(w[keep], 0, p.H - 1.001)
    x0 = uu.astype(np.intp); y0 = vv.astype(np.intp); f = p.IM.reshape(-1, 3)
    wx = (uu - x0)[..., None]; wy = (vv - y0)[..., None]
    top = f[y0 * p.W + x0] * (1 - wx) + f[y0 * p.W + x0 + 1] * wx
    bot = f[(y0 + 1) * p.W + x0] * (1 - wx) + f[(y0 + 1) * p.W + x0 + 1] * wx
    v[sel] = ((top * (1 - wy) + bot * wy) * (1 / 255.)).astype(np.float32)
  return v, sel

def project(d, cams, k=0):
  """Unit dirs (N,3) -> (face, a, b, cos). k=0 nearest face; k=1 nearest face on
  a different axis. Ranking must be on the SIGNED dot product: the two faces of
  one axis tie in |dot|, only the sign says which one owns the ray."""
  df = d @ cams.F.T
  ar = np.arange(len(d))
  if k == 1:
    i0 = np.argmax(df, 1)
    df[ar, i0] = -2.; df[ar, OPP[i0]] = -2.
  fi = np.argmax(df, 1)
  f = df[ar, fi]
  a = (d * cams.R[fi]).sum(1) / f          # same as (d @ R.T)[ar, fi] / f, but
  b = -(d * cams.U[fi]).sum(1) / f         # 6 flops/ray instead of a full matmul
  return fi, a, b, f

def bilinear(IM, fi, x, y):
  """Bilinear sample of (6,n,n,3) uint8 faces at per-ray face index + texel
  coords -> float32 rgb in [0,1]. Weights are float, texels stay 8 bit."""
  n = IM.shape[1]
  np.clip(x, 0, n - 1.001, out=x); np.clip(y, 0, n - 1.001, out=y)
  x0 = np.floor(x).astype(np.intp); y0 = np.floor(y).astype(np.intp)
  k = ((fi * n + y0) * n + x0).astype(np.int32)   # flat texel index, IM contiguous
  f = IM.reshape(-1, 3)
  wx = (x - x0)[..., None]; wy = (y - y0)[..., None]
  t = f[k] * (1 - wx) + f[k + 1] * wx
  bm = f[k + n] * (1 - wx) + f[k + n + 1] * wx
  return ((t * (1 - wy) + bm * wy) * (1 / 255.)).astype(np.float32)

def sample(d, cams, band=5.0):
  """Unit dirs (N,3) -> rgb (N,3). Inside a --band wide band around each cube edge the
  ray is sampled twice, once per face, each sample pulled toward that face's own
  normal so both stay inside their patch, then cross-faded. (Sampling the
  neighbour at the raw ray puts its texel outside its own patch -- it is the
  primary's ray, not the neighbour's -- and the clamp there smeared each border
  row into the seam, which reads as content kinking off at 90 deg.) Only rays in
  the band get the second sample, which is what keeps a full dome render fast."""
  n = cams.n; h = (n - 1) / 2.
  i1, a1, b1, m1 = project(d, cams, 0)
  v = bilinear(cams.IM, i1, a1 * h + h, b1 * h + h)
  if band <= 0: return v
  df = d @ cams.F.T
  ar = np.arange(len(d))
  df[ar, i1] = -2.; df[ar, OPP[i1]] = -2.
  t0 = np.tan(np.radians(45.0 - band))
  w = np.clip((df.max(1) / m1 - t0) / (1.0 - t0), 0, 1)
  sel = np.flatnonzero(w > 1e-6)           # near a cube edge: blend the neighbour in
  if len(sel):
    i2 = np.argmax(df[sel], 1)
    ds = d[sel]
    p = (w[sel] * np.tan(np.radians(band)))[..., None] * (cams.F[i1[sel]] - cams.F[i2])
    j1, a, b, _ = project(ds + p, cams, 0)  # tilted toward this face -> inside its patch
    v1 = bilinear(cams.IM, j1, a * h + h, b * h + h)
    j2, a, b, _ = project(ds - p, cams, 0)  # tilted toward the neighbour -> inside its patch
    v2 = bilinear(cams.IM, j2, a * h + h, b * h + h)
    ww = (w[sel] * w[sel] * (3 - 2 * w[sel]) * 0.5)[..., None]
    v[sel] = v1 * (1 - ww) + v2 * ww
  return v

def grid(w, ys, proj, up, front, mirror=False, tilt=0.0):
  """Directions for the pixels of rows ys (pixel-centre coords in [-1,1])."""
  F, U, R = cams_front(up, front, tilt)
  if mirror: R = -R
  xs = (2 * (np.arange(w, dtype=np.float32) + .5) / w - 1).astype(np.float32)
  ys = np.asarray(ys, np.float32)
  X, Y = np.meshgrid(xs, ys)
  if proj == 'fisheye':                 # image centre = zenith, edge = horizon;
    r = np.sqrt(X * X + Y * Y)          # sin(az) = X/r, cos(az) = Y/r, so no atan2
    rho = np.minimum(r, 1) * np.float32(np.pi / 2)   # polar angle from zenith
    q = np.sin(rho) / np.maximum(r, 1e-6)            # = cos(el)/r
    q[r < 1e-6] = np.float32(np.pi / 2)
    d = (X * q)[..., None] * R + (Y * q)[..., None] * F + np.cos(rho)[..., None] * U
    return d.reshape(-1, 3).astype(np.float32), (r <= 1).ravel()
  az = xs * np.float32(np.pi)                        # full 2pi azimuth across width
  ca, sa = np.cos(az).astype(np.float32), np.sin(az).astype(np.float32)
  el = ((1 - ys) * np.float32(np.pi / 4)).astype(np.float32)  # row 0 = zenith, last = horizon
  ce, se = np.cos(el).astype(np.float32), np.sin(el).astype(np.float32)
  d = (sa * ce[:, None])[..., None] * R + (ca * ce[:, None])[..., None] * F + se[:, None, None] * U
  return d.reshape(-1, 3), np.ones(X.size, bool)

def cams_front(up, front, tilt=0.0):
  """Orthonormal (azimuth centre, zenith, right) world vectors from face names.

  tilt tips the dome's pole away from `front` by that many degrees -- i.e. toward
  the face at the TOP edge of the fisheye, which is `front`'s opposite. That is how
  a tilted planetarium dome is matched: the top edge's horizon drops inward from the
  rim by exactly tilt, a wedge of ground below the horizon replaces it at that edge
  (which is right: on the tilted side the dome surface really is below the room's
  floor line), the zenith appears tilt below the centre, and the `front`-side horizon
  leaves the frame. The frame always covers 2pi about its own pole, so something must
  leave as the ground wedge enters. Use a negative tilt for a dome leaning the other
  way; which side is north depends only on which face you pass to --front.
  Positive tips away from `front`; it is a rotation, so the basis stays orthonormal."""
  F = np.array(FACE_FUR[front][0], np.float32)
  U = np.array(FACE_FUR[up][0], np.float32)
  if abs(np.dot(F, U)) > 0.5: sys.exit('--up and --front must be adjacent faces')
  R = np.cross(F, U)  # the viewer's own right, as in any camera image (R = look x up)
  U = U - np.dot(U, F) * F; U /= np.linalg.norm(U)
  if tilt:                                  # rotate the centre axis and image-up in plane
    c, s = np.cos(np.float32(np.radians(tilt))), np.sin(np.float32(np.radians(tilt)))
    F, U = s * U + c * F, c * U - s * F     # pole away from front; still unit and F.U == 0
  return F, U, R

_G = {}          # what the band workers need, inherited by fork (or sent once by initargs)

def _rows(job):
  """One band of output rows from (W, r0, nrows, H, proj, up, front, band, mirror, tilt);
  a pure function of its argument, so it can run in any process."""
  W, r0, nrows, H, proj, up, front, band, mirror, tilt = job
  ys = 2 * (np.arange(r0, min(r0 + nrows, H)) + .5) / H - 1
  d, ok = grid(W, ys, proj, up, front, mirror, tilt)
  rgb = np.full_like(d, _G['bg'])            # outside the dome circle -> matte, not black
  cut = None                                 # inside the circle but unseen -> transparent
  if _G.get('rect') is not None:             # one rectangular frame: it covers a patch only
    o = np.flatnonzero(ok); v, sel = sample_rect(d[o], _G['rect'])
    rgb[o[sel]] = v[sel]
    if _G['alpha']:
      cut = np.zeros((len(ys), W), bool); cut.reshape(-1)[o[sel]] = True
  else:                                      # six faces gather into the whole 2pi
    rgb[ok] = sample(d[ok], _G['cams'], band)
  out = (rgb.reshape(len(ys), W, 3) * 255 + .5).astype(np.uint8)
  return out if cut is None else np.concatenate(
    [out, np.where(cut | ~ok.reshape(len(ys), W), 255, 0).astype(np.uint8)[..., None]], -1)

def stitch(cams, w, proj, up, front, band, ss, mirror=False, bg=75.0, jobs=1, tilt=0.0, rect=None, alpha=False):
  h = w if proj == 'fisheye' else w // 2
  W, H = w * ss, h * ss
  _G.update(cams=cams, rect=rect, bg=np.float32(bg / 100.))  # + grey level of pixels with no direction
  _G['alpha'] = bool(alpha and rect is not None)             # only a patch leaves holes to see through
  out = np.empty((H, W, 4 if _G['alpha'] else 3), np.uint8)
  nrows = max(1, BAND_PX // W)  # row band, keeps peak memory small on small boxes
  if jobs != 1:
    # A band is both the memory bound and the work unit, so a parallel render wants
    # smaller ones: otherwise a small --W has a single band and --jobs is a no-op.
    # Auto caps at 16: a worker costs its own interpreter, and past that Amdahl's
    # serial tail (six PNG decodes plus the encode) dominates anyway. Ask for more.
    jobs = jobs if jobs > 1 else min(cpus(), 16)
    nrows = min(nrows, max(1, -(-H // (jobs * 4))))     # ceil, so ~4 bands per worker
  bands = [(W, r0, min(nrows, H - r0), H, proj, up, front, band, mirror, tilt) for r0 in range(0, H, nrows)]
  jobs = min(jobs, len(bands))                 # never more workers than work
  _G['jobs'] = jobs                            # so the summary can report the truth
  if jobs > 1:
    import multiprocessing as mp
    if mp.get_start_method() == 'fork':
      pool = mp.Pool(jobs)                     # fork hands the read-only face stack over free
    else:
      pool = mp.Pool(jobs, initializer=_G.update, initargs=(_G,))   # spawn: one pickle per worker
    with pool:                                 # workers live only as long as the render
      for j, rows in zip(bands, pool.imap(_rows, bands, chunksize=max(1, len(bands) // (4 * jobs)))):
        out[j[1]:j[1] + j[2]] = rows           # imap is ordered, so zip tells us where rows go
  else:
    for j in bands: out[j[1]:j[1] + j[2]] = _rows(j)
  if ss == 1: return Image.fromarray(out)
  if out.shape[2] == 3: return Image.fromarray(out).resize((w, h), Image.BOX)
  # area-averaging straight alpha drags the hidden --bg colour into covered pixels, so
  # average premultiplied and divide back: otherwise the patch edge gets a grey halo.
  a = out[..., 3:4] * (1 / 255.)
  prem = np.concatenate([(out[..., :3] * a).astype(np.uint8), out[..., 3:4]], -1)
  r = np.asarray(Image.fromarray(prem).resize((w, h), Image.BOX), np.float32)
  aa = r[..., 3:4] / 255.
  r[..., :3] = np.where(aa > .002, r[..., :3] / np.maximum(aa, 1e-6), 0.)
  return Image.fromarray(np.clip(r, 0, 255).astype(np.uint8))

def check(cams):
  """Report worst seam error: for each face border, take the rays along it, look
  up where the adjacent face sees the same rays, and compare pixels. Errors
  above a pixel-noise level mean FACE_FUR does not match the input images
  (faces rotated/flipped w.r.t. the standard layout)."""
  n = cams.n; h = (n - 1) / 2.; eps = 1 - 2. / n; q = 1 - 1e-3
  t = np.linspace(-eps, eps, 64, dtype=np.float32)
  res = []
  for i in range(6):
    for tab in (1., -1.):
      for vert in (True, False):
        a = np.where(vert, tab * q, t); b = np.where(vert, t, tab * q)
        d = cams.F[i] + cams.R[i] * a[:, None] + cams.U[i] * (-b[:, None])
        d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
        v1 = bilinear(cams.IM, np.full(64, i), a * h + h, b * h + h)
        j, pa, pb, _ = project(d, cams, 1)
        keep = j != i
        if keep.sum() < 32: continue
        v2 = bilinear(cams.IM, j, pa * h + h, pb * h + h)
        res.append((float(np.abs(v1 - v2)[keep].mean()), FACE_NAMES[i], FACE_NAMES[j[keep][0]]))
  res.sort(reverse=True)
  for e, a, b in res[:8]: print(f'  seam {a:<7}->{b:<7} mean|diff| = {e:.4f}')
  bad = [e for e, _, _ in res if e > 0.02]
  print(f'  {len(bad)}/{len(res)} seams above 0.02 -> ' + ('CONVENTION MISMATCH (faces rotated/flipped?)' if bad else 'convention matches input images'))
  return res

def write(im, path):
  """Save, making the output directory first. A movie run always writes into a domes/
  that does not exist yet, and PIL will not create it, so the loop dies on frame 1."""
  d = os.path.dirname(path)
  if d: os.makedirs(d, exist_ok=True)
  im.save(path)

if __name__ == '__main__':
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('-i', '--indir', default='.'); ap.add_argument('--prefix', default=''); ap.add_argument('--suffix', default='')
  ap.add_argument('--ext', default='png'); ap.add_argument('--size', type=int, default=0, help='force face size (resample big/small renders)')
  ap.add_argument('-o', '--out', default='dome2pi.png'); ap.add_argument('-W', '--width', type=int, default=1024,
                  help='output width (fisheye: diameter; equirect: full 2pi width)')
  ap.add_argument('--proj', choices=['fisheye', 'equirect'], default='fisheye')
  ap.add_argument('--up', default='top', choices=FACE_NAMES, help='face at the zenith (dome camera points here)')
  ap.add_argument('--front', default='front', choices=FACE_NAMES, help='face at the azimuth centre')
  ap.add_argument('--roll', default='', help='pre-rotate faces, e.g. --roll top=90,front=-90 (clockwise degrees, multiples of 90)')
  ap.add_argument('--bg', type=float, default=75.0, help='grey percent (0-100) of the pixels with no direction, i.e. outside the fisheye circle; 0 = black')
  ap.add_argument('--band', type=float, default=0.0, help='seam blend width in degrees from each cube edge; 0 = exact seams (right answer for one-camera renders, which join already); a nonzero band dissolves across seams but displaces content there by up to that angle, so keep it small (1-2) and only for faces whose exposure/registration differ')
  ap.add_argument('--ss', type=int, default=1, help='supersample factor, costs ss^2 rays (2 ~= 4x slower)')
  ap.add_argument('--mirror', action='store_true', help='flip azimuth, if the dome comes out left-right swapped')
  ap.add_argument('--tilt', type=float, default=0.0, help='tip the dome pole away from --front by this many degrees (a 30 deg tilted dome wants 30): the horizon at the top edge drops inward by that much and a wedge of ground replaces it, while the zenith appears --tilt below the centre')
  ap.add_argument('--rect', metavar='PNG', help='one ordinary rectangular render (a past VisIt frame) instead of the six cube faces: reproject it into the dome as a patch, placed by --look')
  ap.add_argument('--fov', type=float, help="with --rect: the frame's full field of view in degrees, i.e. the VisIt viewAngle it was rendered with (saveDome5.py/6.py use 90). Deliberately no default: a wrong FOV silently rescales the whole patch, and no PNG says what it was")
  ap.add_argument('--fov-on', choices=['short', 'width', 'height'], default='height', help="with --rect: which side of a NON-SQUARE frame --fov spans. 'height' (default) because VisIt's viewAngle is the VERTICAL angle (vtkCamera UseHorizontalViewAngle defaults to 0 and VisIt never sets it); 'width' for a renderer that specifies horizontal; 'short' for a frame of unknown provenance. The other side always follows the aspect ratio, and square frames make the choice moot")
  ap.add_argument('--look', default=None, metavar='AZ,EL', help='with --rect: where that camera looks, in WORLD dome degrees (no tilt in them): az from --front toward the right, el up from the horizon. Default leaves it out: straight up the --up face, upright, which is what a hero frame wants -- and on a tilted master that lands it --tilt off the image centre, because the master tips and the frame does not. The image-up is then the no-roll one (a plain yaw then pitch), so at el=+-90 az is the azimuth the camera pitched up FROM. To put a frame on the tilted dome pole itself, use --look 180,(90 - tilt)')
  ap.add_argument('--opaque', action='store_true', help='with --rect: keep the old behaviour and fill what the frame never saw with --bg, instead of the default transparent alpha')
  ap.add_argument('--roll-img', type=float, default=0.0, help='with --rect: image roll, clockwise degrees')
  ap.add_argument('--jobs', type=int, default=0, help='render the row bands in this many processes (default 0 = every CPU we are allowed to use, capped at 16; 1 = serial)')
  ap.add_argument('--check', action='store_true', help='just report seam consistency and exit')
  a = ap.parse_args()
  if a.rect:                                 # a single past frame: no cube faces needed
    if a.check: sys.exit('--check compares cube faces to each other; it needs the six face images')
    if a.fov is None: sys.exit('--rect needs --fov: the viewAngle that frame was rendered with '
                               '(saveDome5.py/6.py use 90). Guessing it silently rescales the patch. '
                               'It also has to be square-cornered perspective, not an orthographic zoom.')
    az, el = (float(v) for v in a.look.split(',')) if a.look else (0., 90.)   # on the pole, upright
    p = Rect(a.rect, a.fov, a.fov_on, (az, el), a.roll_img, a.up, a.front, a.mirror)
    if (below := el - p.fov_v / 2) < 0:
      print(f'note: the bottom of the frame is {-below:.1f} deg below the horizon, so that part is '
            f'not in a 2pi dome at all; raise --look el to about {p.fov_v / 2:.0f} or more')
    write(stitch(None, a.width, a.proj, a.up, a.front, 0.0, a.ss, a.mirror, a.bg, a.jobs, a.tilt,
                 rect=p, alpha=not a.opaque), a.out)
    parts = [f'{a.fov:g} deg across the {a.fov_on} = {p.fov_h:.1f} x {p.fov_v:.1f} deg',
             f'up the --up face ({a.up})' if not a.look else f'looking az={az:g} el={el:g}']
    # How far the frame sits from the master's centre, which is only --tilt when the frame
    # points at the zenith; a frame aimed sideways is perpendicular to the tipping plane,
    # so --tilt alone understates it. Measured, not inferred from the flag.
    off = np.degrees(np.arccos(np.clip(p.L @ cams_front(a.up, a.front, a.tilt)[1], -1., 1.)))
    if off > .05: parts.append(f'{off:.1f} deg off the image centre')
    parts.append(f'{p.frag * 100:.1f}% of the 2pi dome, the rest '
                 + ('transparent' if not a.opaque else 'is --bg'))
    if _G['jobs'] > 1: parts.append(f'{_G["jobs"]} processes')
    print(f'wrote {a.out} ({a.proj}, {a.width}px, patch from {os.path.basename(a.rect)}: '
          + ', '.join(parts) + ')')
    sys.exit()
  cams = Cams(a.indir, a.prefix, a.suffix, a.ext, a.size, a.roll)
  if a.check: check(cams); sys.exit()
  write(stitch(cams, a.width, a.proj, a.up, a.front, a.band, a.ss, a.mirror, a.bg, a.jobs, a.tilt), a.out)
  print(f'wrote {a.out} ({a.proj}, {a.width}px, zenith={a.up}, front={a.front}'
        + (f', tilt={a.tilt:g}' if a.tilt else '')
        + (f', {_G["jobs"]} processes)' if _G['jobs'] > 1 else ')'))
