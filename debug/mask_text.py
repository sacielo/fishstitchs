#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Find and paint over the annotation text in a VisIt render, numerically.

No OCR here (no pip, no root): text is found by shape and flatness instead. A glyph is
a small connected component of non-background colour whose pixels are ONE flat colour
(VisIt draws annotations flat) and whose height is in font range. Glyphs are then grouped
into lines by vertical overlap, and a line needs several glyphs of similar height spread
out horizontally, which is what separates a row of letters from a turbulent filament.

  ./debug/mask_text.py in.png                report only, nothing written
  ./debug/mask_text.py in.png -o out.png     write the censored copy
  ./debug/mask_text.py in.png -o out.png --overlay boxes.png   draw the boxes in red

Exit code 1 if a line looks like text but was not covered (i.e. the censor failed).
"""
import sys, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

def bg_of(g):
  ring = np.concatenate([g[:8].ravel(), g[-8:].ravel(), g[:, :8].ravel(), g[:, -8:].ravel()])
  return int(np.bincount(ring, minlength=256).argmax())

def glyphs(a, bg, ink, flat_max=34, hmin=6, hmax=34):
  """Glyph-sized, flat-coloured components: (y0, y1, x0, x1, flatness)."""
  lab, n = ndi.label(ink)
  out = []
  for i, sl in enumerate(ndi.find_objects(lab), 1):
    h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
    if not (hmin <= h <= hmax and 2 <= w <= 380): continue       # font height, word-or-wider
    m = lab[sl] == i
    if m.sum() < max(12, 0.10 * h * w): continue                 # 1-px specks are not glyphs
    px = a[sl][m]
    flat = float(np.percentile(px.std(0).max(), 90))             # colour spread within glyph
    if flat > flat_max: continue                                 # scene gradients are not flat
    out.append((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, flat))
  return out

def lines(gs, min_glyphs=4, min_span=34):
  """Group glyphs into text lines by vertical overlap; keep the convincing ones."""
  gs = sorted(gs, key=lambda g: (g[0] + g[1]) / 2)
  used, out = [False] * len(gs), []
  for i, g in enumerate(gs):
    if used[i]: continue
    grp = [j for j, h in enumerate(gs) if not used[j] and abs((h[0] + h[1]) / 2 - (g[0] + g[1]) / 2) <= g[1] - g[0]]
    if len(grp) < min_glyphs: continue
    ys = [(gs[j][0] + gs[j][1]) / 2 for j in grp]
    hs = [gs[j][1] - gs[j][0] for j in grp]
    xs0 = min(gs[j][2] for j in grp); xs1 = max(gs[j][3] for j in grp)
    if xs1 - xs0 < min_span: continue                          # a dot pair is not a line
    if max(hs) / max(min(hs), 1) > 2.6: continue               # letters are the same height
    if np.std(ys) > 0.6 * np.mean(hs): continue                # a baseline, not a scatter
    for j in grp: used[j] = True
    out.append((min(gs[j][0] for j in grp), max(gs[j][1] for j in grp), xs0, xs1, len(grp)))
  return out

def censor(a, boxes, pad=3):
  """Fill each box with the modal colour of the ring just outside it (the real background)."""
  b = a.copy(); H, W = a.shape[:2]
  for (y0, y1, x0, x1, ng) in boxes:
    Y0, Y1 = max(y0 - pad, 0), min(y1 + pad + 1, H); X0, X1 = max(x0 - pad, 0), min(x1 + pad + 1, W)
    strip = lambda s: s.reshape(-1, a.shape[2])
    ring = np.concatenate([strip(b[max(Y0 - 10, 0):Y0, X0:X1]), strip(b[Y1:min(Y1 + 10, H), X0:X1]),
                           strip(b[Y0:Y1, max(X0 - 10, 0):X0]), strip(b[Y0:Y1, X1:min(X1 + 10, W)])])
    if len(ring) == 0: ring = b.reshape(-1, a.shape[2])[:1]
    col = np.median(ring.reshape(-1, a.shape[2]), axis=0).astype(np.uint8)
    b[Y0:Y1, X0:X1] = col
  return b

def bands(boxes, pad=14):
  """Merge glyph boxes into horizontal bands, so no missed glyph survives in the gap."""
  out = []
  for (y0, y1, x0, x1, ng) in sorted(boxes):
    if out and y0 - pad <= out[-1][1]:
      p = out[-1]; out[-1] = (p[0], max(p[1], y1), min(p[2], x0), max(p[3], x1), p[4] + ng)
    else: out.append((y0, y1, x0, x1, ng))
  return out

def main():
  args = sys.argv[1:]
  if not args: sys.exit(__doc__)
  src = args[0]; dst = None; ovl = None; again = False; loose = False
  for i, s in enumerate(args):
    if s == '-o': dst = args[i + 1]
    if s == '--overlay': ovl = args[i + 1]
    if s == '--again': again = True
    if s == '--loose': loose = True                            # cover more, ask forgiveness
  a = np.asarray(Image.open(src).convert('RGB'))
  g = a.mean(2).astype(int); bg = bg_of(g)
  ink = np.abs(g - bg) > 48
  kw = dict(flat_max=80, hmin=7, hmax=40) if loose else dict()
  gs = glyphs(a, bg, ink, **kw)
  ls = lines(gs, 2 if loose else 4, 0 if loose else 34)
  if loose: ls = bands(ls)
  print(f'{os.path.basename(src):24} {a.shape[1]}x{a.shape[0]} bg={bg:3d} '
        f'ink={100 * ink.mean():5.2f}%  glyphs={len(gs):4d}  text lines={len(ls)}')
  for (y0, y1, x0, x1, ng) in ls:
    print(f'    line y{y0:4d}-{y1:<4d} x{x0:4d}-{x1:<4d} ({y1 - y0}px tall, {ng} glyph groups)')
  if ovl:
    o = a.copy()
    for (y0, y1, x0, x1, ng) in ls: o[max(y0 - 3, 0):y1 + 3, x0 - 3:x1 + 3] = (255, 0, 0)
    Image.fromarray(o).save(ovl)
  if dst:
    out = censor(a, ls, pad=6 if loose else 3)
    cov = sum(max(y1 - y0, 1) * max(x1 - x0, 1) for (y0, y1, x0, x1, ng) in ls) / a[:, :, 0].size
    if not os.path.isdir(os.path.dirname(dst) or '.'): os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(out).save(dst)
    print(f'    wrote {dst} ({len(ls)} bands covered, {100 * cov:.1f}% of pixels)')
    if again:                                             # re-detect on the result: proof
      g2 = out.mean(2).astype(int); bg2 = bg_of(g2)
      left = lines(glyphs(out, bg2, np.abs(g2 - bg2) > 48, **kw), 2 if loose else 4,
                   0 if loose else 34)
      print(f'    re-check on the censored copy: text lines = {len(left)}')
      for (y0, y1, x0, x1, ng) in left: print(f'      STILL THERE y{y0}-{y1} x{x0}-{x1} ({ng} glyph groups)')
      if left: sys.exit(1)

if __name__ == '__main__': main()
