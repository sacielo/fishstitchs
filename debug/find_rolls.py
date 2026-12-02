#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic: search all 48 world-axis relabellings (24 rotations + 24 mirrors)
x 4^6 per-face 90-deg rolls for the assignment that makes the input cube's
seams agree best. Reports the best fit; if even that is bad, the inputs are not
a rigid cube net at all (wrong face contents / mixed conventions)."""
import itertools, sys
import fishstitch as cs      # first, so it pins BLAS threads before numpy loads them
import numpy as np

N = 192                      # downsampled face size (tiny box: 474 MB RAM)
EDGE = 48                    # samples per seam

def seam_rays(c, i, tab, vert):
  """Coords (a,b) along one edge of face i, and the (face, a, b) where the same
  rays land on another face. Roll-independent, so computed once per seam."""
  n = c.n; h = (n - 1) / 2.; eps = 1 - 2. / n; q = 1 - 1e-3
  t = np.linspace(-eps, eps, EDGE, dtype=np.float32)
  a = np.where(vert, tab * q, t); b = np.where(vert, t, tab * q)
  d = c.F[i] + c.R[i] * a[:, None] + c.U[i] * (-b[:, None])
  d /= np.linalg.norm(d, axis=1, keepdims=True)
  j, pa, pb, _ = cs.project(d.astype(np.float32), c, 1)
  keep = (j != i) & (j == j[0])
  if keep.sum() < EDGE // 2: return None
  return i, a[keep], b[keep], j[keep], pa[keep], pb[keep]

def cost_table(c):
  """cost[s, r_i, r_j] = mean |diff| for seam s when face i is rolled r_i and j r_j."""
  n = c.n; h = (n - 1) / 2.
  rolls = np.stack([np.stack([np.rot90(c.IM[k], -r) for k in range(6)]) for r in range(4)])  # (4,6,n,n,3)
  seams = []
  for i in range(6):
    for tab in (1., -1.):
      for vert in (True, False):
        s = seam_rays(c, i, tab, vert)
        if s is None: continue
        i0, a, b, j, pa, pb = s
        h = (n - 1) / 2.
        v1 = np.stack([cs.bilinear(rolls[r], np.full(a.size, i0), a * h + h, b * h + h) for r in range(4)])
        v2 = np.stack([cs.bilinear(rolls[r], np.full(pa.size, j[0]), pa * h + h, pb * h + h) for r in range(4)])
        seams.append(np.abs(v1[:, None] - v2[None, :]).mean(axis=(2, 3)))   # (4,4)
  return np.stack(seams)

if __name__ == '__main__':
  base = cs.Cams('.', '', '0000', 'png', N)
  F0, U0, R0 = base.F.copy(), base.U.copy(), base.R.copy()
  best = None
  for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1., -1.), repeat=3):
      M = np.zeros((3, 3), np.float32)
      for r, (col, sgn) in enumerate(zip(perm, signs)): M[r, col] = sgn
      c = cs.Cams.__new__(cs.Cams)
      c.__dict__.update(base.__dict__)
      c.F, c.U, c.R = F0 @ M.T, U0 @ M.T, R0 @ M.T
      ct = cost_table(c)
      # seam slot order is (face i, edge, vert); recover j from the ray projection
      e, s = [], 0
      for i in range(6):
        for tab in (1., -1.):
          for vert in (True, False):
            r = seam_rays(c, i, tab, vert)
            if r is None: continue
            e.append((i, r[3][0])); s += 1
      tot = np.zeros((4,) * 6, np.float64)
      for cost, (i, j) in zip(ct, e):
        shape = [1] * 6; shape[i] = 4; shape[j] = 4
        tot += cost.reshape(shape)
      k = np.unravel_index(np.argmin(tot), tot.shape)
      val = float(tot[k]) / len(e)
      det = np.sign(np.linalg.det(M))
      if best is None or val < best[0]:
        best = (val, M.copy(), det, dict(zip(cs.FACE_NAMES, [90 * x for x in k])))
        print(f'det={det:+.0f} M={M.astype(int).tolist()} rolls={best[3]} mean seam={val:.4f}', flush=True)
  print('\nBEST:', f'mean seam error = {best[0]:.4f}', 'mirror' if best[2] < 0 else 'rotation',
        f'axis map={best[1].astype(int).tolist()} rolls={best[3]}')
