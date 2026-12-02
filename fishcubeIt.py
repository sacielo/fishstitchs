#!/usr/local/bin/python
# SPDX-License-Identifier: Apache-2.0
# fishcubeIt.py - render the 6 cube faces in the layout fishstitch.py expects.
#
# Layout (the standard OpenGL cubemap one). look = direction that face looks,
# up   = what points up inside that face's image. W = scene up, F = the
# horizontal direction you want named 'front'.
#   front  look= F              up= W    right look= cross(F,W)  up= W
#   back   look=-F              up= W    left  look=-cross(F,W)  up= W
#   top    look= W              up=-F    bottom look=-W          up= F
# which is just one camera yawed 0/90/180/270 deg then pitched +90/-90 deg, so
# every image is an ordinary unmirrored photo (image right = look x up).
#
# After running:  python3 fishstitch.py --suffix NNNN --check
# must report "0/24 seams above 0.02". If instead nearly every seam is bad,
# flip BACKWARD below once (that is the one VisIt/VTK sign convention this
# script cannot see from the inside) and run again.

import copy
import numpy as np

# test_fishstitch.py extracts the block below and checks it against fishstitch.FACE_FUR
# TABLE BEGIN
def faces_for(W, F):
  """The 6 cube faces as (name, look, up) for scene up W and front direction F."""
  W = np.asarray(W, float); W = W / np.linalg.norm(W)   # up must be a direction too
  F = np.asarray(F, float)
  F = F - np.dot(F, W) * W                        # 'front' must be horizontal
  if np.linalg.norm(F) < 1e-3: F = np.eye(3)[int(np.argmin(abs(W)))]   # camera looks straight up/down
  F = F - np.dot(F, W) * W
  F /= np.linalg.norm(F); R = np.cross(F, W)      # the camera's own right in the front view
  return [('front', F, W), ('right', R, W), ('back', -F, W), ('left', -R, W), ('top', W, -F), ('bottom', -W, F)]
# TABLE END

# Every change to VisIt state goes through force(), and restore() puts it all
# back, so the script leaves your session exactly as it found it. Two reasons:
# * XXXAttributes() is a CONSTRUCTOR, not a query, and the VisIt Python session
#   is persistent between runs, so it hands back whatever the last run left there
#   -> your view (and any other setting) looks frozen at run 1. Only Get* reads.
# * pushing a fresh XXXAttributes() resets every field the script does not name,
#   which is how background colours, legends, clip planes and lights snap back to
#   defaults. So we always mutate a LIVE copy and remember the pristine one.
HOME = []

def force(get, setter, mutate, what=''):
  """Read one attribute set live, keep a pristine copy for undo, mutate the rest."""
  try: atts, home = get(), get()
  except Exception as e:
    print('could not read %s (%s) - leaving it alone' % (what or get, e)); return None
  try: home = copy.deepcopy(atts)          # nested state too (axes3D, gradients...)
  except Exception: pass                   # else the second Get* copy, good enough
  HOME.append((setter, home))
  mutate(atts); setter(atts)
  return atts

def restore():
  for setter, home in reversed(HOME):
    try: setter(home)
    except Exception as e: print('could not restore: %s' % e)
  del HOME[:]

# --- the six face cameras -----------------------------------------------------
def square(v):
  v.viewAngle = 90          # 90 deg + a square viewport -> exactly one cube face
  v.perspective = 1
  v.imagePan = (0, 0)
  v.imageZoom = 1
view = force(GetView3D, SetView3D, square, 'view')   # its pristine copy is your view
if view is None: raise RuntimeError('cannot read the view, nothing sensible to render')
nrm = np.array(view.viewNormal, float); up0 = np.array(view.viewUp, float)
f0 = np.array(view.focus, float); ps = float(view.parallelScale)

# Hiding the annotations only - your background/legend/title settings are untouched
def quiet(a):
  a.axes3D.visible = 0; a.axes3D.triadFlag = 0; a.axes3D.bboxFlag = 0
  a.databaseInfoFlag = 0; a.legendInfoFlag = 0; a.userInfoFlag = 0
force(GetAnnotationAttributes, SetAnnotationAttributes, quiet, 'annotation')

# Can't have camera-type lighting! Ambient is the easiest one! Object requires good scene construction!
def ambient(l): l.enabledFlag = 1; l.type = l.Ambient; l.brightness = 1
def object_lit(l): l.enabledFlag = 1; l.type = l.Object; l.direction = (0, 0, -1); l.brightness = 1
force(lambda: GetLight(0), lambda l: SetLight(0, l), object_lit, 'light 0')
force(lambda: GetLight(1), lambda l: SetLight(1, l), ambient, 'light 1')

# --- where the PNGs go --------------------------------------------------------
def save_opts(s):
  s.outputToCurrentDirectory = 0
  s.format = s.PNG            # BMP, CURVE, JPEG, OBJ, PNG, POSTSCRIPT, POVRAY, PPM, RGB, STL, TIFF, ULTRA, VTK, PLY, EXR
  s.resConstraint = s.EqualWidthHeight   # a cube face must be square
  s.screenCapture = 0
  s.quality = 80
  s.stereo = 0                # Shouldn't be used, was broken for cubemaps
sw = force(GetSaveWindowAttributes, SetSaveWindowAttributes, save_opts, 'save window')

BACKWARD = -1.0              # sign of viewNormal vs the look direction; flip if --check complains
W = up0                      # scene up = your current view up; force it instead with:
# W = np.array([0., 0., 1.])
F = -nrm                     # 'front' = whatever you are looking at right now
faces = faces_for(W, F)
for name, look, up in faces: print('%-7s look=%s up=%s' % (name, np.round(look, 3), np.round(up, 3)))

# One fixed camera position for all six faces (panorama centre); the front view
# keeps framing the current focus exactly as it does now.
pos = f0 + ps * BACKWARD * F   # one focal length back along the front look direction
for name, look, up in faces:
  if sw is not None: sw.fileName = name
  v = GetView3D()                                 # live read, so auto-set clip planes survive
  v.viewNormal = tuple(BACKWARD * look)    # VisIt stores the direction it looks FROM
  v.viewUp = tuple(up)
  v.focus = tuple(pos - BACKWARD * ps * look)   # so the scene stays centred in the frame
  v.viewAngle = 90; v.perspective = 1; v.imagePan = (0, 0); v.imageZoom = 1
  v.centerOfRotationSet = 1; v.centerOfRotation = tuple(pos)
  SetView3D(v)
  if sw is not None: SetSaveWindowAttributes(sw)
  SaveWindow()
  print('saved', name)

restore()                      # your view, lights, annotations and save options back as they were
print('view restored; in fishstitch.py pick the dome framing with --up/--front by face name')
