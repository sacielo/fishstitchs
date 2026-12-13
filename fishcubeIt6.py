#!/usr/local/bin/python
# SPDX-License-Identifier: Apache-2.0
# fishcubeIt6.py - the six cube faces as six LIVE ViewWindows: one scene, six cameras.
#
# Same face math, same output names as fishcubeIt.py. The difference is that
# instead of dragging one camera through six positions in a save/restore loop,
# each face gets its own window and keeps it, so you can watch all six while
# you tune a scene or a light, and re-render without the view being stolen from
# under you. VisIt really does store the view per window (it ships
# CopyViewToWindow/CopyLightingToWindow), so SetView3D right after
# SetActiveWindow(id) belongs to that window alone. Window 1 is your own window:
# the loop borrows its camera and restore() hands it back.
#
#   Source('/path/to/fishcubeIt6.py')    from the VisIt GUI command line
#   LAYOUT=8         window grid, only 1,2,4,8,9,16 are legal (there is no 6)
#   KEEP_WINDOWS=0   close the extra windows when done (default: leave them open)
#   OUT_DIR=...      where the PNGs go; printed either way, since VisIt's own save
#                    directory is where they turn up when you forget to set this
#
# This is not parallel rendering - the viewer has no such knob from the CLI, it
# is one scene built once and redrawn six times. For real parallelism across
# processes, shard time states with domeMovie.py and DOME_SHARD instead.
#
# After running:  python3 fishstitch.py --suffix NNNN --check

import copy
import os
import numpy as np

# identical to the TABLE block in fishcubeIt.py; keep the two in step (test_fishstitch.py)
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

# Every change to VisIt state goes through force(), and restore() puts it all back.
# XXXAttributes() is a CONSTRUCTOR, not a query, and pushing a fresh one resets every
# field the script does not name - so always mutate a live read and keep the pristine copy.
HOME = []

def force(get, setter, mutate, what=''):
  """Read one attribute set live, keep a pristine copy for undo, mutate the rest."""
  try: atts = get()
  except Exception as e:
    print('could not read %s (%s) - leaving it alone' % (what or get, e)); return None
  home = atts
  try: home = copy.deepcopy(atts)          # nested state too (axes3D, gradients...)
  except Exception: pass                   # else the same object, fine for flat ones
  HOME.append((setter, home))
  mutate(atts); setter(atts)
  return atts

def restore():
  for setter, home in reversed(HOME):
    try: setter(home)
    except Exception as e: print('could not restore: %s' % e)
  del HOME[:]

def square(v):
  v.viewAngle = 90          # 90 deg + a square viewport -> exactly one cube face
  v.perspective = 1
  v.imagePan = (0, 0)
  v.imageZoom = 1
view = force(GetView3D, SetView3D, square, 'view')   # its pristine copy is your own window's view
if view is None: raise RuntimeError('cannot read the view, nothing sensible to render')
nrm = np.array(view.viewNormal, float); up0 = np.array(view.viewUp, float)
f0 = np.array(view.focus, float); ps = float(view.parallelScale)

# Hiding the annotations only - your background/legend/title settings are untouched
def quiet(a):
  a.axes3D.visible = 0; a.axes3D.triadFlag = 0; a.axes3D.bboxFlag = 0
  a.databaseInfoFlag = 0; a.legendInfoFlag = 0; a.userInfoFlag = 0
force(GetAnnotationAttributes, SetAnnotationAttributes, quiet, 'annotation')

# Same lighting as fishcubeIt.py; swap these two def lines if you are testing a key light.
def ambient(l): l.enabledFlag = 1; l.type = l.Ambient; l.brightness = 1
def object_lit(l): l.enabledFlag = 1; l.type = l.Object; l.direction = (0, 0, -1); l.brightness = 1
force(lambda: GetLight(0), lambda l: SetLight(0, l), object_lit, 'light 0')
force(lambda: GetLight(1), lambda l: SetLight(1, l), ambient, 'light 1')

def save_opts(s):
  s.outputToCurrentDirectory = 0
  out = os.environ.get('OUT_DIR')
  if out: s.outputDirectory = os.path.expanduser(out)   # else VisIt saves to its own dir, not the cwd
  s.family = 0                # bare front.png; family=1 adds a counter that drifts every run
  s.format = s.PNG            # BMP, CURVE, JPEG, OBJ, PNG, POSTSCRIPT, POVRAY, PPM, RGB, STL, TIFF, ULTRA, VTK, PLY, EXR
  s.resConstraint = s.EqualWidthHeight   # a cube face must be square
  s.screenCapture = 0
  s.quality = 80
  s.stereo = 0                # Shouldn't be used, was broken for cubemaps
sw = force(GetSaveWindowAttributes, SetSaveWindowAttributes, save_opts, 'save window')
if sw is not None: print('writing', getattr(sw, 'outputDirectory', '') or 'the VisIt save directory')

BACKWARD = -1.0              # sign of viewNormal vs the look direction; flip if --check complains
W = up0                      # scene up = your current view up; force it instead with:
# W = np.array([0., 0., 1.])
F = -nrm                     # 'front' = whatever you are looking at right now
faces = faces_for(W, F)
pos = f0 + ps * BACKWARD * F   # one shared camera centre for all six faces (panorama centre)

# --- one window per face ------------------------------------------------------
# Window ids run 1..16 and AddWindow makes the new window active, so the ids we want
# are just first, first+1, ... - but trust what GetActiveWindow says, not what we asked for.
first = GetActiveWindow(); wins = [first]
for _ in faces[1:]:
  AddWindow(); got = GetActiveWindow()
  if got != wins[-1] + 1: print('asked for window %d, active is %d' % (wins[-1] + 1, got))
  wins.append(got)
if len(wins) < len(faces): print('only %d of %d windows exist (VisIt caps at 16), rendering %d faces' % (len(wins), len(faces), min(len(wins), len(faces))))
made = wins[1:]

lay = int(os.environ.get('LAYOUT', '8'))     # legal grids are 1,2,4,8,9,16 - there is no 6
try:
  home_lay = GetWindowLayout()
  if SetWindowLayout(lay): HOME.append((SetWindowLayout, home_lay))
  else: print('layout %d refused, leaving the grid alone' % lay)
except Exception as e: print('window layout left alone (%s)' % e)

def face_cam(v, look, up):                   # the same six fields the single-window rig writes
  v.viewNormal = tuple(BACKWARD * look)      # VisIt stores the direction it looks FROM
  v.viewUp = tuple(up)
  v.focus = tuple(pos - BACKWARD * ps * look)   # so the scene stays centred in the frame
  v.viewAngle = 90; v.perspective = 1; v.imagePan = (0, 0); v.imageZoom = 1
  v.centerOfRotationSet = 1; v.centerOfRotation = tuple(pos)

for (name, look, up), wid in zip(faces, wins):
  print('%-7s look=%s up=%s  window %d' % (name, np.round(look, 3), np.round(up, 3), wid))
  SetActiveWindow(wid)
  v = GetView3D()                            # live read of THIS window, clip planes survive
  face_cam(v, look, up); SetView3D(v)

# Read the six cameras back and say out loud whether they are really six. If this VisIt
# shares one view between windows, every PNG would be the same picture and --check would
# look like a mystery; this turns that mystery into one line of output.
seen = []
for wid in wins: SetActiveWindow(wid); seen.append(tuple(np.round(GetView3D().viewNormal, 6)))
SetActiveWindow(first)
if len(set(seen)) < len(wins):
  print('WARNING: windows report only %d distinct cameras - this VisIt shares one view between'
        ' windows, use fishcubeIt.py instead' % len(set(seen)))
else: print('%d distinct cameras confirmed in windows %s' % (len(set(seen)), wins))

DrawPlots()                                  # one scene build, six cameras, every window redraws

for (name, look, up), wid in zip(faces, wins):
  SetActiveWindow(wid)                       # SaveWindow saves the ACTIVE window
  if sw is not None: sw.fileName = name; SetSaveWindowAttributes(sw)
  SaveWindow(); print('saved', name)

if os.environ.get('KEEP_WINDOWS', '1') == '0':
  for wid in reversed(made): SetActiveWindow(wid); DeleteWindow()
SetActiveWindow(first)                       # so restore() puts your view back in YOUR window
restore()                                    # view, lights, annotations, grid, save options back
print('%d faces rendered; window 1 view restored, face cameras left in windows %s' % (len(faces), made if os.environ.get('KEEP_WINDOWS', '1') != '0' else 'closed'))
