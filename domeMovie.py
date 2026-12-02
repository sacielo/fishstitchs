# SPDX-License-Identifier: Apache-2.0
# domeMovie.py - capture one cube set per time state, so a dome movie is just
# numbered directories:  DOME_OUT/sets/0007/front0000.png ... bottom0000.png
#
# Author interactively (the usual case): open the data, orbit, tune the plot,
# then in the GUI's Python shell (Commands / Python window):
#   Source('C:/dome/domeMovie.py')          # one set, current view, current state
# Occasionally batch, from a shell in this folder:
#   visit -nowin -ci -c domeMovie.py        # -ci so an error cannot drop you into a shell
# Steer either one with env vars:
#   DOME_SESSION=some.session               # restore the session you saved from the GUI
#   DOME_OUT=out/dome_run                   # where sets/ goes (a LOCAL path, not a cloud-synced folder)
#   DOME_SHARD="60 120"                     # time range for this process; run several in parallel
#   DOME_RIG=fishcubeIt.py                   # the face renderer to Source per state
#
# Two deliberate choices:
# * fishcubeIt.py is SOURCED, never edited or inlined. Its face table, its
#   state-neutral undo and the "--check must say 0/24" contract stay in one file,
#   and a sourced file is also invisible to VisIt's -movie mangler, which rewrites
#   every literal SaveWindow() in the -scriptfile only.
# * The camera comes from the session, so the batch run reproduces the framing
#   you orbit'd to. Pin W/F inside fishcubeIt.py if the camera itself will move:
#   unpinned, each master's 'front' follows the view and the masters slowly
#   rotate relative to each other, which silently breaks compositing.
import os
import time
from visit import *

OUT = os.environ.get('DOME_OUT', 'out/dome_run')
RIG = os.environ.get('DOME_RIG', 'fishcubeIt.py')
SES = os.environ.get('DOME_SESSION', '')
if SES:
  print('restoring %s' % SES); RestoreSession(SES)   # plots, materials, lights, view

shard = os.environ.get('DOME_SHARD', '').split()     # "start stop" -> this shard
n = TimeSliderGetNStates()
i0, i1 = [int(x) for x in shard] if len(shard) == 2 else (0, n)
i0, i1 = max(i0, 0), min(i1, n)
print('%d time states, capturing %d..%d into %s/sets' % (n, i0, i1 - 1, OUT))
if n <= 1:
  print('ONE state only: the CLI does not guess file series, so open a .visit list')
  print('  dir /b *.athdf.xdmf > mydataset.visit   (cmd), then open mydataset.visit')

t0 = time.time()
for t in range(i0, i1):
  d = os.path.join(OUT, 'sets', '%04d' % t)
  if os.path.exists(os.path.join(d, '_ok')): print('set %04d done already, skipping' % t); continue
  os.makedirs(d, exist_ok=True)
  SetTimeSliderState(t)
  sw = GetSaveWindowAttributes()
  sw.outputToCurrentDirectory = 0                    # the session's dir is someone else's
  sw.outputDirectory = d                             # every face lands in this set
  sw.family = 0                                      # bare front.png; the family counter is
  # per face NAME and does not reset per directory, so numbered faces drift under
  # resume (set 2 = 0001, set 3 = 0002 ...) and --suffix silently reads the wrong faces.
  # The directory already carries the time, so the counter buys nothing here.
  SetSaveWindowAttributes(sw)
  v = GetView3D()
  try: tv = float(GetAnnotationAttributes().time)
  except Exception: tv = float('nan')                # whatever VisIt shows in the corner
  Source(RIG)                                        # six faces, then it undoes itself
  with open(os.path.join(d, 'pose.txt'), 'w') as f:  # the archive lesson: record the camera
    f.write('state %d\ntime %.6g\nviewNormal %.6f %.6f %.6f\nviewUp %.6f %.6f %.6f\n'
            'focus %.6f %.6f %.6f\nparallelScale %.6f\nviewAngle %.6f\nperspective %d\n'
            'imageZoom %.6f\nimagePan %.6f %.6f\nrig %s\n'
            % (t, tv, v.viewNormal[0], v.viewNormal[1], v.viewNormal[2],
               v.viewUp[0], v.viewUp[1], v.viewUp[2], v.focus[0], v.focus[1], v.focus[2],
               v.parallelScale, v.viewAngle, v.perspective, v.imageZoom,
               v.imagePan[0], v.imagePan[1], RIG))
  open(os.path.join(d, '_ok'), 'w').write('%.1f\n' % (time.time() - t0))
  dt = (time.time() - t0) / (t - i0 + 1)
  print('set %04d ok, %.1f s/set, %.1f min to go' % (t, dt, dt * (i1 - t - 1) / 60.))
print('captured. Now stitch every set and encode: see README, "Dome movie"')
