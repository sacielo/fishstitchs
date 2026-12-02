#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
""" domeMovie.py + the README movie loop, tested without VisIt.

`visit` is not importable here, so a fake module stands in for the render: its
Source() writes six plausible face PNGs wherever the save-window attributes point.
That is enough to pin the four things that actually break a long capture:

* shard bounds and per-set directories (the resume unit and the parallel unit);
* `family = 0`, i.e. bare front.png - because VisIt's family counter is per face
  NAME and does not reset per directory, so numbered faces drift under resume and
  `--suffix` then silently reads the wrong faces;
* the `_ok` marker, so a re-run skips finished sets;
* the pose sidecar, the only record the camera ever gets.

Then it runs the real CLI into a nested directory that does not exist yet, which is
what the README's stitch loop does on every movie run (PIL will not create it).
"""
import os
import shutil
import subprocess
import sys
import types

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out', 'test_movie_run')
FACES = ['front', 'right', 'back', 'left', 'top', 'bottom']
STATES = 6


def make_fake_visit(saved, state):
  """A stand-in for the pieces of VisIt's Python module that domeMovie.py touches."""
  m = types.ModuleType('visit')
  m.TimeSliderGetNStates = lambda: STATES
  m.SetTimeSliderState = lambda t: (state.__setitem__('t', t), 1)[1]
  m.GetView3D = lambda: types.SimpleNamespace(
      viewNormal=(-0.4, 0.3, -0.8), viewUp=(0.2, 0.9, 0.3), focus=(1., 2., 3.),
      parallelScale=150., viewAngle=30., perspective=1, imageZoom=1.0, imagePan=(0., 0.))
  m.SetView3D = lambda v: None
  m.GetAnnotationAttributes = lambda: types.SimpleNamespace(time=1.5 * state['t'])
  m.GetSaveWindowAttributes = lambda: types.SimpleNamespace(
      outputToCurrentDirectory=1, outputDirectory='', family=0, fileName='')
  m.SetSaveWindowAttributes = lambda a: saved.update(dir=a.outputDirectory, family=a.family)
  m.RestoreSession = lambda f: state.__setitem__('session', f)
  m.Source = lambda path: emit_saved_faces(path, saved, state)
  return m


def emit_saved_faces(path, saved, state):
  """Stand in for fishcubeIt.py: honour the attributes we were given, like VisIt does."""
  assert path == 'fishcubeIt.py', path          # the default DOME_RIG, unedited
  for i, name in enumerate(FACES):
    k = 0 if not saved['family'] else state['count'].get(name, 0) + 1
    state['count'][name] = k
    state['emitted'] = state.get('emitted', 0) + 1
    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    im = np.zeros((256, 256, 3), np.float32)
    im[..., 0] = 255 * (i + 1) / 6.                      # which face
    im[..., 1] = 255 * x / 255.
    im[..., 2] = 255 * (1 - y / 255.) * (1 + state['t']) / (STATES + 1)   # time
    Image.fromarray(im.astype(np.uint8)).save(
        '%s/%s%s.png' % (saved['dir'], name, '' if not saved['family'] else '%04d' % k))


def capture(env):
  os.environ.update(env)
  src = open(os.path.join(HERE, 'domeMovie.py')).read()
  exec(compile(src, 'domeMovie.py', 'exec'), {'__name__': '__main__'})


def test_dome_movie():
  saved, state = {'dir': '', 'family': 0}, {'t': 0, 'session': '', 'count': {}}
  sys.modules['visit'] = make_fake_visit(saved, state)
  shutil.rmtree(OUT, ignore_errors=True)
  cwd = os.getcwd(); os.chdir(HERE)
  try:
    env = {'DOME_OUT': OUT, 'DOME_SESSION': 'movie.session', 'DOME_SHARD': '1 4'}
    capture(env)
    sets = sorted(os.listdir(os.path.join(OUT, 'sets')))
    assert sets == ['0001', '0002', '0003'], sets        # shard bounds, dir per state
    assert state['session'] == 'movie.session'
    for s in sets:
      d = os.path.join(OUT, 'sets', s)
      pngs = sorted(f for f in os.listdir(d) if f.endswith('.png'))
      assert pngs == sorted(n + '.png' for n in FACES), pngs   # family = 0, no drift
      assert os.path.exists(os.path.join(d, '_ok'))
      pose = open(os.path.join(d, 'pose.txt')).read()
      assert 'viewNormal' in pose and 'viewAngle 30' in pose
      assert 'state %d' % int(s) in pose
    times = [open(os.path.join(OUT, 'sets', s, 'pose.txt')).read() for s in sets]
    assert ['time 1.5' in times[0], 'time 4.5' in times[2]] == [True, True]
    print('capture OK: shard 1..3, 6 bare faces per set, _ok markers, pose per state')

    made = state['emitted']
    capture(env)                                        # resume
    assert state['emitted'] == made, 'a finished set was rendered again'
    print('resume OK: %d faces emitted before and after, a second run adds none' % made)

    out = os.path.join(OUT, 'domes', 'deep', '0001.png')  # the README loop's -o
    r = subprocess.run([sys.executable, os.path.join(HERE, 'fishstitch.py'),
                        '-i', os.path.join(OUT, 'sets', '0001'), '-W', '64', '-o', out],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert Image.open(out).size == (64, 64)
    print('stitch OK: -o into a directory that did not exist (%s)' % os.path.relpath(out, HERE))
  finally:
    os.chdir(cwd)


if __name__ == '__main__':
  test_dome_movie()
