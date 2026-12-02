#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run fishcubeIt.py against a mock VisIt, twice, orbiting in between, and demand
(a) the second set of cameras follows the NEW view and (b) nothing else in the
session was clobbered.

The bugs this catches, both from the same habit:
* reading state with XXXAttributes(). That is a CONSTRUCTOR, and the VisIt
  GUI/CLI Python session is persistent between runs, so it returns values left
  over from an earlier run rather than the live ones. Only Get* is a query. The
  mock makes every constructor raise, so the rule is enforced, not remembered.
* pushing a fresh XXXAttributes() with a few fields set. That resets every field
  the script does not name - which is how background colours, legends, clip
  planes and lights snap back to defaults. The mock keeps every other field, so
  a default push makes them vanish and the assertions below shout.
Nested attributes (annotation.axes3D) are shared between two reads on purpose:
that is the pessimistic case, and it forces the script to snapshot with deepcopy.
"""
import copy, sys

class A:                                     # stands in for any VisIt attributes object
  def __init__(s, **kw): s.__dict__.update(kw)
  def __getattr__(s, k):                     # nested atts, or enum constants (PNG, Ambient)
    if k.startswith('__'): raise AttributeError(k)      # keep copy/pickle protocols sane
    s.__dict__[k] = v = A(); return v

VIEW, ANN, SW, LIGHT, SAVED, NAME = {}, {}, {}, [{}, {}], [], ['']
HOME_VIEW = dict(viewNormal=(0., 1., 0.), viewUp=(0., 0., 1.), focus=(1., 2., 3.),
                 parallelScale=7.5, viewAngle=15., imagePan=(0, 0), imageZoom=1.,
                 perspective=1, centerOfRotationSet=0, centerOfRotation=(0, 0, 0))
HOME_ANN = dict(backgroundType=2, backgroundColor3=(0.1, 0.2, 0.4), legendInfoFlag=1,
                userInfoFlag=1, axes3D=A(visible=1, triadFlag=1, bboxFlag=1))
HOME_SW = dict(fileName='untitled', format=0, resConstraint=0, quality=100, EqualWidthHeight=3)
HOME_LIGHT = [dict(type=0, brightness=.5, direction=(1, 1, 1), enabledFlag=1),
              dict(type=1, brightness=.5, direction=(0, 0, 1), enabledFlag=1)]

def _get(state): return A(**dict(state))
def _set(state, a): state.clear(); state.update({k: v for k, v in a.__dict__.items()})

def GetView3D(): return _get(VIEW)
def SetView3D(a): _set(VIEW, a)
def GetAnnotationAttributes(): return _get(ANN)
def SetAnnotationAttributes(a): _set(ANN, a)
def GetSaveWindowAttributes(): return _get(SW)
def SetSaveWindowAttributes(a): _set(SW, a); NAME[0] = getattr(a, 'fileName', '')
def GetLight(i): return _get(LIGHT[i])
def SetLight(i, a): _set(LIGHT[i], a)
def SaveWindow(): SAVED.append((NAME[0], tuple(map(float, VIEW['viewNormal'])),
                                tuple(map(float, VIEW['viewUp']))))

def _forbidden(name):
  def boom(*a, **k):
    raise RuntimeError('%s() is a constructor, not a query: the session is persistent, '
                       'read live state with Get*' % name)
  return boom
View3DAttributes = AnnotationAttributes = SaveWindowAttributes = LightAttributes = _forbidden('XxxAttributes')

def setup(view_normal):                       # a fresh session, then the user orbits
  VIEW.clear(); ANN.clear(); SW.clear(); del SAVED[:]
  # deep copy, else one nested axes3D object would be shared between sessions and
  # the script's snapshot would alias the very thing it is trying to save
  for d, h in ((VIEW, HOME_VIEW), (ANN, HOME_ANN), (SW, HOME_SW)): d.update(copy.deepcopy(h))
  for i, h in enumerate(HOME_LIGHT): LIGHT[i].clear(); LIGHT[i].update(h)
  VIEW['viewNormal'] = view_normal

def run(path):
  exec(compile(open(path).read(), path, 'exec'), globals().copy())
  return [(n, tuple(v)) for n, v, _ in SAVED]

if __name__ == '__main__':
  p = sys.argv[1] if len(sys.argv) > 1 else 'fishcubeIt.py'
  setup((0., 1., 0.)); north = run(p)                          # run 1: looking north
  setup((1., 0., 0.)); east = run(p)                           # orbit, run 2: looking east
  print('looked north -> front viewNormal %s' % (dict(north)['front'],))
  print('looked east  -> front viewNormal %s' % (dict(east)['front'],))
  assert [n for n, _ in east] == ['front', 'right', 'back', 'left', 'top', 'bottom'], 'face order/names'
  f2 = dict(east)['front']
  assert abs(f2[0] - 1.) < 1e-6 and abs(f2[1]) < 1e-6, \
    'BUG: front still points where a previous run looked, so set 2 repeats set 1'
  for name, n in east:
    assert abs(sum(v * v for v in n) - 1) < 1e-6, f'{name} look direction not normalised'
  assert VIEW['viewNormal'] == (1., 0., 0.) and VIEW['focus'] == (1., 2., 3.), 'leave the view alone'
  assert VIEW['viewAngle'] == 15. and VIEW['parallelScale'] == 7.5, 'restore viewAngle/parallelScale'
  assert ANN['backgroundType'] == 2 and ANN['backgroundColor3'] == (0.1, 0.2, 0.4), \
    'BUG: your background settings were reset by a fresh default attribute object'
  assert ANN['userInfoFlag'] == 1 and ANN['axes3D'].visible == 1, \
    'annotation flags must be restored, nested ones too (deepcopy the snapshot)'
  assert SW['fileName'] == 'untitled' and SW['quality'] == 100, 'save options must be restored'
  assert LIGHT[0]['direction'] == (1, 1, 1) and LIGHT[1]['type'] == 1, 'lights must be restored'
  print('OK: %s follows the live view and leaves all other VisIt state alone' % p)
