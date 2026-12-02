#!/usr/local/bin/python
import numpy as np
import os, glob

AnnotationAtts = AnnotationAttributes() # Removing annotations
AnnotationAtts.axes3D.visible = 0
AnnotationAtts.axes3D.triadFlag = 0
AnnotationAtts.axes3D.bboxFlag = 0
AnnotationAtts.databaseInfoFlag = 0
AnnotationAtts.legendInfoFlag = 0
AnnotationAtts.userInfoFlag = 0
SetAnnotationAttributes(AnnotationAtts)

SaveWindowAtts = SaveWindowAttributes() # You may change these
SaveWindowAtts.outputToCurrentDirectory = 0
SaveWindowAtts.format = SaveWindowAtts.PNG  # BMP, CURVE, JPEG, OBJ, PNG, POSTSCRIPT, POVRAY, PPM, RGB, STL, TIFF, ULTRA, VTK, PLY, EXR
SaveWindowAtts.resConstraint = SaveWindowAtts.EqualWidthHeight  # NoConstraint, EqualWidthHeight, ScreenProportions
SaveWindowAtts.screenCapture = 0
SaveWindowAtts.quality = 80
SaveWindowAtts.stereo = 0 # Shouldn't be used, was broken for cubemaps
SetSaveWindowAttributes(SaveWindowAtts)

View3DAtts = View3DAttributes() # Enforce these 
View3DAtts.viewAngle = 90
View3DAtts.imagePan = (0, 0)
View3DAtts.imageZoom = 1
View3DAtts.perspective = 1

# Can't have camera-type lighting! Ambient is the easiest one! Object requires good scene construction!
light0 = LightAttributes()
light0.enabledFlag = 1
light0.type = light0.Object  # Ambient, Object, Camera
light0.direction = (0, 0, -1)
light0.color = (255, 255, 255, 255)
light0.brightness = 1
SetLight(0, light0)
light1 = LightAttributes()
light1.enabledFlag = 1
light1.type = light0.Ambient  # Ambient, Object, Camera
light1.direction = (0, 0, -1)
light1.color = (255, 255, 255, 255)
light1.brightness = 1
SetLight(1, light1)

# Directions for the different views
n = [np.array(View3DAtts.viewNormal)] ; u = [np.array(View3DAtts.viewUp)]; names =     ['top']
n.append(np.cross(n[0], u[0]))        ; u.append( u[0])                  ; names.append('right')
n.append(np.cross(n[1], u[1]))        ; u.append( u[1])                  ; names.append('bottom')
n.append(np.cross(n[2], u[2]))        ; u.append( u[2])                  ; names.append('left')
n.append(-u[0] )                      ; u.append( n[0])                  ; names.append('front')
n.append( u[0] )                      ; u.append(-n[0])                  ; names.append('back')

# Position, focus, parallel scale
s0 = -1*View3DAtts.parallelScale   # For some strange reason the opposite must be used
f0 = np.array(View3DAtts.focus)    # Will be recomputed in the loop
x  = f0 - s0*n[0]                  # Camera position, hidden parameter
View3DAtts.centerOfRotationSet = 1 # Not so much about interactor; it's about this
View3DAtts.centerOfRotation = tuple(x)

for iView in range(5, -1, -1): # Reverse loop, so it's back at the end
    View3DAtts.viewNormal    = tuple(n[iView])
    View3DAtts.viewUp        = tuple(u[iView])
    View3DAtts.focus         = tuple(x+s0*n[iView])
    SetView3D(View3DAtts)
    SaveWindowAtts.fileName = names[iView]
    SetSaveWindowAttributes(SaveWindowAtts)
    SaveWindow()

del Vie3DAtts
