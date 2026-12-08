# Limitations and accuracy

**Read this before trusting a number.** CV-algo is a teaching/utility tool, not a
certified measuring instrument.

## What has and has not been validated

* **Validated:** the complete pipeline on *synthetic* images whose geometry is
  known exactly (see the README table and `tests/`). These results show the
  algorithm is implemented correctly and how it degrades with noise, blur, tilt
  and distance. They are **not** real-world accuracy figures.
* **Not validated:** measurements of physical objects with a physical webcam.
  During development no camera was used, so no real-world error has been
  measured. Do not quote any accuracy percentage for real use until you have
  compared against a ruler or calipers yourself (a protocol is below).

## Why a single webcam needs a reference marker

A camera projects 3-D space onto a 2-D image and loses depth. A 10 cm object
at 50 cm and a 20 cm object at 1 m produce the same image. Focus, autofocus
state or "how big it looks" cannot resolve this. Some known physical length in
the scene is required. The printed marker provides it: its four corners have
known positions on its plane, which fixes the image↔plane mapping (a
homography), including scale.

## Coplanarity is required

The homography is valid **only for points on the marker's plane**. Put the
marker flat on the same surface as the object, and measure features lying on
that surface.

* An object's **top face** is above the table by its thickness. Measured with
  the marker on the table, the top face is closer to the camera and appears
  larger. For a camera ~50 cm above, a 2 cm thick book's top face is
  overestimated by roughly 2/50 = 4 %. Lay the marker on the face you measure,
  or measure thin objects.
* **3-D objects** (boxes, mugs, bottles): the automatic mode measures the
  *silhouette*, which includes visible side faces and is not the size of any
  physical face. Volume, height and depth cannot be measured with one marker
  and one view.
* A sheet that is not flat (curled paper, a marker taped over a fold) breaks
  the plane assumption.

## Perspective

The homography corrects perspective exactly for a perfect plane and an ideal
camera, which is why tilted views still give correct sizes in the synthetic
tests. In practice, steep angles reduce the pixels per millimetre along the
foreshortened direction and amplify corner errors. Prefer a view within about
30–40° of head-on. The UI warns when the marker looks strongly foreshortened.

## Lens distortion

Webcam lenses bend straight lines (usually barrel distortion), mostly near the
image edges. The homography assumes no distortion. Errors grow for objects
and markers near the frame border. Mitigations: keep things near the centre,
or calibrate (`scripts/calibrate_camera.py`) and pass `--calibration`.

## Distance from the marker

The marker is small, so its corner errors are magnified when measuring far
from it. Keep objects within a few marker widths. The UI warns beyond
6 marker widths. Use a larger marker (e.g. `--size-mm 100`) for larger
scenes.

## Image quality and segmentation

* **Blur / motion / low light / noise** degrade corner localisation and
  contour edges. Hold the camera still, use good diffuse light, and freeze the
  frame (SPACE) before clicking.
* **Shadows, reflections, low contrast, textured or cluttered backgrounds**
  break the automatic mode. Touching objects merge into one contour. An object
  touching the marker or the image border is deliberately rejected. The
  automatic mode is labelled *ambiguous* in the UI for these reasons. When in
  doubt use the manual mode, where you decide where the corners are.
* **Rounded or soft corners:** manual corner clicks on rounded objects are
  subjective. The automatic minimum-area rectangle is better defined there.

## Print scale

Printers and PDF viewers often rescale ("Fit to page"). A 3 % shrink makes
every measurement 3 % too large. Print the PDF at 100 % / Actual size,
**measure the printed black square with a ruler**, and pass that value with
`--marker-size-mm`. A worn, glossy or wrinkled print also hurts detection.

## Rough uncertainty shown in the UI

The "±" value models only pixel-level noise (≈1 px per click, 0.7 px per
contour point, 0.3 px per marker corner). It is a lower bound. It excludes
distortion, coplanarity violations, print error and segmentation mistakes.

## Not a metrology system

No traceable calibration, no certified uncertainty, no temperature or material
considerations. Do not use it for safety-critical, legal, medical, commercial
trade or engineering-tolerance decisions.

## Suggested physical validation protocol

1. Print the marker, verify its size with a ruler, and note the true value.
2. Choose 5–10 flat rectangular objects (cards, sticky notes, printed
   rectangles) and measure them with a ruler/calipers.
3. For each, capture views at roughly 0°, 20° and 40° tilt, object 1–4 marker
   widths from the marker, near the image centre and near an edge.
4. Record manual and automatic results (S saves JSON) and compute the relative
   error per dimension. Report the median and the worst case, not the best.
