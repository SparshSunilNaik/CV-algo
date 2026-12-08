# Algorithm

CV-algo measures objects that lie **on the same flat surface as a printed ArUco
marker of known size**. Everything is derived from image geometry; there is no
learned model and no guessed scale.

```
frame ─► (optional undistortion) ─► ArUco detection ─► edge-based corner refinement
      ─► homography image→plane (mm) ─► measurement (manual quad | 2 points | auto contour)
      ─► plane-space lengths, area, angles ─► overlay + JSON
```

Source map: `marker.py` (detection, refinement), `geometry.py` (homography,
plane mapping), `measurement.py` (measurements + per-frame pipeline),
`detection.py` (segmentation), `calibration.py` (undistortion), `overlay.py` /
`interface.py` (UI), `synthetic.py` / `evaluation.py` (testing).

## 1. Reference marker

* Dictionary `DICT_4X4_50`, id 0 by default; side length of the **black
  square** is the physical reference (default 50 mm, `--marker-size-mm`).
* `cv2.aruco.ArucoDetector` (OpenCV ≥ 4.7 API) finds the marker and returns its
  corners in the marker's own order: top-left, top-right, bottom-right,
  bottom-left. Because the order is tied to the printed pattern, not to the
  image, marker rotation is handled automatically.
* If several markers with the reference id are visible, the largest is used and
  a warning is shown. Other ids are ignored (and listed when the reference is
  missing, to diagnose a wrong `--marker-id`).

### Sub-pixel corner refinement

Corner accuracy dominates the final error (see §6), so OpenCV's window-based
`CORNER_REFINE_SUBPIX` output is refined further (`refine_corners_by_edges`):

1. For each marker side, 40 intensity profiles are sampled along the outward
   normal, staying inside the black border module and the white quiet zone.
2. A coarse edge position is the dark→bright mid-level crossing.
3. The final position integrates the normalised "darkness" over a ±2.5 px
   window around it. Blur (any point-spread function) conserves this area, so
   the integral equals the distance from the window start to the edge, with no
   pixel-phase bias. (The interpolated crossing alone errs by up to ~0.08 px
   depending on where the edge falls inside a pixel; on nearly axis-aligned
   edges that bias does not average out and tilts the fitted line.)
4. A total-least-squares line is fitted per side (one outlier-rejection pass)
   and adjacent lines are intersected.
5. If anything looks unreliable (too few profiles, corner moves > 2 px) the
   OpenCV corners are kept.

On synthetic images the median corner error went from ~0.2 px
(`CORNER_REFINE_SUBPIX`, which also has a systematic inward bias of
0.1–0.17 px) to below 0.02 px.

## 2. Plane coordinate system and homography

The plane frame is attached to the marker: origin at marker corner 0, +X along
its top edge, +Y along its left edge, units in mm. The four correspondences

```
corner_px[0..3]  ↔  (0,0), (s,0), (s,s), (0,s)        s = marker side in mm
```

define the homography `H` (image → plane) with the **normalised DLT**
(Hartley normalisation of both point sets, SVD of the 8×9 system,
de-normalisation). Degeneracy checks:

* fewer than 4 points, NaN/inf, coincident or (nearly) collinear triples →
  `GeometryError`;
* rank deficiency (8th singular value ≈ 0) → `GeometryError`;
* marker quad not convex, or side < 12 px → mapping refused.

Mapping a point is `p_plane = H · [x, y, 1]ᵀ` followed by division by the third
coordinate. Points on or beyond the plane's vanishing line (third coordinate
≈ 0 or of mixed sign within one measurement) are rejected rather than
producing absurd numbers.

**Why not a single px/mm factor?** Under perspective the scale changes across
the image (a tilted table is foreshortened more at the far edge). The
homography models that exactly for a plane; a global factor would only be right
for a fronto-parallel view.

Quality signals shown in the UI/JSON: marker side in pixels (warning below
40 px), perspective ratio of the shortest/longest marker side (warning below
0.6), local mm/px at the marker (√|det J| of the homography Jacobian), and
the *extrapolation factor*: how far a measured point is from the marker centre
in marker widths (warning above 6).

## 3. Measurement modes

### Manual four-corner (dependable fallback)

1. The user clicks 4 corners. They are re-ordered by angle around their
   centroid (so any click order, even a crossing one, gives a simple polygon)
   and rotated to start at the visually top-left point.
2. The quad must be convex with area ≥ 50 px² in the image.
3. All four points are mapped onto the plane; the plane quad must be convex.
4. Reported: the four side lengths, **width = mean(top, bottom)**, **height =
   mean(left, right)**, area (shoelace on the plane), perimeter and the four
   interior angles. If any angle deviates from 90° by > 5°, the shape is
   flagged as non-rectangular.

### Two-point distance

Both points are mapped to the plane and the Euclidean distance in mm is
reported. Points < 2 px apart are rejected.

### Automatic (ambiguous by design)

1. Grayscale + Gaussian blur.
2. Segmentation (`--detect-method`, tunable live with **T**):
   * `otsu` (default): global Otsu threshold; polarity chosen so that the class
     dominating the image border is background (works for dark-on-light and
     light-on-dark);
   * `adaptive`: local Gaussian adaptive threshold;
   * `canny`: edges → dilate → fill closed outlines → erode;
   * `saturation`: Otsu on HSV saturation (colourful objects on white/grey).
3. Morphological close then open (elliptical kernel).
4. External contours; rejected if smaller than `min_area_frac` of the frame,
   larger than 60 % of it, touching the image border (probably cut off), or
   **overlapping the marker exclusion zone** (the marker square expanded by
   45 % of its side on the plane, projected back into the image). Objects that
   touch the marker are rejected rather than clipped, so a truncated outline is
   never reported as a full object.
5. Every contour point is mapped to the plane and `cv2.minAreaRect` is computed
   **on the plane**, so the reported width/height are rectified, not an
   image-space bounding box. Width = longer side. Area is the plane polygon
   area; *rectangularity* = area / (w·h) flags non-rectangular silhouettes.
6. Candidates are sorted by area; the largest is selected unless the user
   clicks inside another one.

Contour boundary: `findContours` returns the centres of the outermost
foreground pixels, so in theory the edge lies ~0.5 px further out. On the
development scenes (seeds 0–99), however, blur plus a global threshold already
shifted the boundary outward (+0.2–0.6 % size bias), and adding 0.5 px made it
worse (+1.2–1.9 %). The default offset is therefore 0 (parameter
`boundary_offset_px`); this was decided on development seeds only.

## 4. Lens distortion and calibration

A homography is exact only for an ideal pinhole camera. Radial distortion
bends straight lines, so points far from the image centre map to the wrong
place. `scripts/calibrate_camera.py` estimates intrinsics and distortion from
chessboard views (`cv2.calibrateCamera`) and stores them as JSON (format in
`calibration.py`). With `--calibration`, every frame is undistorted with a
cached `initUndistortRectifyMap` before detection, keeping the same camera
matrix so pixel scale is preserved. Calibrations are rescaled to other
resolutions of the same aspect ratio; a different aspect ratio is refused.

Without calibration the system still works; typical laptop webcams have mild
distortion, and keeping the marker and object near the image centre limits the
error. `tests/test_measurement.py::test_lens_distortion_and_calibration` shows
the effect on a strongly distorted synthetic image.

## 5. Live pipeline and state machine

Each displayed frame is processed from scratch: undistort → detect marker →
build mapping → measure for the current mode and current points. If the marker
is missing the measurement list is empty and a full-width red banner is drawn,
so a stale value is never displayed. Clicked points are stored in image
coordinates; if the camera or object moves they no longer match, so freezing
the frame (**SPACE**) before clicking is recommended. The key/mouse handling is
isolated in `AppState` (see `interface.py`) and unit-tested.

## 6. Error model ("rough ±")

`PlaneMapping.length_uncertainty_mm` combines (a) the localisation noise of the
two end points (1 px for clicks, 0.7 px for contours) times the local mm/px at
each end, and (b) a relative scale error from marker-corner noise
(0.3 px·√2 / marker side). It ignores distortion, non-coplanarity, print
error and segmentation mistakes, so it is a **lower bound**, not a guarantee.

Error grows with:
* **small marker in the image** – a corner error of δ px on a marker of S px
  gives a relative scale error of order δ/S;
* **distance from the marker** – the perspective part of the homography is
  estimated from a small patch, so its error is amplified when extrapolating;
* **steep viewing angles** – fewer pixels per mm along the foreshortened axis.

## 7. Synthetic test bench

`synthetic.py` renders scenes with a virtual pinhole camera (focal length,
distance, pitch/yaw/roll) looking at the plane Z = 0. The plane→image
homography is `H = K [r1 r2 t]`, so marker and objects are exactly coplanar
and their image corners are known. Rendering is 3× supersampled and
box-filtered, then optionally distorted (exact inverse mapping via
`undistortPoints`), blurred, noised, shaded by an illumination gradient and
JPEG-compressed.

`evaluation.py` runs the full pipeline on random scenes. **Seeds 0–99 are the
development set; every reported number uses held-out seeds ≥ 1000.** See the
README for the current table.
