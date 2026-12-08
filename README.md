# CV-algo — real-world object measurement with a laptop webcam

**Website and in-browser demo: https://sparshsunilnaik.github.io/CV-algo/**

Measure the width, height, area and straight-line distances of **flat objects**
using an ordinary webcam and a printed **ArUco reference marker** of known size.
Classical computer vision only: OpenCV + NumPy, fully offline, no cloud, no
model downloads.

![Annotated synthetic example: a credit-card-sized object measured at 85.7 × 54.0 mm (true 85.60 × 53.98 mm) on a tilted view](examples/sample/scene_tilted_manual_result_annotated.png)

*Synthetic example (true size 85.60 × 53.98 mm, camera tilted 32°). Produced by `python examples/demo.py`.*

## How it works (one paragraph)

The four corners of the marker, whose physical size you know, define a
**homography** between the image and the marker's plane in millimetres. Any
image point on that plane can then be mapped to physical coordinates, with
perspective corrected. Lengths and areas are computed in that rectified plane,
never from raw pixel distances. Details: [docs/ALGORITHM.md](docs/ALGORITHM.md).
Assumptions and failure modes: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

> **Key assumption:** the marker and the measured object lie on the **same flat
> surface**. A single camera cannot measure arbitrary 3-D dimensions.

## Quick start

```bash
git clone https://github.com/SparshSunilNaik/CV-algo.git
cd CV-algo
python -m venv .venv
```

Activate the environment:

| OS | Command |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (cmd) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

Then:

```bash
python -m pip install -r requirements.txt
python main.py --camera 0 --marker-size-mm 50
```

Requirements: Python ≥ 3.9 and **one** OpenCV wheel, `opencv-contrib-python`
4.8 or newer (tested with 5.1.0 on Python 3.14 / Windows 11). If you already
have `opencv-python` installed in the same environment, uninstall it first.
Two OpenCV wheels conflict.

## Full workflow

### 1. Print the reference marker

```bash
python scripts/generate_marker.py --size-mm 50 --id 0 --out markers
```

This writes a vector **PDF** (exact physical scale) and a 300-dpi PNG preview.
Print the PDF at **100 % / "Actual size"** (disable "Fit to page"), then measure
the black square with a ruler. If it is not exactly 50 mm, pass the measured
value, e.g. `--marker-size-mm 49.4`. The sheet includes a 50 mm reference ruler
for this check.

### 2. Measure live

```bash
python main.py --camera 0 --marker-size-mm 50
python main.py --camera 1 --width 1920 --height 1080 --mode manual   # other camera / resolution
python main.py --list-cameras                                          # find camera indices
```

Lay the marker flat next to the object (same surface, not touching it), fully
visible, ideally near the image centre.

| Key | Action |
|---|---|
| `A` | automatic detection (click an outline to select it) |
| `M` | manual four-corner measurement: click corners clockwise from top-left |
| `D` | two-point distance |
| `C` | clear the selection |
| `U` / right-click / Backspace | undo last point |
| `SPACE` | freeze / unfreeze the frame (recommended before clicking) |
| `T` | detection-tuning sliders (method, blur, Canny, morphology, min area, marker margin) |
| `S` | save annotated screenshot + raw frame + JSON to `results/` |
| `H` | show / hide key legend |
| `Q` / `ESC` | quit |

The side panel shows the mode, marker status and size, scale (mm/px), width and
height in mm and cm, area, a rough pixel-noise uncertainty, warnings and FPS.
If the marker is lost, the measurement disappears and a red banner says so.
Stale values are never shown.

### 3. Measure an image or a video (no webcam needed)

```bash
python examples/generate_samples.py                      # synthetic test images with ground truth
python main.py --image examples/sample/scene_tilted.png  # interactive window on a still image
python main.py --image examples/sample/scene_tilted.png --no-gui --mode auto
python main.py --image photo.jpg --no-gui --mode manual --points "410,220;690,240;680,420;400,400"
python main.py --image photo.jpg --no-gui --mode distance --points "100,200;400,260"
python main.py --video clip.mp4 --mode auto               # prerecorded footage (freezes on last frame)
```

`--no-gui` prints a JSON summary, writes `<stem>.json` and
`<stem>_annotated.png` to `--output-dir` (default `results/`), and exits with code
0 (measured), 3 (no valid measurement, e.g. marker not found), 1 (bad input) or
2 (camera error).

### 4. End-to-end demo and evaluation

```bash
python examples/demo.py                 # render samples, measure them, compare with ground truth
python examples/evaluate_synthetic.py   # error statistics on held-out synthetic scenes
```

### 5. Run the tests

```bash
python -m pytest -q
```

### 6. Optional: camera calibration

Improves accuracy near the image edges by removing lens distortion.

```bash
python scripts/calibrate_camera.py --camera 0 --board 9x6 --square-mm 25 --out calibration.json
python main.py --camera 0 --calibration calibration.json
```

Use a printed chessboard (`--board` counts *inner* corners). Press SPACE to
capture 15–25 varied views, then C to calibrate. `--images "dir/*.png"`
calibrates from photos instead. Calibrate at the resolution you measure at.

## Output format (JSON)

```jsonc
{
  "software": {"name": "cv-algo", "version": "0.1.0", "opencv": "5.1.0"},
  "source": "camera 0",
  "timestamp": "2026-12-08T15:28:03",
  "mode": "manual",                       // auto | manual | distance
  "status": "ok",                         // ok | no_marker | invalid_geometry | waiting | invalid_selection | no_objects
  "message": "Manual 4-corner measurement",
  "warnings": [],
  "marker": {"id": 0, "size_mm": 50.0, "side_px": 109.3, "mm_per_px_at_marker": 0.459,
             "corners_px": [[...], ...], "homography_image_to_plane": [[...], ...]},
  "measurements": [{
    "kind": "rectangle",                  // rectangle | distance | object
    "width_mm": 85.65, "height_mm": 54.0, "width_cm": 8.565, "height_cm": 5.4,
    "area_mm2": 4625.0, "area_cm2": 46.25, "perimeter_mm": 279.3,
    "sides_mm": [...], "angles_deg": [...],
    "approx_uncertainty_mm": 0.8,         // pixel-noise lower bound, see LIMITATIONS
    "image_points_px": [...], "plane_points_mm": [...], "warnings": []
  }],
  "calibration_applied": false,
  "disclaimer": "Planar measurement relative to an ArUco marker ..."
}
```

Width/height conventions: manual mode, width = mean of the visually top and
bottom edges. Automatic mode, width = the longer side of the minimum-area
rectangle on the plane.

## Accuracy: what is and is not known

**Synthetic, held-out scenes only.** These are images rendered with exactly known
geometry (seeds ≥ 1000, never used during development). They show the algorithm
works and how it degrades; they are **not real-world accuracy**. Relative error
per dimension, 40 scenes per difficulty (`python examples/evaluate_synthetic.py`):

| difficulty | mode | recall | dims | mean % | median % | p95 % | max % | bias % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ideal | manual | 1.000 | 146 | 0.030 | 0.018 | 0.108 | 0.201 | 0.005 |
| ideal | manual +1px clicks | 1.000 | 146 | 0.719 | 0.509 | 1.818 | 4.120 | 0.026 |
| ideal | auto | 1.000 | 146 | 0.278 | 0.221 | 0.770 | 1.684 | 0.231 |
| moderate | manual | 1.000 | 140 | 0.091 | 0.054 | 0.293 | 0.629 | -0.009 |
| moderate | manual +1px clicks | 1.000 | 140 | 0.973 | 0.722 | 2.950 | 4.953 | 0.215 |
| moderate | auto | 1.000 | 140 | 0.386 | 0.272 | 0.961 | 2.106 | 0.337 |
| hard | manual | 1.000 | 148 | 0.150 | 0.115 | 0.384 | 0.580 | 0.012 |
| hard | manual +1px clicks | 1.000 | 148 | 1.049 | 0.751 | 3.152 | 6.067 | 0.161 |
| hard | auto | 1.000 | 148 | 0.499 | 0.382 | 1.297 | 2.492 | 0.407 |

With exact corners, the remaining error is marker-corner localisation and is small. With realistic 1 px click noise, the click accuracy dominates, especially for small objects. The automatic mode shows a small positive size bias (+0.2 to +0.4 %) from blur and global thresholding.

*ideal*: frontal, clean. *moderate*: tilt ≤ 30°, noise σ ≤ 2, slight blur.
*hard*: tilt ≤ 45°, noise σ 1.5–4, blur, JPEG, uneven lighting. "manual" uses
the true corners; "+1px clicks" adds Gaussian click noise; "auto" segments
the objects itself. "bias" is the mean signed error.

**Physical-world accuracy has not been measured yet.** No marker or reference
objects were available while this was built. A live webcam was opened
(1280×720, ~15 FPS with the full pipeline) but no physical object was measured.
Expect real errors to be larger than the synthetic ones: print scale, lens
distortion, focus, lighting, and objects not exactly on the marker plane all add
error. Validate with a ruler before relying on it. A protocol is in
[docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Tips for good measurements

* Use a marker that appears ≥ 80–100 px wide in the image. A bigger marker gives better results.
* Keep the object within a few marker widths of the marker, both near the image centre.
* View the surface as head-on as practical (< 30–40° tilt).
* Diffuse light, plain contrasting background, no shadows across edges.
* Freeze the frame (SPACE) before clicking corners.
* Thick objects: the marker must be on the *same plane* as the face you measure.

## Repository layout

```
main.py                     CLI entry point (python main.py --help)
src/cv_algo/
  marker.py                 ArUco detection + edge-based sub-pixel corner refinement
  geometry.py               normalised DLT homography, plane mapping, quality metrics
  measurement.py            quad / distance / contour measurements, per-frame pipeline
  detection.py              automatic segmentation (Otsu / adaptive / Canny / saturation)
  camera.py                 webcam / video / image sources with explicit errors
  calibration.py            calibration JSON, undistortion, chessboard calibration
  interface.py              OpenCV window, keyboard/mouse state machine
  overlay.py                drawing of overlays and side panel
  export.py                 JSON + PNG output
  printable.py              vector-PDF / PNG marker sheet
  synthetic.py              physically consistent synthetic scene renderer
  evaluation.py             accuracy evaluation on synthetic scenes
  cli.py                    argument parsing
scripts/generate_marker.py  print-ready marker sheet
scripts/calibrate_camera.py optional chessboard calibration
examples/                   sample generator, demo, evaluation, generated samples
tests/                      pytest suite (synthetic images, no camera needed)
docs/ALGORITHM.md           method details
docs/LIMITATIONS.md         assumptions, error sources, validation protocol
```

## Troubleshooting

* **"Could not open camera"**: try `--camera 1`, `--list-cameras`, or
  `--backend msmf` / `dshow` (Windows), `v4l2` (Linux), `avfoundation` (macOS).
  Check OS camera privacy permissions and close other apps using the camera.
* **"requested 1280x720, camera delivers 640x480"**: the camera does not support
  that mode; the app continues at the delivered resolution.
* **Marker never detected**: check `--marker-id` / `--dictionary` (the message
  lists other visible ids), improve lighting, reduce glare, move closer.
* **`module 'cv2' has no attribute 'aruco'`**: you have `opencv-python` without
  contrib, or two OpenCV wheels. Run
  `python -m pip uninstall -y opencv-python opencv-contrib-python` then
  `python -m pip install -r requirements.txt`.

## Not included (deliberately)

The optional ML segmentation (e.g. YOLO) was **not** implemented, to keep the MVP
dependency-light and fully tested. It would only replace the segmentation step.
Physical scale would still come from the marker.

## License

MIT, see [LICENSE](LICENSE).
