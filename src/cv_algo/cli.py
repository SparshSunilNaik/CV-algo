"""Command-line entry point (``python main.py ...``)."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .calibration import Calibration, CalibrationError, Undistorter
from .camera import BACKENDS, CameraError, FrameSource, list_cameras
from .detection import METHODS, DetectionParams
from .export import build_record, save_result
from .marker import DEFAULT_DICTIONARY, DEFAULT_MARKER_ID, MarkerDetector, available_dictionaries
from .measurement import MeasurementPipeline, Mode
from .overlay import compose

EPILOG = """examples:
  python main.py --camera 0 --marker-size-mm 50                 live webcam (automatic mode)
  python main.py --camera 0 --mode manual --width 1920 --height 1080
  python main.py --image examples/sample/scene_tilted.png          interactive on a still image
  python main.py --image examples/sample/scene_tilted.png --no-gui --mode auto
  python main.py --image scene.png --no-gui --mode manual --points "410,220;690,240;680,420;400,400"
  python main.py --video clip.mp4 --mode auto                   prerecorded footage
  python main.py --list-cameras

keys in the window: A auto | M manual | D distance | C clear | U undo | SPACE freeze |
                    T tuning | S save | H help | Q/ESC quit
exit codes: 0 ok, 1 usage/input error, 2 camera error, 3 (--no-gui) no valid measurement"""


def parse_points(s: str) -> list[tuple[float, float]]:
    try:
        pts = [tuple(float(v) for v in p.split(",")) for p in s.replace(" ", "").split(";") if p]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"bad --points {s!r}: {e}") from e
    if any(len(p) != 2 for p in pts):
        raise argparse.ArgumentTypeError("--points must look like 'x1,y1;x2,y2;...'")
    return pts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="main.py", description="Measure planar objects with a webcam and a printed ArUco marker.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    src.add_argument("--image", help="measure a still image instead of the webcam")
    src.add_argument("--video", help="measure a video file instead of the webcam")
    ap.add_argument("--width", type=int, default=1280, help="requested capture width (default 1280)")
    ap.add_argument("--height", type=int, default=720, help="requested capture height (default 720)")
    ap.add_argument("--backend", default="auto", choices=list(BACKENDS), help="OpenCV capture backend")
    ap.add_argument("--marker-size-mm", type=float, default=50.0,
                    help="measured side of the printed black marker square in mm (default 50)")
    ap.add_argument("--marker-id", type=int, default=DEFAULT_MARKER_ID, help="reference marker id (default 0)")
    ap.add_argument("--dictionary", default=DEFAULT_DICTIONARY, help=f"ArUco dictionary (default {DEFAULT_DICTIONARY})")
    ap.add_argument("--mode", default="auto", choices=[m.value for m in Mode], help="initial mode (default auto)")
    ap.add_argument("--calibration", help="camera calibration JSON (from scripts/calibrate_camera.py)")
    ap.add_argument("--detect-method", default="otsu", choices=METHODS, help="automatic segmentation method")
    ap.add_argument("--min-area-frac", type=float, default=DetectionParams.min_area_frac,
                    help="ignore objects smaller than this fraction of the frame")
    ap.add_argument("--output-dir", default="results", help="where S / --no-gui write PNG + JSON (default results)")
    ap.add_argument("--no-gui", action="store_true", help="with --image: measure once, save, print JSON, exit")
    ap.add_argument("--points", type=parse_points,
                    help="with --no-gui: image points 'x,y;x,y;...' (4 for manual, 2 for distance)")
    ap.add_argument("--select", type=parse_points, help="with --no-gui --mode auto: 'x,y' inside the object to report")
    ap.add_argument("--loop", action="store_true", help="loop a --video instead of freezing on its last frame")
    ap.add_argument("--debug", action="store_true", help="show the segmentation mask and extra logging")
    ap.add_argument("--list-cameras", action="store_true", help="probe camera indices 0-4 and exit")
    ap.add_argument("--version", action="version", version=f"cv-algo {__version__}")
    return ap


def _make_pipeline(args) -> tuple[MeasurementPipeline, bool]:
    if args.dictionary not in available_dictionaries():
        raise ValueError(f"unknown dictionary {args.dictionary!r}")
    undistorter = None
    if args.calibration:
        undistorter = Undistorter(Calibration.load(args.calibration))
    params = DetectionParams(method=args.detect_method, min_area_frac=args.min_area_frac)
    pipe = MeasurementPipeline(args.marker_size_mm, MarkerDetector(args.dictionary, args.marker_id), params, undistorter)
    return pipe, undistorter is not None


def run_headless(args, pipe: MeasurementPipeline, calibrated: bool) -> int:
    source = FrameSource.still(args.image)
    frame = pipe.preprocess(source.read())
    mode = Mode(args.mode)
    points = args.points or []
    if mode is not Mode.AUTO and len(points) != {Mode.MANUAL: 4, Mode.DISTANCE: 2}[mode]:
        print(f"error: --mode {mode.value} --no-gui needs --points with "
              f"{4 if mode is Mode.MANUAL else 2} points", file=sys.stderr)
        return 1
    select = args.select[0] if args.select else None
    result = pipe.analyze(frame, mode, points, select, preprocessed=True)
    canvas = compose(frame, result, source=source.description, fps=None, show_help=False,
                     calibrated=calibrated, frozen=False, detection_method=pipe.params.method)
    extra = {"calibration_applied": calibrated,
             "detection_params": pipe.params.to_dict() if mode is Mode.AUTO else None}
    rec = build_record(result.to_dict(), source.description, extra)
    paths = save_result(args.output_dir, rec, annotated=canvas)
    summary = {"status": result.status, "message": result.message,
               "measurements": [m.to_dict() for m in result.measurements] if result.status == "ok" else [],
               "warnings": result.warnings, "files": {k: str(v) for k, v in paths.items()}}
    for m in summary["measurements"]:
        for k in ("image_points_px", "plane_points_mm"):
            m.pop(k, None)
    print(json.dumps(summary, indent=2))
    return 0 if result.has_measurement else 3


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_cameras:
        cams = list_cameras()
        if not cams:
            print("No working camera found on indices 0-4.")
            return 2
        for i, w, h in cams:
            print(f"camera {i}: {w}x{h}")
        return 0
    if args.marker_size_mm <= 0:
        print("error: --marker-size-mm must be positive", file=sys.stderr)
        return 1
    if args.no_gui and not args.image:
        print("error: --no-gui requires --image", file=sys.stderr)
        return 1
    try:
        pipe, calibrated = _make_pipeline(args)
        if args.no_gui:
            return run_headless(args, pipe, calibrated)
        if args.image:
            source = FrameSource.still(args.image)
        elif args.video:
            source = FrameSource.video(args.video)
        else:
            source = FrameSource.camera(args.camera, args.width, args.height, args.backend)
    except CameraError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (CalibrationError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    from .interface import App  # imported late: only the GUI path needs highgui

    app = App(source, pipe, args.output_dir, Mode(args.mode), args.debug, calibrated, args.loop)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
