"""Optional chessboard camera calibration -> JSON for ``main.py --calibration``.

Live (press SPACE to capture a view when the board is found, C to calibrate, Q to quit):
    python scripts/calibrate_camera.py --camera 0 --board 9x6 --square-mm 25 --out calibration.json

From existing photos:
    python scripts/calibrate_camera.py --images "captures/*.png" --board 9x6 --square-mm 25

``--board`` counts INNER corners (a classic 10x7-square board has 9x6). Capture
15-25 views covering the whole image, including the corners, at different
tilts. Calibrate at the resolution you will measure at.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from cv_algo.calibration import CalibrationError, calibrate_from_corners, find_chessboard  # noqa: E402
from cv_algo.camera import CameraError, FrameSource, load_image  # noqa: E402


def parse_board(s: str) -> tuple[int, int]:
    try:
        c, r = (int(v) for v in s.lower().split("x"))
    except ValueError as e:
        raise argparse.ArgumentTypeError("board must look like 9x6") from e
    if c < 3 or r < 3:
        raise argparse.ArgumentTypeError("board needs at least 3x3 inner corners")
    return c, r


def from_images(pattern: str, board) -> tuple[list, tuple[int, int]]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no images match {pattern!r}")
    corners, size = [], None
    for f in files:
        img = load_image(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif size != (gray.shape[1], gray.shape[0]):
            raise ValueError(f"{f} has a different resolution; use one resolution per calibration")
        c = find_chessboard(gray, board)
        print(f"{'found  ' if c is not None else 'MISSING'} {f}")
        if c is not None:
            corners.append(c)
    return corners, size


def live(args, board) -> tuple[list, tuple[int, int]]:
    src = FrameSource.camera(args.camera, args.width, args.height)
    corners, size = [], None
    win = "CV-algo calibration (SPACE capture, C calibrate, Q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = src.read()
            if frame is None:
                if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                    return [], size
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            size = (gray.shape[1], gray.shape[0])
            c = find_chessboard(gray, board)
            vis = frame.copy()
            if c is not None:
                cv2.drawChessboardCorners(vis, board, c, True)
            cv2.putText(vis, f"views: {len(corners)}  board {'FOUND' if c is not None else 'not found'}",
                        (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if c is not None else (0, 0, 255), 2)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and c is not None:
                corners.append(c)
                print(f"captured view {len(corners)}")
            elif key == ord("c"):
                return corners, size
            elif key in (ord("q"), 27):
                return [], size
    finally:
        src.release()
        cv2.destroyAllWindows()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--images", help="glob of calibration photos instead of the live camera")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--board", type=parse_board, default=(9, 6), help="inner corners, e.g. 9x6")
    ap.add_argument("--square-mm", type=float, default=25.0, help="printed square size in mm")
    ap.add_argument("--out", default="calibration.json")
    args = ap.parse_args(argv)
    try:
        corners, size = from_images(args.images, args.board) if args.images else live(args, args.board)
        if not corners:
            print("no views captured; nothing saved")
            return 1
        cal = calibrate_from_corners(corners, size, args.board, args.square_mm)
    except CameraError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (CalibrationError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    path = cal.save(args.out)
    print(f"RMS reprojection error: {cal.rms_px:.3f} px  (below ~0.5 px is good)")
    print(f"saved {path}; use it with: python main.py --calibration {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
