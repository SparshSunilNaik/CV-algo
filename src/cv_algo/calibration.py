"""Optional camera calibration (chessboard) and undistortion.

File format (JSON, written by ``scripts/calibrate_camera.py``)::

    {
      "format": "cv-algo-calibration/1",
      "image_size": [width, height],          # resolution the calibration was made at
      "camera_matrix": [[fx,0,cx],[0,fy,cy],[0,0,1]],
      "dist_coeffs": [k1, k2, p1, p2, k3],    # OpenCV pinhole distortion model
      "rms_reprojection_error_px": 0.31,
      "board": {"inner_corners": [9, 6], "square_mm": 25.0},
      "num_views": 15,
      "created": "2026-01-01T12:00:00"
    }

Only lens distortion matters for planar marker measurement: intrinsics are not
needed by the homography itself, but undistorting the image makes straight
lines straight again so the plane-to-image mapping is a true homography.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FORMAT = "cv-algo-calibration/1"


class CalibrationError(ValueError):
    pass


@dataclass
class Calibration:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    rms_px: float | None = None
    extra: dict | None = None

    def to_dict(self) -> dict:
        d = {"format": FORMAT, "image_size": list(map(int, self.image_size)),
             "camera_matrix": np.asarray(self.camera_matrix).tolist(),
             "dist_coeffs": np.asarray(self.dist_coeffs).ravel().tolist(),
             "rms_reprojection_error_px": self.rms_px,
             "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        d.update(self.extra or {})
        return d

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path) -> "Calibration":
        path = Path(path)
        if not path.is_file():
            raise CalibrationError(f"calibration file not found: {path}")
        try:
            d = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise CalibrationError(f"calibration file is not valid JSON: {e}") from e
        try:
            k = np.asarray(d["camera_matrix"], dtype=np.float64)
            dist = np.asarray(d["dist_coeffs"], dtype=np.float64).ravel()
            size = tuple(int(v) for v in d["image_size"])
        except (KeyError, TypeError, ValueError) as e:
            raise CalibrationError(f"calibration file is missing or has invalid fields: {e}") from e
        if k.shape != (3, 3) or len(dist) not in (4, 5, 8, 12, 14) or len(size) != 2:
            raise CalibrationError("calibration file has wrong matrix/coefficient shapes")
        extra = {key: v for key, v in d.items() if key in ("board", "num_views")}
        return cls(k, dist, size, d.get("rms_reprojection_error_px"), extra)

    def scaled_to(self, size: tuple[int, int]) -> "Calibration":
        """Adapt intrinsics to another resolution with the same aspect ratio."""
        w0, h0 = self.image_size
        w, h = size
        if (w, h) == (w0, h0):
            return self
        if abs(w / h - w0 / h0) > 0.01:
            raise CalibrationError(
                f"calibration was made at {w0}x{h0}; frames are {w}x{h} with a different aspect ratio. "
                "Recalibrate at this resolution.")
        sx, sy = w / w0, h / h0
        k = self.camera_matrix.copy()
        k[0, 0] *= sx
        k[0, 2] = (k[0, 2] + 0.5) * sx - 0.5
        k[1, 1] *= sy
        k[1, 2] = (k[1, 2] + 0.5) * sy - 0.5
        return Calibration(k, self.dist_coeffs.copy(), (w, h), self.rms_px, self.extra)


class Undistorter:
    """Callable frame -> undistorted frame (same camera matrix, maps cached per size)."""

    def __init__(self, calibration: Calibration):
        self.calibration = calibration
        self._maps: dict = {}

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if (w, h) not in self._maps:
            cal = self.calibration.scaled_to((w, h))
            self._maps[(w, h)] = cv2.initUndistortRectifyMap(
                cal.camera_matrix, cal.dist_coeffs, None, cal.camera_matrix, (w, h), cv2.CV_32FC1)
        mx, my = self._maps[(w, h)]
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def chessboard_object_points(inner_corners: tuple[int, int], square_mm: float) -> np.ndarray:
    cols, rows = inner_corners
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


def find_chessboard(gray: np.ndarray, inner_corners: tuple[int, int]) -> np.ndarray | None:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, tuple(inner_corners), flags)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def calibrate_from_corners(corner_sets: list[np.ndarray], image_size: tuple[int, int],
                           inner_corners: tuple[int, int], square_mm: float) -> Calibration:
    if len(corner_sets) < 5:
        raise CalibrationError(f"need at least 5 chessboard views, got {len(corner_sets)}")
    obj = chessboard_object_points(inner_corners, square_mm)
    rms, k, dist, _, _ = cv2.calibrateCamera([obj] * len(corner_sets), corner_sets, tuple(image_size), None, None)
    return Calibration(k, dist.ravel(), tuple(image_size), float(rms),
                       {"board": {"inner_corners": list(inner_corners), "square_mm": square_mm},
                        "num_views": len(corner_sets)})
