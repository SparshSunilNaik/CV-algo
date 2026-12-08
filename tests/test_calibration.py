import json

import cv2
import numpy as np
import pytest

from cv_algo.calibration import (Calibration, CalibrationError, Undistorter, calibrate_from_corners,
                                 find_chessboard)
from cv_algo.synthetic import RectObject, VirtualCamera, render_scene


def test_save_load_roundtrip(tmp_path):
    k = np.array([[900.0, 0, 640], [0, 905.0, 360], [0, 0, 1]])
    cal = Calibration(k, np.array([-0.1, 0.02, 0, 0, 0]), (1280, 720), 0.3)
    p = cal.save(tmp_path / "c.json")
    assert json.loads(p.read_text())["format"] == "cv-algo-calibration/1"
    back = Calibration.load(p)
    np.testing.assert_allclose(back.camera_matrix, k)
    assert back.image_size == (1280, 720)


def test_invalid_files(tmp_path):
    with pytest.raises(CalibrationError):
        Calibration.load(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(CalibrationError):
        Calibration.load(bad)
    bad.write_text(json.dumps({"camera_matrix": [[1, 0], [0, 1]], "dist_coeffs": [0] * 5, "image_size": [1, 1]}))
    with pytest.raises(CalibrationError):
        Calibration.load(bad)


def test_scaling_to_other_resolution():
    k = np.array([[1000.0, 0, 639.5], [0, 1000.0, 359.5], [0, 0, 1]])
    cal = Calibration(k, np.zeros(5), (1280, 720))
    half = cal.scaled_to((640, 360))
    assert half.camera_matrix[0, 0] == pytest.approx(500)
    assert half.camera_matrix[0, 2] == pytest.approx(319.5)
    with pytest.raises(CalibrationError):
        cal.scaled_to((640, 480))


def chessboard_objects(cols=10, rows=7, sq=20.0):
    return [RectObject(f"s{r}_{c}", ((c + 0.5) * sq, (r + 0.5) * sq), sq, sq, 0, (20, 20, 20))
            for r in range(rows) for c in range(cols) if (r + c) % 2 == 0]


def test_synthetic_chessboard_calibration_recovers_intrinsics():
    dist = np.array([-0.25, 0.08, 0, 0, 0])
    objs = chessboard_objects()
    corners, size = [], (1280, 720)
    poses = [(0, 0, 0), (25, 0, 10), (-25, 5, -10), (0, 25, 30), (0, -25, -30), (20, 20, 45),
             (-20, -20, 60), (30, -10, 90), (-30, 15, 15), (15, -25, -45), (10, 10, 120), (-10, 30, 5)]
    for i, (p, y, r) in enumerate(poses):
        cam = VirtualCamera(distance_mm=380, pitch_deg=p, yaw_deg=y, roll_deg=r, look_at_mm=(100, 70))
        sc = render_scene(objs, cam, draw_marker=False, background_bgr=(240, 240, 240), dist_coeffs=dist,
                          noise_sigma=1.0, seed=i)
        c = find_chessboard(cv2.cvtColor(sc.image, cv2.COLOR_BGR2GRAY), (9, 6))
        if c is not None:
            corners.append(c)
    assert len(corners) >= 8
    cal = calibrate_from_corners(corners, size, (9, 6), 20.0)
    assert cal.rms_px < 0.5
    assert cal.camera_matrix[0, 0] == pytest.approx(1000, rel=0.02)
    assert cal.dist_coeffs[0] == pytest.approx(-0.25, abs=0.05)
    out = Undistorter(cal)(np.zeros((720, 1280, 3), np.uint8))
    assert out.shape == (720, 1280, 3)


def test_too_few_views():
    with pytest.raises(CalibrationError):
        calibrate_from_corners([np.zeros((54, 1, 2), np.float32)] * 3, (640, 480), (9, 6), 25)
