import json

import numpy as np
import pytest

from cv_algo.calibration import Calibration, Undistorter
from cv_algo.evaluation import evaluate, held_out_seeds
from cv_algo.export import build_record, save_result
from cv_algo.geometry import GeometryError, PlaneMapping
from cv_algo.measurement import MeasurementPipeline, Mode, measure_distance, measure_quad
from cv_algo.synthetic import RectObject, VirtualCamera, render_scene


@pytest.fixture(scope="module")
def pipe():
    return MeasurementPipeline(50.0)


def _manual(pipe, scene, idx=0, order=(0, 1, 2, 3)):
    res = pipe.analyze(scene.image, Mode.MANUAL, scene.object_corners_px[idx][list(order)])
    assert res.status == "ok", res.message
    return res.primary


def test_known_square_frontal(pipe):
    sc = render_scene([RectObject("sq", (100, 20), 40, 40)], VirtualCamera(distance_mm=450, look_at_mm=(50, 10)))
    m = _manual(pipe, sc)
    assert m.width_mm == pytest.approx(40, rel=0.005)
    assert m.height_mm == pytest.approx(40, rel=0.005)
    assert m.area_mm2 == pytest.approx(1600, rel=0.01)
    np.testing.assert_allclose(m.angles_deg, 90, atol=0.5)
    assert not m.warnings


def test_known_rectangle_and_click_order(pipe):
    sc = render_scene([RectObject("card", (110, 0), 85.6, 53.98)], VirtualCamera(distance_mm=480, look_at_mm=(55, 0)))
    for order in [(0, 1, 2, 3), (2, 3, 0, 1), (3, 1, 0, 2)]:  # includes a crossing click order
        m = _manual(pipe, sc, order=order)
        assert m.width_mm == pytest.approx(85.6, rel=0.005)
        assert m.height_mm == pytest.approx(53.98, rel=0.005)


@pytest.mark.parametrize("pitch,yaw", [(35, 0), (0, 30), (-30, 20), (40, -15)])
def test_perspective_correction(pipe, pitch, yaw):
    obj = RectObject("r", (110, 30), 90, 45, 0)
    sc = render_scene([obj], VirtualCamera(distance_mm=500, pitch_deg=pitch, yaw_deg=yaw, look_at_mm=(55, 15)),
                      noise_sigma=1.0, blur_sigma=0.5)
    m = _manual(pipe, sc)
    dims = sorted([m.width_mm, m.height_mm])
    assert dims[0] == pytest.approx(45, rel=0.01)
    assert dims[1] == pytest.approx(90, rel=0.01)
    # Raw image-space aspect ratio is distorted by perspective; the rectified one is not.
    c = sc.object_corners_px[0]
    img_ratio = np.linalg.norm(c[1] - c[0]) / np.linalg.norm(c[3] - c[0])
    assert m.width_mm / m.height_mm == pytest.approx(2.0, rel=0.02)
    assert abs(img_ratio - 2.0) > 0.03 or (pitch == 0 and yaw == 0)


@pytest.mark.parametrize("angle", [0, 25, 45, 90, 135, -60])
def test_rotated_objects(pipe, angle):
    obj = RectObject("r", (100, 40), 70, 35, angle)
    sc = render_scene([obj], VirtualCamera(distance_mm=480, pitch_deg=15, look_at_mm=(50, 20)),
                      marker_angle_deg=angle / 2, noise_sigma=1.0, seed=abs(angle))
    m = _manual(pipe, sc)
    assert sorted([m.width_mm, m.height_mm]) == pytest.approx([35, 70], rel=0.01)
    res = pipe.analyze(sc.image, Mode.AUTO)
    assert res.status == "ok"
    a = res.primary
    assert a.width_mm == pytest.approx(70, rel=0.02)
    assert a.height_mm == pytest.approx(35, rel=0.02)


def test_two_point_distance(pipe):
    obj = RectObject("r", (100, 40), 120, 30, 20)
    sc = render_scene([obj], VirtualCamera(distance_mm=500, pitch_deg=25, yaw_deg=10, look_at_mm=(50, 20)))
    c = sc.object_corners_px[0]
    res = pipe.analyze(sc.image, Mode.DISTANCE, [c[0], c[2]])  # diagonal
    assert res.status == "ok"
    assert res.primary.length_mm == pytest.approx(np.hypot(120, 30), rel=0.005)
    assert res.primary.uncertainty_mm > 0


def test_distance_requires_distinct_points():
    m = PlaneMapping.from_marker(np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float) + 50, 50)
    with pytest.raises(GeometryError):
        measure_distance(m, [10, 10], [10.5, 10])


def test_degenerate_manual_selection(pipe):
    sc = render_scene([RectObject("r", (100, 0), 50, 30)], VirtualCamera(look_at_mm=(50, 0)))
    collinear = [[700, 300], [750, 300], [800, 300], [850, 300]]
    res = pipe.analyze(sc.image, Mode.MANUAL, collinear)
    assert res.status == "invalid_selection"
    assert res.measurements == [] and res.primary is None
    m = PlaneMapping.from_marker(sc.marker_corners_px, 50)
    with pytest.raises(GeometryError):
        measure_quad(m, [[700, 300], [701, 300], [701, 301], [700, 301]])  # too small


def test_waiting_for_points(pipe):
    sc = render_scene([RectObject("r", (100, 0), 50, 30)], VirtualCamera(look_at_mm=(50, 0)))
    res = pipe.analyze(sc.image, Mode.MANUAL, sc.object_corners_px[0][:3])
    assert res.status == "waiting" and res.primary is None
    assert "4" in res.message


def test_missing_marker_gives_no_measurement(pipe):
    sc = render_scene([RectObject("r", (100, 0), 50, 30)], VirtualCamera(look_at_mm=(50, 0)), draw_marker=False)
    for mode, pts in [(Mode.MANUAL, sc.object_corners_px[0]), (Mode.DISTANCE, sc.object_corners_px[0][:2]),
                      (Mode.AUTO, [])]:
        res = pipe.analyze(sc.image, mode, pts)
        assert res.status == "no_marker"
        assert res.measurements == [] and not res.has_measurement
        assert "NOT detected" in res.message
        assert res.to_dict()["measurements"] == []


def test_non_rectangular_quad_warns(pipe):
    sc = render_scene([], VirtualCamera(distance_mm=450))
    m = PlaneMapping.from_marker(sc.marker_corners_px, 50)
    trapezoid_mm = np.array([[80, 0], [160, 0], [140, 50], [100, 50]], dtype=float)
    q = measure_quad(m, m.to_image(trapezoid_mm))
    assert any("not rectangular" in w for w in q.warnings)
    assert q.sides_mm[0] == pytest.approx(80, rel=1e-3)
    assert q.width_mm == pytest.approx(60, rel=1e-3)  # mean of 80 and 40


def test_lens_distortion_and_calibration():
    dist = np.array([-0.32, 0.12, 0.0, 0.0, 0.0])
    obj = RectObject("r", (180, 90), 80, 50, 10)
    cam = VirtualCamera(distance_mm=480, pitch_deg=10, look_at_mm=(60, 40))
    sc = render_scene([obj], cam, dist_coeffs=dist, noise_sigma=0.5)
    raw_pipe = MeasurementPipeline(50.0)
    raw = raw_pipe.analyze(sc.image, Mode.AUTO)
    cal = Calibration(sc.camera_matrix, dist, cam.image_size)
    und_pipe = MeasurementPipeline(50.0, undistorter=Undistorter(cal))
    und = und_pipe.analyze(sc.image, Mode.AUTO)
    assert raw.status == "ok" and und.status == "ok"
    err_raw = max(abs(sorted([raw.primary.width_mm, raw.primary.height_mm])[i] / g - 1) for i, g in enumerate([50, 80]))
    err_und = max(abs(sorted([und.primary.width_mm, und.primary.height_mm])[i] / g - 1) for i, g in enumerate([50, 80]))
    assert err_und < 0.015
    assert err_und < err_raw


def test_export_record_roundtrip(tmp_path, pipe):
    sc = render_scene([RectObject("r", (100, 0), 60, 40)], VirtualCamera(look_at_mm=(50, 0)))
    res = pipe.analyze(sc.image, Mode.MANUAL, sc.object_corners_px[0])
    rec = build_record(res.to_dict(), "synthetic", {"calibration_applied": False})
    paths = save_result(tmp_path, rec, annotated=sc.image, raw=sc.image, stem="t")
    assert paths["annotated"].is_file() and paths["raw"].is_file()
    data = json.loads(paths["json"].read_text())
    assert data["status"] == "ok" and data["mode"] == "manual"
    m = data["measurements"][0]
    assert m["width_mm"] == pytest.approx(60, rel=0.01)
    assert m["width_cm"] == pytest.approx(m["width_mm"] / 10, abs=1e-3)
    assert data["marker"]["size_mm"] == 50.0 and len(data["marker"]["corners_px"]) == 4
    assert "disclaimer" in data and data["files"]["annotated"] == "t_annotated.png"
    # A second save never overwrites the first.
    paths2 = save_result(tmp_path, rec, stem="t")
    assert paths2["json"].name == "t_1.json"


# ---------------------------------------------------------------- held-out accuracy
# Thresholds were fixed before running on these held-out seeds (>= 1000).
@pytest.mark.parametrize("difficulty,mean_max,max_max", [("ideal", 0.5, 2.0), ("moderate", 0.75, 2.5),
                                                         ("hard", 1.5, 4.0)])
def test_held_out_manual_accuracy(difficulty, mean_max, max_max):
    s = evaluate(held_out_seeds(25), difficulty, "manual").summary()
    assert s["marker_failures"] == 0
    assert s["recall"] == 1.0
    assert s["mean_abs_rel_err_pct"] < mean_max, s
    assert s["max_abs_rel_err_pct"] < max_max, s


def test_held_out_manual_with_click_noise():
    s = evaluate(held_out_seeds(25), "moderate", "manual", click_sigma_px=1.0).summary()
    assert s["mean_abs_rel_err_pct"] < 1.5, s


@pytest.mark.parametrize("difficulty,recall_min,mean_max,max_max", [("ideal", 0.95, 1.0, 3.0),
                                                                    ("moderate", 0.9, 1.5, 4.0),
                                                                    ("hard", 0.85, 2.5, 6.0)])
def test_held_out_auto_accuracy(difficulty, recall_min, mean_max, max_max):
    s = evaluate(held_out_seeds(25), difficulty, "auto").summary()
    assert s["recall"] >= recall_min, s
    assert s["mean_abs_rel_err_pct"] < mean_max, s
    assert s["max_abs_rel_err_pct"] < max_max, s
