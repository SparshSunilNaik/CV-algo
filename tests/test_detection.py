import numpy as np
import pytest

from cv_algo.detection import METHODS, DetectionParams, detect_objects
from cv_algo.measurement import MeasurementPipeline, Mode
from cv_algo.synthetic import RectObject, VirtualCamera, render_scene

CAM = VirtualCamera(distance_mm=520, look_at_mm=(70, 20))


def three_objects(**kw):
    objs = [RectObject("big", (120, -20), 110, 60, 10, (150, 60, 30)),
            RectObject("mid", (40, 90), 60, 40, -20, (40, 40, 170)),
            RectObject("small", (180, 80), 25, 25, 40, (40, 120, 40))]
    return render_scene(objs, CAM, marker_center_mm=(-40, -20), **kw)


def test_contours_sorted_largest_first():
    sc = three_objects(noise_sigma=1.0)
    res = MeasurementPipeline(50).analyze(sc.image, Mode.AUTO)
    assert res.status == "ok" and len(res.measurements) == 3
    areas = [m.area_mm2 for m in res.measurements]
    assert areas == sorted(areas, reverse=True)
    assert res.selected == 0
    assert res.primary.width_mm == pytest.approx(110, rel=0.02)


def test_click_selects_object_under_cursor():
    sc = three_objects()
    centre = sc.object_corners_px[2].mean(axis=0)  # the small one
    res = MeasurementPipeline(50).analyze(sc.image, Mode.AUTO, select_point=centre)
    assert res.primary.width_mm == pytest.approx(25, rel=0.03)
    assert res.primary.height_mm == pytest.approx(25, rel=0.03)
    # A click on empty background keeps the default (largest) selection.
    res = MeasurementPipeline(50).analyze(sc.image, Mode.AUTO, select_point=(5, 5))
    assert res.selected == 0


def test_marker_is_never_reported_as_object():
    sc = render_scene([], CAM, marker_center_mm=(40, 20))
    res = MeasurementPipeline(50).analyze(sc.image, Mode.AUTO)
    assert res.status == "no_objects"
    assert res.detection.rejected.get("overlaps_marker_region", 0) >= 1


def test_object_touching_marker_is_rejected_not_clipped():
    obj = RectObject("touching", (60, 0), 60, 30, 0)  # marker spans x in [-25, 25] around (0, 0)
    sc = render_scene([obj], VirtualCamera(distance_mm=450, look_at_mm=(30, 0)), paper_margin_mm=5)
    res = MeasurementPipeline(50).analyze(sc.image, Mode.AUTO)
    assert res.status == "no_objects"


def test_small_contours_and_border_objects_rejected():
    objs = [RectObject("tiny", (120, 0), 3, 3), RectObject("edge", (400, 0), 80, 40)]
    sc = render_scene(objs, VirtualCamera(distance_mm=450, look_at_mm=(140, 0)), draw_marker=False)
    res = detect_objects(sc.image, DetectionParams())
    assert res.objects == []
    assert res.rejected.get("too_small", 0) >= 1
    assert res.rejected.get("touches_image_border", 0) >= 1


def test_light_object_on_dark_background():
    obj = RectObject("light", (110, 10), 70, 40, 15, (235, 235, 235))
    sc = render_scene([obj], VirtualCamera(distance_mm=480, look_at_mm=(50, 0)), background_bgr=(45, 45, 50),
                      noise_sigma=1.0)
    res = MeasurementPipeline(50).analyze(sc.image, Mode.AUTO)
    assert res.status == "ok"
    assert res.primary.width_mm == pytest.approx(70, rel=0.02)
    assert res.primary.height_mm == pytest.approx(40, rel=0.02)


@pytest.mark.parametrize("method", METHODS)
def test_all_methods_find_the_object(method):
    obj = RectObject("r", (110, 10), 80, 50, 20, (150, 60, 30))
    sc = render_scene([obj], VirtualCamera(distance_mm=480, look_at_mm=(50, 0)), noise_sigma=1.0)
    pipe = MeasurementPipeline(50, detection_params=DetectionParams(method=method))
    res = pipe.analyze(sc.image, Mode.AUTO)
    assert res.status == "ok", (method, res.message)
    assert res.primary.width_mm == pytest.approx(80, rel=0.03)
    assert res.primary.height_mm == pytest.approx(50, rel=0.04)


def test_invalid_method_rejected():
    with pytest.raises(ValueError):
        detect_objects(np.zeros((100, 100, 3), np.uint8), DetectionParams(method="magic"))


def test_contour_measurement_is_on_rectified_plane():
    # Strong tilt: the image-space bounding box is far from the true size, the plane rectangle is not.
    obj = RectObject("r", (100, 40), 90, 45, 0, (40, 40, 170))
    sc = render_scene([obj], VirtualCamera(distance_mm=480, pitch_deg=40, yaw_deg=15, look_at_mm=(50, 20)))
    res = MeasurementPipeline(50).analyze(sc.image, Mode.AUTO)
    m = res.primary
    assert m.width_mm == pytest.approx(90, rel=0.02)
    assert m.height_mm == pytest.approx(45, rel=0.02)
    assert m.rectangularity > 0.95
