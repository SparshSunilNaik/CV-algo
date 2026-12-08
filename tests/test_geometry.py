import numpy as np
import pytest

from cv_algo.geometry import (GeometryError, PlaneMapping, apply_homography, homography_from_points,
                              interior_angles_deg, is_convex_polygon, local_scale, order_quad, polygon_area)

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)


def random_homography(rng):
    h = np.eye(3) + rng.normal(0, 0.1, (3, 3))
    h[2, :2] = rng.normal(0, 1e-4, 2)  # mild perspective: probe points stay in front of the camera
    h[:2, 2] = rng.uniform(-200, 200, 2)
    return h / h[2, 2]


def test_homography_recovers_known_transform():
    rng = np.random.default_rng(0)
    for _ in range(20):
        h = random_homography(rng)
        src = rng.uniform(0, 1000, (4, 2))
        dst = apply_homography(h, src)
        est = homography_from_points(src, dst)
        probe = rng.uniform(0, 1000, (50, 2))
        np.testing.assert_allclose(apply_homography(est, probe), apply_homography(h, probe), atol=1e-6)


def test_homography_least_squares_with_many_points():
    rng = np.random.default_rng(1)
    h = random_homography(rng)
    src = rng.uniform(0, 1000, (30, 2))
    dst = apply_homography(h, src)
    np.testing.assert_allclose(homography_from_points(src, dst), h, atol=1e-8)


@pytest.mark.parametrize("pts", [
    [[0, 0], [1, 1], [2, 2], [5, 0]],          # three collinear
    [[0, 0], [1, 0], [2, 0], [3, 0]],          # all collinear
    [[5, 5], [5, 5], [5, 5], [5, 5]],          # coincident
])
def test_degenerate_homography_rejected(pts):
    with pytest.raises(GeometryError):
        homography_from_points(pts, SQUARE)


def test_too_few_points_rejected():
    with pytest.raises(GeometryError):
        homography_from_points(SQUARE[:3], SQUARE[:3])


def test_nan_points_rejected():
    with pytest.raises(GeometryError):
        homography_from_points([[0, 0], [1, 0], [np.nan, 1], [0, 1]], SQUARE)


def test_points_beyond_vanishing_line_rejected():
    h = np.array([[1, 0, 0], [0, 1, 0], [0, 0.01, 1.0]])  # vanishing line y = -100
    apply_homography(h, [[0, 0]])
    with pytest.raises(GeometryError):
        apply_homography(h, [[0, -100]])
    with pytest.raises(GeometryError):
        apply_homography(h, [[0, 0], [0, -150]])  # straddles the line


@pytest.mark.parametrize("perm", [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]])
def test_order_quad_any_click_order(perm):
    quad = np.array([[100, 50], [300, 60], [310, 200], [90, 190]], dtype=float)
    np.testing.assert_allclose(order_quad(quad[perm]), quad)


def test_order_quad_rotated_square_is_simple_polygon():
    a = np.radians(37)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    quad = (SQUARE - 5) @ rot.T + 100
    o = order_quad(quad[[0, 2, 1, 3]])  # crossing order in
    assert is_convex_polygon(o)
    assert polygon_area(o) == pytest.approx(100.0)


def test_convexity_and_angles():
    assert is_convex_polygon(SQUARE)
    assert not is_convex_polygon([[0, 0], [10, 0], [2, 2], [0, 10]])  # reflex vertex
    assert not is_convex_polygon([[0, 0], [10, 0], [0, 10], [10, 10]])  # bow-tie
    np.testing.assert_allclose(interior_angles_deg(SQUARE), 90.0)


def _project(points_mm, h):
    return apply_homography(h, points_mm)


def test_plane_mapping_from_marker_with_perspective():
    # plane(mm) -> image homography with strong but valid perspective
    h = np.array([[8.0, 1.5, 400], [-0.5, 6.0, 300], [0.002, 0.004, 1.0]])
    marker = _project([[0, 0], [50, 0], [50, 50], [0, 50]], h)
    m = PlaneMapping.from_marker(marker, 50.0)
    pts_mm = np.array([[120.0, -30.0], [200.0, 80.0], [-40.0, 60.0]])
    np.testing.assert_allclose(m.to_plane(_project(pts_mm, h)), pts_mm, atol=1e-6)
    np.testing.assert_allclose(m.to_image(pts_mm), _project(pts_mm, h), atol=1e-6)


def test_marker_rotation_does_not_change_distances():
    rng = np.random.default_rng(3)
    for angle in (0, 90, 180, 270, 33):
        a = np.radians(angle)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        marker_plane = (np.array([[0, 0], [50, 0], [50, 50], [0, 50]]) - 25) @ rot.T + [300, 200]
        img = marker_plane * 2.0  # simple frontal scaling: 2 px/mm
        m = PlaneMapping.from_marker(img, 50.0)
        p, q = rng.uniform(0, 600, (2, 2))
        d = np.linalg.norm(m.to_plane([q])[0] - m.to_plane([p])[0])
        assert d == pytest.approx(np.linalg.norm(q - p) / 2.0, rel=1e-9)


def test_plane_mapping_rejects_bad_markers():
    with pytest.raises(GeometryError):
        PlaneMapping.from_marker(SQUARE, 50.0)  # 10 px side: too small
    with pytest.raises(GeometryError):
        PlaneMapping.from_marker(SQUARE * 10, 0.0)
    with pytest.raises(GeometryError):
        PlaneMapping.from_marker([[0, 0], [100, 0], [0, 100], [100, 100]], 50.0)  # bow-tie order


def test_plane_mapping_quality_warnings():
    small = PlaneMapping.from_marker(SQUARE * 2.5 + 100, 50.0)  # 25 px
    assert any("small" in w for w in small.warnings)
    trapezoid = np.array([[0, 0], [200, 0], [150, 100], [50, 100]], dtype=float) + 50
    assert any("perspective" in w for w in PlaneMapping.from_marker(trapezoid, 50.0).warnings)


def test_local_scale_and_uncertainty():
    m = PlaneMapping.from_marker(SQUARE * 10 + 100, 50.0)  # 100 px == 50 mm
    assert m.mm_per_px() == pytest.approx(0.5)
    assert local_scale(m.image_to_plane, [400, 400]) == pytest.approx(0.5)
    u = m.length_uncertainty_mm([100, 100], [300, 100], point_sigma_px=1.0)
    assert 0.5 < u < 1.5
