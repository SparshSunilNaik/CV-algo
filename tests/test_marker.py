import re

import cv2
import numpy as np
import pytest

from cv_algo.marker import (MarkerDetector, generate_marker_image, marker_bits, refine_corners_by_edges)
from cv_algo.printable import render_marker_sheet_png, write_marker_pdf
from cv_algo.synthetic import VirtualCamera, render_scene


def test_marker_bits_shape_and_border():
    bits = marker_bits("DICT_4X4_50", 0)
    assert bits.shape == (6, 6)
    assert not bits[0].any() and not bits[-1].any() and not bits[:, 0].any() and not bits[:, -1].any()


def test_generated_marker_is_detected():
    img = generate_marker_image("DICT_4X4_50", 0, side_px=300)
    det = MarkerDetector().detect(img)
    assert det is not None and det.marker_id == 0
    q = 300 // 6
    # Black square spans pixel-centre coordinates [q - 0.5, q + 300 - 0.5].
    expected = np.array([[q, q], [q + 300, q], [q + 300, q + 300], [q, q + 300]]) - 0.5
    np.testing.assert_allclose(det.corners, expected, atol=0.1)


@pytest.mark.parametrize("angle", [0, 90, 180, 270, 23, -131])
def test_detection_on_synthetic_rotated_marker(angle):
    sc = render_scene([], VirtualCamera(distance_mm=450, pitch_deg=20, yaw_deg=-10), marker_angle_deg=angle,
                      noise_sigma=1.0, blur_sigma=0.5, seed=angle % 7)
    det = MarkerDetector().detect(sc.image)
    assert det is not None
    # Corner 0 must be the marker's own top-left regardless of in-plane rotation.
    np.testing.assert_allclose(det.corners, sc.marker_corners_px, atol=0.3)


def test_edge_refinement_beats_window_refinement():
    sc = render_scene([], VirtualCamera(distance_mm=500), marker_angle_deg=17)
    gray = cv2.cvtColor(sc.image, cv2.COLOR_BGR2GRAY)
    window = MarkerDetector(edge_refine=False).detect(sc.image).corners
    edge = refine_corners_by_edges(gray, window)
    err_w = np.abs(window - sc.marker_corners_px).max()
    err_e = np.abs(edge - sc.marker_corners_px).max()
    assert err_e < 0.05
    assert err_e < err_w


def test_missing_marker_returns_none():
    blank = np.full((480, 640, 3), 200, np.uint8)
    assert MarkerDetector().detect(blank) is None


def test_wrong_id_is_not_used_but_reported():
    sc = render_scene([], marker_id=7)
    det = MarkerDetector(marker_id=0)
    assert det.detect(sc.image) is None
    _, ids = det.detect_all(sc.image)
    assert ids == [7]


def test_occluded_marker_not_detected():
    sc = render_scene([], VirtualCamera(distance_mm=450))
    img = sc.image.copy()
    c = sc.marker_corners_px
    # Cover a third of the marker with a "finger".
    x0, y0 = c.min(axis=0).astype(int)
    x1, y1 = c.max(axis=0).astype(int)
    cv2.rectangle(img, (x0 - 5, y0 - 5), (x0 + (x1 - x0) // 2, y1 + 5), (90, 120, 170), -1)
    assert MarkerDetector().detect(img) is None


def test_unknown_dictionary_rejected():
    with pytest.raises(ValueError):
        MarkerDetector("DICT_NOPE")


def test_pdf_sheet_structure(tmp_path):
    p = write_marker_pdf(tmp_path / "m.pdf", "DICT_4X4_50", 0, 50.0)
    data = p.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    startxref = int(re.search(rb"startxref\n(\d+)", data).group(1))
    assert data[startxref:startxref + 4] == b"xref"
    offsets = [int(o) for o in re.findall(rb"(\d{10}) 00000 n", data)]
    for i, off in enumerate(offsets, 1):
        assert data[off:].startswith(f"{i} 0 obj".encode())
    # 50 mm in PDF points (72/25.4 per mm) appears as the module size * 6 => module = 8.333 mm
    assert b"23.6220" in data  # 8.3333 mm module width in points


def test_png_sheet_marker_has_correct_physical_size():
    dpi = 300
    img = render_marker_sheet_png("DICT_4X4_50", 0, 50.0, dpi)
    det = MarkerDetector().detect(img)
    assert det is not None
    side_mm = np.mean(np.linalg.norm(np.roll(det.corners, -1, axis=0) - det.corners, axis=1)) / (dpi / 25.4)
    assert side_mm == pytest.approx(50.0, abs=0.1)
