"""Physical measurements on the marker plane and the per-frame measurement pipeline.

All lengths are computed *after* mapping image points onto the marker plane
with the homography, never from raw image-space distances or bounding boxes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from .detection import DetectionParams, DetectionResult, detect_objects
from .geometry import (GeometryError, PlaneMapping, as_points, interior_angles_deg, is_convex_polygon,
                       order_quad, polygon_area, polygon_perimeter, signed_area, side_lengths)
from .marker import MarkerDetection, MarkerDetector


class Mode(str, Enum):
    AUTO = "auto"
    MANUAL = "manual"
    DISTANCE = "distance"


# Rough 1-sigma localisation errors (pixels) used for the uncertainty estimate.
CLICK_SIGMA_PX = 1.0
CONTOUR_SIGMA_PX = 0.7
RECT_ANGLE_TOL_DEG = 5.0
EXTRAPOLATION_WARN = PlaneMapping.EXTRAPOLATION_WARN_FACTOR


def _r(x, nd=2):
    return None if x is None else round(float(x), nd)


@dataclass
class Measurement:
    kind: str  # "rectangle" (manual quad) | "distance" | "object" (automatic)
    image_points: np.ndarray
    plane_points: np.ndarray
    width_mm: float | None = None
    height_mm: float | None = None
    length_mm: float | None = None
    area_mm2: float | None = None
    perimeter_mm: float | None = None
    sides_mm: list[float] | None = None
    angles_deg: list[float] | None = None
    uncertainty_mm: float | None = None
    rectangularity: float | None = None
    contour_px: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "kind": self.kind,
            "width_mm": _r(self.width_mm), "height_mm": _r(self.height_mm),
            "width_cm": _r(self.width_mm / 10 if self.width_mm is not None else None, 3),
            "height_cm": _r(self.height_mm / 10 if self.height_mm is not None else None, 3),
            "length_mm": _r(self.length_mm),
            "length_cm": _r(self.length_mm / 10 if self.length_mm is not None else None, 3),
            "area_mm2": _r(self.area_mm2, 1),
            "area_cm2": _r(self.area_mm2 / 100 if self.area_mm2 is not None else None, 3),
            "perimeter_mm": _r(self.perimeter_mm),
            "sides_mm": None if self.sides_mm is None else [_r(s) for s in self.sides_mm],
            "angles_deg": None if self.angles_deg is None else [_r(a, 1) for a in self.angles_deg],
            "approx_uncertainty_mm": _r(self.uncertainty_mm),
            "rectangularity": _r(self.rectangularity, 3),
            "image_points_px": np.round(self.image_points, 2).tolist(),
            "plane_points_mm": np.round(self.plane_points, 2).tolist(),
            "warnings": list(self.warnings),
        }
        return {k: v for k, v in d.items() if v is not None}


def measure_quad(mapping: PlaneMapping, points, point_sigma_px: float = CLICK_SIGMA_PX) -> Measurement:
    """Measure a planar quadrilateral from 4 image points (any click order)."""
    img = order_quad(as_points(points, 4))
    if not is_convex_polygon(img):
        raise GeometryError("the 4 points do not form a convex quadrilateral")
    if polygon_area(img) < 50.0:
        raise GeometryError("the selected quadrilateral is too small")
    plane = mapping.to_plane(img)
    if not is_convex_polygon(plane):
        raise GeometryError("quadrilateral is not convex on the marker plane")
    sides = side_lengths(plane)  # top, right, bottom, left
    angles = interior_angles_deg(plane)
    m = Measurement("rectangle", img, plane,
                    width_mm=float((sides[0] + sides[2]) / 2), height_mm=float((sides[1] + sides[3]) / 2),
                    area_mm2=polygon_area(plane), perimeter_mm=polygon_perimeter(plane),
                    sides_mm=sides.tolist(), angles_deg=angles.tolist())
    m.uncertainty_mm = mapping.length_uncertainty_mm(img[0], img[1], point_sigma_px)
    if np.max(np.abs(angles - 90.0)) > RECT_ANGLE_TOL_DEG:
        m.warnings.append("shape is not rectangular on the plane; width/height are averages of opposite sides")
    _extrapolation_warning(mapping, plane, m)
    return m


def measure_distance(mapping: PlaneMapping, a, b, point_sigma_px: float = CLICK_SIGMA_PX) -> Measurement:
    img = as_points([a, b], 2)
    if np.linalg.norm(img[1] - img[0]) < 2.0:
        raise GeometryError("the two points are (almost) identical")
    plane = mapping.to_plane(img)
    m = Measurement("distance", img, plane, length_mm=float(np.linalg.norm(plane[1] - plane[0])))
    m.uncertainty_mm = mapping.length_uncertainty_mm(img[0], img[1], point_sigma_px)
    _extrapolation_warning(mapping, plane, m)
    return m


def offset_contour(contour_px, offset_px: float) -> np.ndarray:
    """Move every contour point ``offset_px`` along its outward normal.

    ``cv2.findContours`` returns the centres of the outermost foreground
    pixels. In theory the boundary lies ~0.5 px further out, but blur plus a
    global threshold that is not at the local mid-level already shifts the
    boundary outward, so the pipeline default is 0 (chosen on development
    scenes only; see docs/ALGORITHM.md). Exposed for experimentation.
    """
    c = as_points(contour_px)
    if offset_px == 0 or len(c) < 3:
        return c
    t = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    n = np.c_[t[:, 1], -t[:, 0]]
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)
    if signed_area(c) < 0:
        n = -n
    return c + offset_px * n


def measure_contour(mapping: PlaneMapping, contour_px, boundary_offset_px: float = 0.0,
                    point_sigma_px: float = CONTOUR_SIGMA_PX) -> Measurement:
    """Minimum-area rectangle of an object silhouette, computed *on the plane*."""
    raw = as_points(contour_px)
    if len(raw) < 4:
        raise GeometryError("contour has too few points")
    c = offset_contour(raw, boundary_offset_px)
    plane = mapping.to_plane(c)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(plane.astype(np.float32))
    if min(rw, rh) <= 0:
        raise GeometryError("degenerate contour")
    box_plane = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float64)
    box_img = mapping.to_image(box_plane)
    area = polygon_area(plane)
    m = Measurement("object", box_img, box_plane, width_mm=float(max(rw, rh)), height_mm=float(min(rw, rh)),
                    area_mm2=area, perimeter_mm=polygon_perimeter(plane),
                    rectangularity=float(area / (rw * rh)), contour_px=raw)
    sides = side_lengths(box_plane)
    long_idx = int(np.argmax(sides[:2]))
    m.uncertainty_mm = mapping.length_uncertainty_mm(box_img[long_idx], box_img[(long_idx + 1) % 4], point_sigma_px)
    m.warnings.append("automatic segmentation: silhouette-based, verify the outline visually")
    if m.rectangularity < 0.85:
        m.warnings.append("object is not rectangular; width/height are its minimum-area bounding rectangle")
    _extrapolation_warning(mapping, plane, m)
    return m


def _extrapolation_warning(mapping: PlaneMapping, plane_pts, m: Measurement) -> None:
    f = mapping.extrapolation_factor(plane_pts)
    if f > EXTRAPOLATION_WARN:
        m.warnings.append(f"far from the marker ({f:.1f} marker widths); errors grow with distance")


# --------------------------------------------------------------------------- pipeline
@dataclass
class FrameResult:
    frame: np.ndarray
    mode: Mode
    status: str  # ok | no_marker | invalid_geometry | waiting | invalid_selection | no_objects
    message: str
    marker: MarkerDetection | None = None
    mapping: PlaneMapping | None = None
    measurements: list[Measurement] = field(default_factory=list)
    selected: int | None = None
    pending_points: list = field(default_factory=list)
    detection: DetectionResult | None = None
    exclusion_polygon: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    @property
    def has_measurement(self) -> bool:
        return self.status == "ok" and bool(self.measurements)

    @property
    def primary(self) -> Measurement | None:
        if not self.has_measurement:
            return None
        return self.measurements[self.selected if self.selected is not None else 0]

    def to_dict(self) -> dict:
        d = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.timestamp)),
            "mode": self.mode.value,
            "status": self.status,
            "message": self.message,
            "image_size_px": [int(self.frame.shape[1]), int(self.frame.shape[0])],
            "warnings": list(self.warnings),
            "marker": None,
            "measurements": [m.to_dict() for m in self.measurements] if self.status == "ok" else [],
            "selected_index": self.selected,
        }
        if self.marker is not None:
            d["marker"] = {"id": self.marker.marker_id, "corners_px": np.round(self.marker.corners, 3).tolist(),
                           "other_ids_visible": self.marker.other_ids}
        if self.mapping is not None:
            d["marker"].update({
                "size_mm": self.mapping.marker_size_mm,
                "side_px": round(self.mapping.marker_side_px, 2),
                "mm_per_px_at_marker": round(self.mapping.mm_per_px(), 5),
                "homography_image_to_plane": np.round(self.mapping.image_to_plane, 10).tolist(),
            })
        return d


class MeasurementPipeline:
    """Frame -> (undistort) -> marker -> plane mapping -> measurements, for one mode."""

    def __init__(self, marker_size_mm: float = 50.0, detector: MarkerDetector | None = None,
                 detection_params: DetectionParams | None = None, undistorter=None,
                 boundary_offset_px: float = 0.0):
        if not marker_size_mm or marker_size_mm <= 0:
            raise ValueError("marker size must be positive")
        self.marker_size_mm = float(marker_size_mm)
        self.detector = detector or MarkerDetector()
        self.params = detection_params or DetectionParams()
        self.undistorter = undistorter
        self.boundary_offset_px = boundary_offset_px

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        return self.undistorter(frame) if self.undistorter is not None else frame

    def marker_exclusion_polygon(self, mapping: PlaneMapping) -> np.ndarray:
        s = mapping.marker_size_mm
        m = self.params.marker_margin * s
        square = np.array([[-m, -m], [s + m, -m], [s + m, s + m], [-m, s + m]])
        try:
            return mapping.to_image(square)
        except GeometryError:
            # Margin crosses the vanishing line: fall back to an image-space expansion.
            c = mapping.marker_corners_px
            centre = c.mean(axis=0)
            return centre + (c - centre) * (1 + 2 * self.params.marker_margin)

    def analyze(self, frame: np.ndarray, mode: Mode | str = Mode.MANUAL, points=(),
                select_point=None, preprocessed: bool = False) -> FrameResult:
        mode = Mode(mode)
        if frame is None or frame.size == 0:
            raise ValueError("empty frame")
        img = frame if preprocessed else self.preprocess(frame)
        pts = [tuple(map(float, p)) for p in points]
        res = FrameResult(img, mode, "no_marker", "", pending_points=pts)

        marker = self.detector.detect(img)
        if marker is None:
            name = f"{self.detector.dictionary_name} id {self.detector.marker_id}"
            _, ids = self.detector.detect_all(img)
            extra = f" (other ids visible: {sorted(set(ids))})" if ids else ""
            res.message = f"Reference marker {name} NOT detected - no measurement{extra}"
            return res
        res.marker = marker
        if marker.duplicate_count > 1:
            res.warnings.append(f"marker id {marker.marker_id} seen {marker.duplicate_count} times; using the largest")
        try:
            mapping = PlaneMapping.from_marker(marker.corners, self.marker_size_mm)
        except GeometryError as e:
            res.status, res.message = "invalid_geometry", f"Unusable marker geometry: {e}"
            return res
        res.mapping = mapping
        res.warnings.extend(mapping.warnings)

        if mode is Mode.MANUAL:
            self._manual(res, mapping, pts)
        elif mode is Mode.DISTANCE:
            self._distance(res, mapping, pts)
        else:
            self._auto(res, mapping, img, select_point)
        return res

    def _manual(self, res: FrameResult, mapping: PlaneMapping, pts) -> None:
        if len(pts) < 4:
            res.status = "waiting"
            res.message = f"Click corner {len(pts) + 1} of 4 (TL, TR, BR, BL)"
            return
        try:
            res.measurements = [measure_quad(mapping, pts[:4])]
            res.status, res.message, res.selected = "ok", "Manual 4-corner measurement", 0
        except GeometryError as e:
            res.status, res.message = "invalid_selection", f"Invalid selection: {e}. Press C to reset."

    def _distance(self, res: FrameResult, mapping: PlaneMapping, pts) -> None:
        if len(pts) < 2:
            res.status = "waiting"
            res.message = f"Click point {len(pts) + 1} of 2"
            return
        try:
            res.measurements = [measure_distance(mapping, pts[0], pts[1])]
            res.status, res.message, res.selected = "ok", "Two-point distance", 0
        except GeometryError as e:
            res.status, res.message = "invalid_selection", f"Invalid selection: {e}. Press C to reset."

    def _auto(self, res: FrameResult, mapping: PlaneMapping, img, select_point) -> None:
        res.exclusion_polygon = self.marker_exclusion_polygon(mapping)
        det = detect_objects(img, self.params, [res.exclusion_polygon])
        res.detection = det
        for obj in det.objects:
            try:
                res.measurements.append(measure_contour(mapping, obj.contour, self.boundary_offset_px))
            except GeometryError:
                continue  # e.g. contour crossing the vanishing line; skipped, not guessed
        if not res.measurements:
            res.status, res.message = "no_objects", "No object found. Tune thresholds (T) or use manual mode (M)"
            return
        res.status = "ok"
        res.selected = 0
        if select_point is not None:
            for i, m in enumerate(res.measurements):
                c = m.contour_px.reshape(-1, 1, 2).astype(np.float32)
                if cv2.pointPolygonTest(c, (float(select_point[0]), float(select_point[1])), False) >= 0:
                    res.selected = i
                    break
        n = len(res.measurements)
        res.message = f"Automatic: {n} candidate{'s' if n != 1 else ''} (may be ambiguous)"
