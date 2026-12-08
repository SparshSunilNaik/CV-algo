"""Planar projective geometry used by the measurement pipeline.

Conventions
-----------
* Image coordinates are OpenCV pixel coordinates: x to the right, y downwards,
  integer values at pixel *centres*.
* Plane coordinates are millimetres in the *marker frame*: the origin is the
  marker's top-left corner (ArUco corner 0), +X runs along the marker's top
  edge (corner 0 -> corner 1) and +Y along its left edge (corner 0 -> corner 3).
  Because the marker defines the frame, distances are independent of how the
  marker is rotated on the table.
* A homography ``H`` maps homogeneous image points to homogeneous plane points
  (``H_img_to_plane``) or the reverse.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class GeometryError(ValueError):
    """Raised when points or a transform are degenerate or otherwise unusable."""


def as_points(points, n: int | None = None) -> np.ndarray:
    """Return ``points`` as a finite float64 ``(N, 2)`` array, optionally checking ``N``."""
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not np.all(np.isfinite(arr)):
        raise GeometryError("points contain NaN or infinite values")
    if n is not None and len(arr) != n:
        raise GeometryError(f"expected {n} points, got {len(arr)}")
    return arr


def signed_area(polygon) -> float:
    """Shoelace signed area. Positive for clockwise order in image (y-down) coordinates."""
    p = as_points(polygon)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_area(polygon) -> float:
    return abs(signed_area(polygon))


def polygon_perimeter(polygon) -> float:
    p = as_points(polygon)
    return float(np.sum(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)))


def side_lengths(polygon) -> np.ndarray:
    """Lengths of edges p0->p1, p1->p2, ..., p(n-1)->p0."""
    p = as_points(polygon)
    return np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)


def interior_angles_deg(polygon) -> np.ndarray:
    """Interior angle at every vertex of a simple polygon, in degrees."""
    p = as_points(polygon)
    prev_v = np.roll(p, 1, axis=0) - p
    next_v = np.roll(p, -1, axis=0) - p
    cos = np.sum(prev_v * next_v, axis=1) / (
        np.linalg.norm(prev_v, axis=1) * np.linalg.norm(next_v, axis=1) + 1e-300
    )
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def is_convex_polygon(polygon, eps: float = 1e-9) -> bool:
    """True when every turn has the same (non-zero) orientation."""
    p = as_points(polygon)
    if len(p) < 3:
        return False
    e1 = np.roll(p, -1, axis=0) - p
    e2 = np.roll(p, -2, axis=0) - np.roll(p, -1, axis=0)
    cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    scale = np.max(np.abs(p)) ** 2 + 1.0
    if np.any(np.abs(cross) <= eps * scale):
        return False
    return bool(np.all(cross > 0) or np.all(cross < 0))


def order_quad(points) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left (image y-down).

    Points are sorted by angle around their centroid, which yields a simple
    (non self-intersecting) clockwise polygon no matter in which order the
    user clicked them. The sequence is then rotated so it starts at the point
    with the smallest ``x + y`` (the visually top-left corner).
    """
    p = as_points(points, 4)
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]  # increasing angle == clockwise on screen (y down)
    start = int(np.argmin(p[:, 0] + p[:, 1]))
    return np.roll(p, -start, axis=0)


def _min_triangle_area(points: np.ndarray) -> float:
    """Smallest area of any triangle formed by 3 of the given 4 points."""
    best = np.inf
    for skip in range(4):
        tri = np.delete(points, skip, axis=0)
        best = min(best, polygon_area(tri))
    return float(best)


def _normalisation(points: np.ndarray) -> np.ndarray:
    """Hartley normalisation: centroid at origin, mean distance sqrt(2)."""
    c = points.mean(axis=0)
    d = np.mean(np.linalg.norm(points - c, axis=1))
    if d <= 0:
        raise GeometryError("all points coincide")
    s = np.sqrt(2.0) / d
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def homography_from_points(src, dst, min_triangle_area: float = 1e-6) -> np.ndarray:
    """Estimate the homography mapping ``src`` -> ``dst`` with the normalised DLT.

    Raises :class:`GeometryError` for degenerate configurations (fewer than 4
    points, three collinear points in a 4-point set, or a rank-deficient
    system).
    """
    src = as_points(src)
    dst = as_points(dst)
    if len(src) != len(dst) or len(src) < 4:
        raise GeometryError("need at least 4 point correspondences")
    if len(src) == 4:
        for name, pts in (("source", src), ("destination", dst)):
            scale = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) ** 2
            if scale <= 0 or _min_triangle_area(pts) <= min_triangle_area * scale:
                raise GeometryError(f"{name} points are (nearly) collinear")

    t_src = _normalisation(src)
    t_dst = _normalisation(dst)
    hs = np.c_[src, np.ones(len(src))] @ t_src.T
    hd = np.c_[dst, np.ones(len(dst))] @ t_dst.T

    rows = []
    for (x, y, _), (u, v, _) in zip(hs, hd):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    a = np.asarray(rows)
    _, s, vt = np.linalg.svd(a, full_matrices=True)
    # The 8th singular value must be clearly non-zero, otherwise the null space
    # is more than one-dimensional and the homography is not unique.
    if s[7] < 1e-10 * s[0]:
        raise GeometryError("degenerate point configuration (rank-deficient DLT system)")
    hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(t_dst) @ hn @ t_src
    if abs(h[2, 2]) < 1e-12:
        raise GeometryError("homography normalisation failed (H[2,2] ~ 0)")
    h = h / h[2, 2]
    if not np.all(np.isfinite(h)) or abs(np.linalg.det(h)) < 1e-15:
        raise GeometryError("homography is singular")
    return h


def apply_homography(h: np.ndarray, points) -> np.ndarray:
    """Map ``(N, 2)`` points through ``h``. Rejects points on/behind the vanishing line."""
    p = as_points(points)
    hp = np.c_[p, np.ones(len(p))] @ np.asarray(h, dtype=np.float64).T
    w = hp[:, 2]
    if np.any(np.abs(w) < 1e-12) or (np.any(w > 0) and np.any(w < 0)):
        raise GeometryError("point lies on or beyond the plane's vanishing line")
    return hp[:, :2] / w[:, None]


def local_scale(h: np.ndarray, point, step: float = 0.5) -> float:
    """Isotropic scale (output units per input unit) of ``h`` near ``point``.

    Computed as sqrt(|det J|) of a finite-difference Jacobian, i.e. the
    square root of the local area magnification.
    """
    p = as_points(point, 1)[0]
    pts = np.array([p, p + [step, 0], p + [0, step]])
    m = apply_homography(h, pts)
    j = np.c_[(m[1] - m[0]) / step, (m[2] - m[0]) / step]
    return float(np.sqrt(abs(np.linalg.det(j))))


@dataclass
class PlaneMapping:
    """Image <-> physical-plane transform established by one reference marker."""

    image_to_plane: np.ndarray
    plane_to_image: np.ndarray
    marker_size_mm: float
    marker_corners_px: np.ndarray
    warnings: list[str] = field(default_factory=list)

    # Quality thresholds (pixels / ratios); see docs/ALGORITHM.md.
    MIN_MARKER_SIDE_PX = 12.0
    SMALL_MARKER_SIDE_PX = 40.0
    STRONG_PERSPECTIVE_RATIO = 0.6
    EXTRAPOLATION_WARN_FACTOR = 6.0

    @classmethod
    def from_marker(cls, corners_px, marker_size_mm: float) -> "PlaneMapping":
        """Build the mapping from the 4 detected marker corners (ArUco order TL, TR, BR, BL)."""
        if not marker_size_mm or marker_size_mm <= 0 or not np.isfinite(marker_size_mm):
            raise GeometryError("marker size must be a positive number of millimetres")
        corners = as_points(corners_px, 4)
        if not is_convex_polygon(corners):
            raise GeometryError("marker corners do not form a convex quadrilateral")
        sides = side_lengths(corners)
        if sides.min() < cls.MIN_MARKER_SIDE_PX:
            raise GeometryError(
                f"marker too small in image ({sides.min():.1f}px side); move closer"
            )
        s = float(marker_size_mm)
        plane = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float64)
        h = homography_from_points(corners, plane)
        h_inv = np.linalg.inv(h)
        h_inv /= h_inv[2, 2]

        warnings: list[str] = []
        if sides.min() < cls.SMALL_MARKER_SIDE_PX:
            warnings.append(
                f"marker is small in the image ({sides.min():.0f}px); precision reduced"
            )
        ratio = sides.min() / sides.max()
        if ratio < cls.STRONG_PERSPECTIVE_RATIO:
            warnings.append(
                f"strong perspective (marker side ratio {ratio:.2f}); view more head-on"
            )
        return cls(h, h_inv, s, corners, warnings)

    # ------------------------------------------------------------------ mapping
    def to_plane(self, points) -> np.ndarray:
        return apply_homography(self.image_to_plane, points)

    def to_image(self, points) -> np.ndarray:
        return apply_homography(self.plane_to_image, points)

    # ------------------------------------------------------------------ metrics
    @property
    def marker_center_px(self) -> np.ndarray:
        return self.to_image([[self.marker_size_mm / 2, self.marker_size_mm / 2]])[0]

    @property
    def marker_side_px(self) -> float:
        return float(np.mean(side_lengths(self.marker_corners_px)))

    def mm_per_px(self, point=None) -> float:
        """Local physical size of one pixel at ``point`` (default: marker centre)."""
        if point is None:
            point = self.marker_center_px
        return local_scale(self.image_to_plane, point)

    def extrapolation_factor(self, plane_points) -> float:
        """Max distance of ``plane_points`` from the marker centre, in marker side lengths."""
        p = as_points(plane_points)
        c = np.array([self.marker_size_mm / 2, self.marker_size_mm / 2])
        return float(np.max(np.linalg.norm(p - c, axis=1)) / self.marker_size_mm)

    def length_uncertainty_mm(self, img_a, img_b, point_sigma_px: float,
                              marker_corner_sigma_px: float = 0.3) -> float:
        """Rough 1-sigma uncertainty of the physical distance between two image points.

        Combines (a) localisation noise of the two end points, scaled by the
        local mm/px at each end, and (b) the relative scale error induced by
        marker-corner noise (~sigma*sqrt(2)/side). It ignores lens distortion,
        non-coplanarity and print-scale errors, so treat it as a lower bound.
        """
        a = as_points(img_a, 1)
        b = as_points(img_b, 1)
        length = float(np.linalg.norm(self.to_plane(b)[0] - self.to_plane(a)[0]))
        ends = np.hypot(point_sigma_px * self.mm_per_px(a), point_sigma_px * self.mm_per_px(b))
        rel_scale = marker_corner_sigma_px * np.sqrt(2.0) / max(self.marker_side_px, 1e-9)
        return float(np.hypot(ends, length * rel_scale))
