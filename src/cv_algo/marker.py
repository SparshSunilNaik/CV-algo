"""ArUco reference-marker detection and generation (OpenCV >= 4.7 ``cv2.aruco`` API)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULT_DICTIONARY = "DICT_4X4_50"
DEFAULT_MARKER_ID = 0
DEFAULT_MARKER_SIZE_MM = 50.0

_DICT_NAMES = [
    "DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
    "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_5X5_1000",
    "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000",
    "DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000",
    "DICT_ARUCO_ORIGINAL",
]


def _require_aruco() -> None:
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "ArucoDetector"):
        raise RuntimeError(
            "This OpenCV build lacks the cv2.aruco.ArucoDetector API (OpenCV >= 4.7). "
            "Install a single compatible wheel: python -m pip install 'opencv-contrib-python>=4.8,<6'"
        )


def available_dictionaries() -> list[str]:
    _require_aruco()
    return [n for n in _DICT_NAMES if hasattr(cv2.aruco, n)]


def get_dictionary(name: str = DEFAULT_DICTIONARY):
    _require_aruco()
    if name not in _DICT_NAMES or not hasattr(cv2.aruco, name):
        raise ValueError(f"unknown ArUco dictionary {name!r}; choose from {available_dictionaries()}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def marker_bits(dictionary: str, marker_id: int) -> np.ndarray:
    """Return the marker as a boolean module grid *including* the 1-module black border.

    ``True`` means white. For DICT_4X4_* this is a 6x6 grid.
    """
    d = get_dictionary(dictionary)
    if not 0 <= marker_id < len(d.bytesList):
        raise ValueError(f"marker id {marker_id} out of range for {dictionary}")
    modules = d.markerSize + 2
    px = 20
    img = cv2.aruco.generateImageMarker(d, int(marker_id), modules * px, borderBits=1)
    centres = (np.arange(modules) * px + px // 2).astype(int)
    return img[np.ix_(centres, centres)] > 127


def generate_marker_image(dictionary: str = DEFAULT_DICTIONARY, marker_id: int = DEFAULT_MARKER_ID,
                          side_px: int = 600, quiet_zone_px: int | None = None) -> np.ndarray:
    """Render the marker (black square of ``side_px``) with a white quiet zone, as uint8 gray."""
    bits = marker_bits(dictionary, marker_id)
    modules = bits.shape[0]
    # Nearest-neighbour upscaling of the module grid to exactly side_px pixels.
    idx = np.minimum((np.arange(side_px) * modules) // side_px, modules - 1)
    img = np.where(bits[np.ix_(idx, idx)], 255, 0).astype(np.uint8)
    q = side_px // modules if quiet_zone_px is None else int(quiet_zone_px)
    return cv2.copyMakeBorder(img, q, q, q, q, cv2.BORDER_CONSTANT, value=255)


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Total-least-squares line: returns (point on line, unit direction)."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c)
    return c, vt[0]


def _intersect(l1, l2) -> np.ndarray | None:
    (p1, d1), (p2, d2) = l1, l2
    a = np.array([d1, -d2]).T
    if abs(np.linalg.det(a)) < 1e-9:
        return None
    t = np.linalg.solve(a, p2 - p1)
    return p1 + t[0] * d1


def refine_corners_by_edges(gray: np.ndarray, corners: np.ndarray, samples: int = 40,
                            max_shift_px: float = 2.0) -> np.ndarray:
    """Sub-pixel corner refinement by fitting straight lines to the marker's outer edges.

    For each side, intensity profiles are sampled along the outward normal at
    many positions; the dark->bright mid-level crossing gives a sub-pixel edge
    point. A line is fitted to each side (with one outlier-rejection pass) and
    adjacent lines are intersected. Using the whole edge instead of a small
    window around each corner removes the inward bias of corner-window methods.
    Falls back to the input corners if anything looks unreliable.
    """
    corners = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    g = gray.astype(np.float32)
    centre = corners.mean(axis=0)
    side = float(np.mean(np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)))
    reach = float(np.clip(side / 6 * 0.7, 2.0, 10.0))  # stay within the black border module
    offsets = np.arange(-reach, reach + 1e-9, 0.1, dtype=np.float64)
    lines = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        n = np.array([d[1], -d[0]])
        if np.dot((a + b) / 2 - centre, n) < 0:
            n = -n  # outward
        ts = np.linspace(0.15, 0.85, samples)
        base = a[None, :] + ts[:, None] * (b - a)[None, :]
        pts = base[:, None, :] + offsets[None, :, None] * n[None, None, :]
        prof = cv2.remap(g, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        edge_pts = []
        k = len(offsets) // 4
        w = min(2.5, 0.6 * reach)
        for row, bp in zip(prof, base):
            dark, bright = np.median(row[:k]), np.median(row[-k:])
            if bright - dark < 20:
                continue
            # 1) coarse edge: first dark->bright mid-level crossing
            mid = 0.5 * (dark + bright)
            above = np.nonzero(row >= mid)[0]
            if len(above) == 0 or above[0] == 0:
                continue
            j = above[0]
            c = offsets[j - 1] + 0.1 * (mid - row[j - 1]) / max(row[j] - row[j - 1], 1e-6)
            # 2) unbiased edge: integrate the normalised "darkness" over a window
            #    around c. Any blur conserves this area, so the integral equals the
            #    distance from the window start to the edge (no pixel-phase bias,
            #    unlike the interpolated crossing above, which errs by up to ~0.08 px).
            if c - w - 0.3 < offsets[0] or c + w + 0.3 > offsets[-1]:
                continue
            inner, outer = row[offsets <= c - w], row[offsets >= c + w]
            dark, bright = np.median(inner[-k:]), np.median(outer[:k])
            if bright - dark < 20:
                continue
            win = np.abs(offsets - c) <= w
            dfrac = (bright - row[win]) / (bright - dark)
            pos = offsets[win][0] + 0.1 * (dfrac.sum() - 0.5 * (dfrac[0] + dfrac[-1]))
            edge_pts.append(bp + pos * n)
        if len(edge_pts) < samples // 3:
            return corners
        e = np.asarray(edge_pts)
        p0, dirn = _fit_line(e)
        resid = np.abs((e - p0) @ np.array([-dirn[1], dirn[0]]))
        keep = resid < max(0.5, 3 * np.median(resid))
        if keep.sum() < samples // 3:
            return corners
        lines.append(_fit_line(e[keep]))
    refined = []
    for i in range(4):
        p = _intersect(lines[(i - 1) % 4], lines[i])
        if p is None or np.linalg.norm(p - corners[i]) > max_shift_px:
            return corners
        refined.append(p)
    return np.asarray(refined)


@dataclass
class MarkerDetection:
    marker_id: int
    corners: np.ndarray  # (4, 2) float64, ArUco order: TL, TR, BR, BL of the marker itself
    other_ids: list[int] = field(default_factory=list)
    duplicate_count: int = 1

    @property
    def perimeter_px(self) -> float:
        c = self.corners
        return float(np.sum(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)))


class MarkerDetector:
    """Detects one specific ArUco marker (dictionary + id) with sub-pixel corner refinement."""

    def __init__(self, dictionary: str = DEFAULT_DICTIONARY, marker_id: int = DEFAULT_MARKER_ID,
                 subpixel: bool = True, edge_refine: bool = True):
        _require_aruco()
        self.edge_refine = edge_refine
        self.dictionary_name = dictionary
        self.marker_id = int(marker_id)
        self.dictionary = get_dictionary(dictionary)
        params = cv2.aruco.DetectorParameters()
        if subpixel:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            params.cornerRefinementWinSize = 5
            params.cornerRefinementMaxIterations = 50
            params.cornerRefinementMinAccuracy = 0.01
        self._detector = cv2.aruco.ArucoDetector(self.dictionary, params)

    def detect_all(self, image: np.ndarray) -> tuple[list[np.ndarray], list[int]]:
        if image is None or image.size == 0:
            raise ValueError("empty image")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return [], []
        return [np.asarray(c, dtype=np.float64).reshape(4, 2) for c in corners], [int(i) for i in ids.ravel()]

    def detect(self, image: np.ndarray) -> MarkerDetection | None:
        """Return the reference marker, or ``None`` when it is not (fully) visible.

        If the same id appears more than once the largest instance is used and
        ``duplicate_count`` records the ambiguity so the UI can warn about it.
        """
        corners, ids = self.detect_all(image)
        matches = [c for c, i in zip(corners, ids) if i == self.marker_id]
        if not matches:
            return None
        others = sorted({i for i in ids if i != self.marker_id})
        best = max(matches, key=lambda c: cv2.contourArea(c.astype(np.float32)))
        if self.edge_refine:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            best = refine_corners_by_edges(gray, best)
        return MarkerDetection(self.marker_id, best, others, len(matches))
