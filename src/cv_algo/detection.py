"""Classical object segmentation for automatic measurement.

This is deliberately simple and *ambiguous by nature*: it finds regions that
contrast with a fairly uniform background. It cannot know what "the object" is,
it will merge touching objects, and it measures the visible silhouette. The
manual four-corner mode is the dependable fallback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

METHODS = ("otsu", "adaptive", "canny", "saturation")


@dataclass
class DetectionParams:
    method: str = "otsu"  # otsu | adaptive | canny | saturation
    blur_ksize: int = 5  # Gaussian kernel (odd; 0/1 disables)
    canny_low: int = 40
    canny_high: int = 120
    adaptive_block: int = 51  # odd
    adaptive_c: int = 8
    morph_kernel: int = 5  # odd; 0/1 disables
    min_area_frac: float = 0.0015  # reject contours smaller than this fraction of the frame
    max_area_frac: float = 0.6
    reject_border: bool = True  # drop contours touching the image border (likely cut off)
    marker_margin: float = 0.45  # exclusion zone around the marker, in marker side lengths
    max_objects: int = 6

    def validated(self) -> "DetectionParams":
        if self.method not in METHODS:
            raise ValueError(f"unknown detection method {self.method!r}; choose from {METHODS}")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectedObject:
    contour: np.ndarray  # (N, 2) int pixel coordinates
    area_px: float
    centroid_px: tuple[float, float]


@dataclass
class DetectionResult:
    objects: list[DetectedObject]
    mask: np.ndarray  # binary foreground mask (for debugging / tuning)
    rejected: dict = field(default_factory=dict)  # reason -> count


def _odd(k: int) -> int:
    k = int(k)
    return k if k % 2 == 1 else k + 1


def foreground_mask(image: np.ndarray, params: DetectionParams) -> np.ndarray:
    """Binary mask (255 = candidate object pixels)."""
    p = params.validated()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    if p.blur_ksize and p.blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (_odd(p.blur_ksize), _odd(p.blur_ksize)), 0)

    if p.method == "otsu":
        t, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Polarity: whichever class dominates the image border is background.
        border = np.concatenate([gray[:8].ravel(), gray[-8:].ravel(), gray[:, :8].ravel(), gray[:, -8:].ravel()])
        if np.median(border) > t:
            mask = cv2.bitwise_not(mask)
    elif p.method == "adaptive":
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                     max(3, _odd(p.adaptive_block)), p.adaptive_c)
    elif p.method == "saturation":
        if image.ndim != 3:
            raise ValueError("saturation method needs a colour image")
        sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]
        if p.blur_ksize and p.blur_ksize > 1:
            sat = cv2.GaussianBlur(sat, (_odd(p.blur_ksize), _odd(p.blur_ksize)), 0)
        _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # canny
        edges = cv2.Canny(gray, p.canny_low, p.canny_high)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        # Fill closed outlines so area/shape tests are meaningful.
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        mask = np.zeros_like(edges)
        cv2.drawContours(mask, cnts, -1, 255, thickness=cv2.FILLED)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8))  # undo the 1px dilation

    if p.morph_kernel and p.morph_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(p.morph_kernel), _odd(p.morph_kernel)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def detect_objects(image: np.ndarray, params: DetectionParams | None = None,
                   exclusion_polygons: list[np.ndarray] | None = None) -> DetectionResult:
    """Find candidate objects; contours overlapping any exclusion polygon are rejected.

    Objects touching the marker region are rejected rather than clipped, so a
    truncated contour can never be reported as a full object.
    """
    p = (params or DetectionParams()).validated()
    mask = foreground_mask(image, p)
    h, w = mask.shape
    excl = np.zeros_like(mask)
    for poly in exclusion_polygons or []:
        cv2.fillPoly(excl, [np.round(np.asarray(poly)).astype(np.int32).reshape(-1, 1, 2)], 255)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    frame_area = float(h * w)
    rejected: dict[str, int] = {}
    objects: list[DetectedObject] = []

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for c in contours:
        area = cv2.contourArea(c)
        if area < p.min_area_frac * frame_area:
            reject("too_small")
            continue
        if area > p.max_area_frac * frame_area:
            reject("too_large")
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if p.reject_border and (x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1):
            reject("touches_image_border")
            continue
        if exclusion_polygons:
            cmask = np.zeros_like(mask)
            cv2.drawContours(cmask, [c], -1, 255, thickness=cv2.FILLED)
            if cv2.countNonZero(cv2.bitwise_and(cmask, excl)):
                reject("overlaps_marker_region")
                continue
        m = cv2.moments(c)
        objects.append(DetectedObject(c.reshape(-1, 2), float(area), (m["m10"] / m["m00"], m["m01"] / m["m00"])))

    objects.sort(key=lambda o: o.area_px, reverse=True)
    if len(objects) > p.max_objects:
        rejected["over_max_objects"] = len(objects) - p.max_objects
        objects = objects[: p.max_objects]
    return DetectionResult(objects, mask, rejected)
