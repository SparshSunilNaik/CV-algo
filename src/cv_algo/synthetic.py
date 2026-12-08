"""Physically consistent synthetic scenes for testing without a webcam.

A virtual pinhole camera (intrinsics ``K``, pose ``R, t``) observes the
plane Z = 0. Every pixel is produced by projecting plane geometry, so the
marker and the objects are exactly coplanar and the ground-truth dimensions are
known. The plane->image homography is ``H = K [r1 r2 t]``.

Rendering is supersampled and box-filtered (``INTER_AREA``) for anti-aliasing;
optional lens distortion, blur, noise, illumination gradient and JPEG
compression degrade the image in a controlled, seedable way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import apply_homography
from .marker import DEFAULT_DICTIONARY, generate_marker_image


@dataclass
class RectObject:
    """A flat rectangle lying on the plane (dimensions in mm)."""

    name: str
    center_mm: tuple[float, float]
    width_mm: float
    height_mm: float
    angle_deg: float = 0.0
    color_bgr: tuple[int, int, int] = (150, 60, 30)

    def corners_mm(self) -> np.ndarray:
        w, h = self.width_mm / 2, self.height_mm / 2
        local = np.array([[-w, -h], [w, -h], [w, h], [-w, h]], dtype=np.float64)
        a = np.radians(self.angle_deg)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return local @ rot.T + np.asarray(self.center_mm, dtype=np.float64)


@dataclass
class VirtualCamera:
    image_size: tuple[int, int] = (1280, 720)  # (width, height)
    focal_px: float = 1000.0
    distance_mm: float = 500.0  # along the optical axis to the look-at point
    pitch_deg: float = 0.0  # tilt about the camera X axis
    yaw_deg: float = 0.0  # tilt about the camera Y axis
    roll_deg: float = 0.0  # rotation about the optical axis
    look_at_mm: tuple[float, float] = (0.0, 0.0)  # plane point at the image centre

    @property
    def camera_matrix(self) -> np.ndarray:
        w, h = self.image_size
        return np.array([[self.focal_px, 0, (w - 1) / 2], [0, self.focal_px, (h - 1) / 2], [0, 0, 1.0]])

    def rotation(self) -> np.ndarray:
        p, y, r = np.radians([self.pitch_deg, self.yaw_deg, self.roll_deg])
        rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        return rz @ rx @ ry

    def plane_to_image(self) -> np.ndarray:
        r = self.rotation()
        look = np.array([self.look_at_mm[0], self.look_at_mm[1], 0.0])
        t = np.array([0.0, 0.0, self.distance_mm]) - r @ look
        h = self.camera_matrix @ np.c_[r[:, 0], r[:, 1], t]
        return h / h[2, 2]


@dataclass
class SyntheticScene:
    image: np.ndarray
    plane_to_image: np.ndarray  # ideal (undistorted) homography
    marker_size_mm: float
    marker_corners_px: np.ndarray  # ground truth, in the delivered (possibly distorted) image
    objects: list[RectObject]
    object_corners_px: list[np.ndarray]  # ground truth, delivered image
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def _distort_points(points: np.ndarray, k: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Map ideal pixel coordinates to distorted pixel coordinates."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    norm = (np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(k).T)
    obj = np.c_[norm[:, :2], np.ones(len(pts))].reshape(-1, 1, 3)
    out, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), k, dist)
    return out.reshape(-1, 2)


def render_scene(objects: list[RectObject], camera: VirtualCamera | None = None,
                 marker_size_mm: float = 50.0, marker_center_mm: tuple[float, float] = (0.0, 0.0),
                 marker_angle_deg: float = 0.0, marker_id: int = 0,
                 dictionary: str = DEFAULT_DICTIONARY, draw_marker: bool = True,
                 background_bgr: tuple[int, int, int] = (205, 210, 215),
                 paper_margin_mm: float | None = None,
                 illumination_gradient: float = 0.0, blur_sigma: float = 0.0,
                 noise_sigma: float = 0.0, dist_coeffs=None, jpeg_quality: int | None = None,
                 supersample: int = 3, seed: int = 0) -> SyntheticScene:
    """Render a scene of ``objects`` and an ArUco marker on a common plane."""
    camera = camera or VirtualCamera()
    rng = np.random.default_rng(seed)
    w, h = camera.image_size
    ss = int(supersample)
    h_ideal = camera.plane_to_image()
    # Low-res pixel-centre coordinates -> supersampled coordinates (box filter alignment).
    s = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
    h_hi = s @ h_ideal
    canvas = np.empty((h * ss, w * ss, 3), np.uint8)
    canvas[:] = background_bgr

    def fill(poly_mm: np.ndarray, color) -> None:
        pts = apply_homography(h_hi, poly_mm)
        cv2.fillPoly(canvas, [np.round(pts * 16).astype(np.int32)], color, cv2.LINE_AA, shift=4)

    a = np.radians(marker_angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    mc = np.asarray(marker_center_mm, dtype=np.float64)
    half = marker_size_mm / 2
    marker_plane = np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) @ rot.T + mc

    if draw_marker:
        margin = marker_size_mm * 0.4 if paper_margin_mm is None else paper_margin_mm
        paper = np.array([[-half - margin, -half - margin], [half + margin, -half - margin],
                          [half + margin, half + margin], [-half - margin, half + margin]]) @ rot.T + mc
        fill(paper, (250, 250, 250))
    for obj in objects:
        fill(obj.corners_mm(), obj.color_bgr)

    if draw_marker:
        n = 6 * 60
        tex = generate_marker_image(dictionary, marker_id, n, quiet_zone_px=0)
        # texture pixel-centre coords u in [-0.5, n-0.5] -> marker-local mm in [0, size]
        k = marker_size_mm / n
        tex_to_local = np.array([[k, 0, 0.5 * k - half], [0, k, 0.5 * k - half], [0, 0, 1.0]])
        local_to_plane = np.array([[rot[0, 0], rot[0, 1], mc[0]], [rot[1, 0], rot[1, 1], mc[1]], [0, 0, 1.0]])
        m = h_hi @ local_to_plane @ tex_to_local
        warped = cv2.warpPerspective(tex, m, (w * ss, h * ss), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        alpha = cv2.warpPerspective(np.full_like(tex, 255), m, (w * ss, h * ss), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) / 255
        # Light-grey "white" print and near-black ink, like a real printout.
        marker_rgb = 20 + warped.astype(np.float32) * (245 - 20) / 255
        canvas = (canvas * (1 - alpha[..., None]) + marker_rgb[..., None] * alpha[..., None]).astype(np.uint8)

    img = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)

    if illumination_gradient:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = 1.0 - illumination_gradient * (0.6 * xx / w + 0.4 * yy / h)
        img *= g[..., None]

    k_mat = camera.camera_matrix
    dist = None
    if dist_coeffs is not None:
        dist = np.asarray(dist_coeffs, dtype=np.float64).ravel()
        grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1)
        ideal = cv2.undistortPoints(grid.reshape(-1, 1, 2), k_mat, dist, P=k_mat).reshape(h, w, 2)
        img = cv2.remap(img, ideal[..., 0], ideal[..., 1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)

    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    if noise_sigma > 0:
        img = img + rng.normal(0, noise_sigma, img.shape).astype(np.float32)
    out = np.clip(np.round(img), 0, 255).astype(np.uint8)
    if jpeg_quality:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    def gt(points_mm):
        p = apply_homography(h_ideal, points_mm)
        return _distort_points(p, k_mat, dist) if dist is not None else p

    return SyntheticScene(
        image=out, plane_to_image=h_ideal, marker_size_mm=marker_size_mm,
        marker_corners_px=gt(marker_plane), objects=list(objects),
        object_corners_px=[gt(o.corners_mm()) for o in objects],
        camera_matrix=k_mat, dist_coeffs=dist,
        meta={"camera": camera.__dict__.copy(), "marker_center_mm": list(marker_center_mm),
              "marker_angle_deg": marker_angle_deg, "noise_sigma": noise_sigma,
              "blur_sigma": blur_sigma, "seed": seed},
    )


_COLORS = [(150, 60, 30), (40, 40, 170), (40, 120, 40), (90, 40, 110), (30, 30, 30), (120, 90, 20)]


def random_scene(seed: int, max_objects: int = 3, difficulty: str = "moderate") -> SyntheticScene:
    """Random but valid scene: everything visible, nothing overlapping.

    ``difficulty``: ``ideal`` (frontal, clean), ``moderate`` (tilt <= 30 deg,
    light noise/blur) or ``hard`` (tilt <= 45 deg, more noise, blur, JPEG,
    illumination gradient).
    """
    rng = np.random.default_rng(seed)
    for _attempt in range(200):
        if difficulty == "ideal":
            cam = VirtualCamera(distance_mm=rng.uniform(380, 520), roll_deg=rng.uniform(-10, 10),
                                focal_px=rng.uniform(900, 1100))
            noise, blur, jpeg, grad = 0.0, 0.0, None, 0.0
        elif difficulty == "moderate":
            cam = VirtualCamera(distance_mm=rng.uniform(380, 560), pitch_deg=rng.uniform(-30, 30),
                                yaw_deg=rng.uniform(-20, 20), roll_deg=rng.uniform(-180, 180),
                                focal_px=rng.uniform(850, 1100))
            noise, blur, jpeg, grad = rng.uniform(0, 2.0), rng.uniform(0, 0.8), None, rng.uniform(0, 0.15)
        elif difficulty == "hard":
            cam = VirtualCamera(distance_mm=rng.uniform(420, 650), pitch_deg=rng.uniform(-45, 45),
                                yaw_deg=rng.uniform(-25, 25), roll_deg=rng.uniform(-180, 180),
                                focal_px=rng.uniform(800, 1100))
            noise, blur, jpeg, grad = rng.uniform(1.5, 4.0), rng.uniform(0.5, 1.2), 85, rng.uniform(0.1, 0.3)
        else:
            raise ValueError(f"unknown difficulty {difficulty!r}")

        marker_c = rng.uniform(-80, 80, 2)
        marker_r = 50 * 0.5 * np.sqrt(2) + 25  # marker + paper bounding radius
        placed: list[tuple[np.ndarray, float]] = [(marker_c, marker_r)]
        objs = []
        for i in range(int(rng.integers(1, max_objects + 1))):
            for _ in range(50):
                wmm, hmm = rng.uniform(25, 120), rng.uniform(20, 90)
                c = rng.uniform(-150, 150, 2)
                r = 0.5 * np.hypot(wmm, hmm)
                if all(np.linalg.norm(c - pc) > r + pr + 10 for pc, pr in placed):
                    placed.append((c, r))
                    objs.append(RectObject(f"obj{i}", (float(c[0]), float(c[1])), float(wmm), float(hmm),
                                           float(rng.uniform(-90, 90)), _COLORS[int(rng.integers(len(_COLORS)))]))
                    break
        if not objs:
            continue
        cam.look_at_mm = tuple(np.mean([p for p, _ in placed], axis=0))
        h = cam.plane_to_image()
        try:
            pts = np.vstack([apply_homography(h, o.corners_mm()) for o in objs] +
                            [apply_homography(h, marker_c + np.array([[-60, -60], [60, -60], [60, 60], [-60, 60]]))])
        except ValueError:
            continue
        w_img, h_img = cam.image_size
        if pts[:, 0].min() < 15 or pts[:, 1].min() < 15 or pts[:, 0].max() > w_img - 15 or pts[:, 1].max() > h_img - 15:
            continue
        return render_scene(objs, cam, marker_center_mm=tuple(marker_c), marker_angle_deg=float(rng.uniform(-180, 180)),
                            noise_sigma=noise, blur_sigma=blur, jpeg_quality=jpeg, illumination_gradient=grad,
                            seed=seed)
    raise RuntimeError(f"could not generate a valid scene for seed {seed}")
