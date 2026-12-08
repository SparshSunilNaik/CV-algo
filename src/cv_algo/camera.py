"""Frame sources: webcam, video file or a still image, with explicit failure modes."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

BACKENDS = {
    "auto": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
    "avfoundation": cv2.CAP_AVFOUNDATION,
}


class CameraError(RuntimeError):
    """Camera/video could not be opened or stopped delivering frames."""


def _permission_hint() -> str:
    if sys.platform.startswith("win"):
        return "Check Settings > Privacy & security > Camera (allow desktop apps) and close other apps using it."
    if sys.platform == "darwin":
        return "Check System Settings > Privacy & Security > Camera and allow your terminal/Python."
    return "Check that /dev/video* exists and your user is in the 'video' group."


class FrameSource:
    """Uniform ``read()`` over camera / video / image.

    ``read()`` returns a BGR frame, or ``None`` at the end of a video. A camera
    that stops delivering frames raises :class:`CameraError` after
    ``max_failures`` consecutive failed reads (e.g. it was unplugged).
    """

    def __init__(self, kind: str, description: str, cap: cv2.VideoCapture | None = None,
                 image: np.ndarray | None = None, max_failures: int = 30):
        self.kind = kind
        self.description = description
        self._cap = cap
        self._image = image
        self._failures = 0
        self.max_failures = max_failures
        self.warnings: list[str] = []

    # ---------------------------------------------------------------- factories
    @classmethod
    def camera(cls, index: int = 0, width: int | None = None, height: int | None = None,
               backend: str = "auto") -> "FrameSource":
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; choose from {list(BACKENDS)}")
        api = BACKENDS[backend]
        if backend == "auto" and sys.platform.startswith("win"):
            api = cv2.CAP_DSHOW  # opens much faster than MSMF on most Windows laptops
        cap = cv2.VideoCapture(int(index), api)
        if not cap.isOpened() and api != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(int(index), cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Could not open camera index {index}. Is a webcam connected, and is the index right? "
                f"Try --camera 1, or --list-cameras. {_permission_hint()}")
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise CameraError(f"Camera {index} opened but returned no frame (permission denied or in use?). "
                              f"{_permission_hint()}")
        src = cls("camera", f"camera {index}", cap=cap)
        h, w = frame.shape[:2]
        if (width and w != width) or (height and h != height):
            src.warnings.append(f"requested {width}x{height}, camera delivers {w}x{h}")
        return src

    @classmethod
    def video(cls, path) -> "FrameSource":
        path = Path(path)
        if not path.is_file():
            raise CameraError(f"video file not found: {path}")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise CameraError(f"could not open video {path} (unsupported codec?)")
        return cls("video", str(path), cap=cap)

    @classmethod
    def still(cls, path) -> "FrameSource":
        image = load_image(path)
        return cls("image", str(path), image=image)

    # ---------------------------------------------------------------- reading
    def read(self) -> np.ndarray | None:
        if self._image is not None:
            return self._image.copy()
        if self._cap is None:
            raise CameraError("source is closed")
        ok, frame = self._cap.read()
        if ok and frame is not None:
            self._failures = 0
            return frame
        if self.kind == "video":
            return None  # end of file
        self._failures += 1
        if self._failures >= self.max_failures:
            raise CameraError(f"{self.description} stopped delivering frames (disconnected?)")
        return None

    @property
    def is_live(self) -> bool:
        return self.kind == "camera"

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def load_image(path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    # imdecode handles non-ASCII paths on Windows, unlike imread.
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not decode image: {path}")
    return img


def list_cameras(max_index: int = 5) -> list[tuple[int, int, int]]:
    """Probe indices 0..max_index-1; returns (index, width, height) for working cameras."""
    found = []
    for i in range(max_index):
        api = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(i, api)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                found.append((i, frame.shape[1], frame.shape[0]))
        cap.release()
    return found
