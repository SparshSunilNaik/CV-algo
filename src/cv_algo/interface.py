"""Interactive OpenCV window: state machine for keys/mouse and the main loop.

State machine
-------------
``AppState`` holds the only mutable UI state: mode, clicked points, the
auto-mode selection point, the frozen frame and toggles. Every transition goes
through :meth:`AppState.handle_key` / :meth:`AppState.handle_click`, so keyboard
and mouse behave identically on live, video and still-image sources.

* Switching mode (A/M/D) always clears points and selection.
* MANUAL: left clicks add corners until 4; a 5th click starts a new selection.
* DISTANCE: same with 2 points.
* AUTO: a left click selects the detected object under the cursor.
* Right click / U / Backspace removes the last point; C clears everything.

Measurements are recomputed from scratch on every displayed frame, so a lost
marker immediately removes the measurement instead of showing a stale value.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import CameraError, FrameSource
from .detection import METHODS
from .export import build_record, save_result
from .measurement import FrameResult, MeasurementPipeline, Mode
from .overlay import compose, text

WINDOW = "CV-algo measurement"
TUNING_WINDOW = "CV-algo detection tuning"
MASK_WINDOW = "CV-algo debug mask"

KEY_ESC = 27
KEY_BACKSPACE = 8


@dataclass
class AppState:
    mode: Mode = Mode.AUTO
    points: list = field(default_factory=list)
    select_point: tuple | None = None
    frozen: bool = False
    show_help: bool = True
    tuning: bool = False
    quit: bool = False

    def max_points(self) -> int:
        return {Mode.MANUAL: 4, Mode.DISTANCE: 2}.get(self.mode, 0)

    def set_mode(self, mode: Mode) -> None:
        self.mode = Mode(mode)
        self.clear()

    def clear(self) -> None:
        self.points = []
        self.select_point = None

    def undo(self) -> None:
        if self.points:
            self.points.pop()
        else:
            self.select_point = None

    def handle_click(self, x: float, y: float) -> None:
        if self.mode is Mode.AUTO:
            self.select_point = (float(x), float(y))
            return
        if len(self.points) >= self.max_points():
            self.points = []  # start a new selection
        self.points.append((float(x), float(y)))

    def handle_key(self, key: int) -> str | None:
        """Apply a key press. Returns an action for the caller ('save') or None."""
        if key < 0:
            return None
        ch = chr(key).lower() if 0 <= key < 256 else ""
        if key == KEY_ESC or ch == "q":
            self.quit = True
        elif ch == "a":
            self.set_mode(Mode.AUTO)
        elif ch == "m":
            self.set_mode(Mode.MANUAL)
        elif ch == "d":
            self.set_mode(Mode.DISTANCE)
        elif ch == "c":
            self.clear()
        elif ch == "u" or key == KEY_BACKSPACE:
            self.undo()
        elif ch == " ":
            self.frozen = not self.frozen
        elif ch == "h":
            self.show_help = not self.show_help
        elif ch == "t":
            self.tuning = not self.tuning
        elif ch == "s":
            return "save"
        return None


class FPSCounter:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.value: float | None = None
        self._last: float | None = None

    def tick(self) -> float | None:
        now = time.perf_counter()
        if self._last is not None:
            inst = 1.0 / max(now - self._last, 1e-6)
            self.value = inst if self.value is None else (1 - self.alpha) * self.value + self.alpha * inst
        self._last = now
        return self.value


_TRACKBARS = [  # name, max, getter, setter
    ("method", len(METHODS) - 1, lambda p: METHODS.index(p.method), lambda p, v: setattr(p, "method", METHODS[v])),
    ("blur", 21, lambda p: p.blur_ksize, lambda p, v: setattr(p, "blur_ksize", v)),
    ("canny low", 255, lambda p: p.canny_low, lambda p, v: setattr(p, "canny_low", v)),
    ("canny high", 255, lambda p: p.canny_high, lambda p, v: setattr(p, "canny_high", max(v, 1))),
    ("adapt C", 40, lambda p: p.adaptive_c, lambda p, v: setattr(p, "adaptive_c", v)),
    ("morph", 21, lambda p: p.morph_kernel, lambda p, v: setattr(p, "morph_kernel", v)),
    ("min area x1e-4", 300, lambda p: int(round(p.min_area_frac * 1e4)),
     lambda p, v: setattr(p, "min_area_frac", max(v, 1) * 1e-4)),
    ("marker margin %", 200, lambda p: int(round(p.marker_margin * 100)),
     lambda p, v: setattr(p, "marker_margin", v / 100)),
]


class App:
    def __init__(self, source: FrameSource, pipeline: MeasurementPipeline, output_dir: str = "results",
                 mode: Mode = Mode.AUTO, debug: bool = False, calibrated: bool = False, loop_video: bool = False):
        self.source = source
        self.pipeline = pipeline
        self.output_dir = output_dir
        self.state = AppState(mode=Mode(mode))
        self.debug = debug
        self.calibrated = calibrated
        self.loop_video = loop_video
        self.fps = FPSCounter()
        self._frame: np.ndarray | None = None  # last processed (undistorted) frame
        self._frame_w = 0
        self._flash: tuple[str, float] | None = None
        self._tuning_open = False
        self._last_result: FrameResult | None = None
        self._end_of_video = False

    # ------------------------------------------------------------------ events
    def _on_mouse(self, event, x, y, flags, param) -> None:
        if x < 0 or x >= self._frame_w:
            return  # click on the side panel
        if event == cv2.EVENT_LBUTTONDOWN:
            self.state.handle_click(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.state.undo()

    def _flash_msg(self, msg: str, seconds: float = 3.0) -> None:
        self._flash = (msg, time.time() + seconds)
        print(msg)

    # ------------------------------------------------------------------ tuning
    def _sync_tuning_window(self) -> None:
        if self.state.tuning and not self._tuning_open:
            cv2.namedWindow(TUNING_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(TUNING_WINDOW, 420, 330)
            for name, mx, get, _ in _TRACKBARS:
                cv2.createTrackbar(name, TUNING_WINDOW, int(get(self.pipeline.params)), mx, lambda v: None)
            self._tuning_open = True
        elif not self.state.tuning and self._tuning_open:
            cv2.destroyWindow(TUNING_WINDOW)
            self._tuning_open = False
        if self._tuning_open:
            if cv2.getWindowProperty(TUNING_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                self.state.tuning = False
                self._tuning_open = False
                return
            for name, _, _, set_ in _TRACKBARS:
                set_(self.pipeline.params, cv2.getTrackbarPos(name, TUNING_WINDOW))

    # ------------------------------------------------------------------ frames
    def _next_frame(self) -> np.ndarray | None:
        if self.state.frozen and self._frame is not None:
            return self._frame
        frame = self.source.read()
        if frame is None:
            if self.source.kind == "video":
                if self.loop_video:
                    self.source.release()
                    self.source = FrameSource.video(self.source.description)
                    frame = self.source.read()
                if frame is None:
                    if not self._end_of_video:
                        self._flash_msg("End of video: last frame frozen (measure it, or Q to quit)", 6)
                    self._end_of_video = True
                    self.state.frozen = True
                    return self._frame
            else:
                return self._frame  # transient camera hiccup; CameraError raised after repeated failures
        self._frame = self.pipeline.preprocess(frame)
        return self._frame

    def _save(self, result: FrameResult, canvas: np.ndarray) -> None:
        extra = {"calibration_applied": self.calibrated, "frozen_frame": self.state.frozen,
                 "detection_params": self.pipeline.params.to_dict() if result.mode is Mode.AUTO else None}
        rec = build_record(result.to_dict(), self.source.description, extra)
        paths = save_result(self.output_dir, rec, annotated=canvas, raw=result.frame)
        note = "" if result.has_measurement else " (no valid measurement in this frame)"
        self._flash_msg(f"Saved {paths['json']}{note}")

    # ------------------------------------------------------------------ loop
    def run(self) -> int:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        for w in self.source.warnings:
            print(f"warning: {w}")
        sized = False
        try:
            while not self.state.quit:
                frame = self._next_frame()
                if frame is None:
                    key = cv2.waitKey(30)
                    self.state.handle_key(key & 0xFF if key >= 0 else -1)
                    continue
                self._frame_w = frame.shape[1]
                self._sync_tuning_window()
                result = self.pipeline.analyze(frame, self.state.mode, self.state.points, self.state.select_point,
                                               preprocessed=True)
                self._last_result = result
                fps = self.fps.tick() if self.source.is_live and not self.state.frozen else None
                canvas = compose(frame, result, source=self.source.description, fps=fps,
                                 show_help=self.state.show_help, calibrated=self.calibrated,
                                 frozen=self.state.frozen, detection_method=self.pipeline.params.method)
                if self._flash and time.time() < self._flash[1]:
                    text(canvas, self._flash[0], (12, canvas.shape[0] - 16), 0.55, (0, 255, 255), 1, bg=(20, 20, 20))
                cv2.imshow(WINDOW, canvas)
                if not sized:
                    cv2.resizeWindow(WINDOW, canvas.shape[1], canvas.shape[0])
                    sized = True
                if self.debug and result.detection is not None:
                    cv2.imshow(MASK_WINDOW, result.detection.mask)
                key = cv2.waitKey(1 if self.source.is_live else 30)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break  # window closed with the mouse
                if key < 0:
                    continue
                key &= 0xFF
                if self.state.handle_key(key) == "save":
                    self._save(result, canvas)
        except CameraError as e:
            print(f"error: {e}")
            return 2
        finally:
            self.source.release()
            cv2.destroyAllWindows()
        return 0
