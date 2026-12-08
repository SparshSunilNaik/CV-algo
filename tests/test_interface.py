import json

import cv2
import numpy as np
import pytest

from cv_algo import cli
from cv_algo.camera import CameraError, FrameSource
from cv_algo.interface import App, AppState
from cv_algo.measurement import MeasurementPipeline, Mode
from cv_algo.synthetic import RectObject, VirtualCamera, render_scene


def test_state_machine_modes_and_points():
    s = AppState()
    assert s.mode is Mode.AUTO
    s.handle_click(10, 10)
    assert s.select_point == (10.0, 10.0) and s.points == []
    s.handle_key(ord("m"))
    assert s.mode is Mode.MANUAL and s.select_point is None
    for i in range(4):
        s.handle_click(i, i)
    assert len(s.points) == 4
    s.handle_click(9, 9)  # 5th click starts a new selection
    assert s.points == [(9.0, 9.0)]
    s.handle_key(ord("u"))
    assert s.points == []
    s.handle_key(ord("D"))
    assert s.mode is Mode.DISTANCE
    s.handle_click(1, 1); s.handle_click(2, 2); s.handle_click(3, 3)
    assert s.points == [(3.0, 3.0)]
    s.handle_key(ord("c"))
    assert s.points == []
    assert s.handle_key(ord("s")) == "save"
    s.handle_key(ord(" "))
    assert s.frozen
    s.handle_key(27)
    assert s.quit


class FakeHighGUI:
    """Replaces cv2 window functions so the real App loop runs without a display."""

    def __init__(self, monkeypatch, script):
        self.script = list(script)
        self.mouse = None
        self.shown = 0
        monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "resizeWindow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "destroyWindow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: 1.0)
        monkeypatch.setattr(cv2, "setMouseCallback", lambda name, cb, *a: setattr(self, "mouse", cb))
        monkeypatch.setattr(cv2, "imshow", self._imshow)
        monkeypatch.setattr(cv2, "waitKey", self._wait)

    def _imshow(self, name, img):
        self.shown += 1

    def _wait(self, delay=0):
        if not self.script:
            return ord("q")
        item = self.script.pop(0)
        if isinstance(item, tuple):  # mouse click
            self.mouse(cv2.EVENT_LBUTTONDOWN, int(item[0]), int(item[1]), 0, None)
            return -1
        return item


@pytest.fixture
def scene():
    return render_scene([RectObject("card", (110, 0), 85.6, 53.98, 10)], VirtualCamera(distance_mm=480, look_at_mm=(55, 0)))


def test_app_loop_manual_measure_and_save(monkeypatch, tmp_path, scene):
    corners = scene.object_corners_px[0]
    script = [ord("m")] + [tuple(c) for c in corners] + [ord("s"), ord("q")]
    gui = FakeHighGUI(monkeypatch, script)
    src = FrameSource("image", "synthetic", image=scene.image)
    app = App(src, MeasurementPipeline(50), str(tmp_path), Mode.AUTO)
    assert app.run() == 0
    assert gui.shown > 0
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text())
    assert data["mode"] == "manual" and data["status"] == "ok"
    assert sorted([data["measurements"][0]["width_mm"], data["measurements"][0]["height_mm"]]) == \
        pytest.approx([53.98, 85.6], rel=0.01)


def test_app_video_end_freezes_last_frame(monkeypatch, tmp_path, scene):
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    assert vw.isOpened()
    for _ in range(3):
        vw.write(scene.image)
    vw.release()
    FakeHighGUI(monkeypatch, [-1] * 8 + [ord("q")])
    app = App(FrameSource.video(path), MeasurementPipeline(50), str(tmp_path), Mode.AUTO)
    assert app.run() == 0
    assert app.state.frozen
    assert app._last_result is not None and app._last_result.status == "ok"


def test_disconnected_camera_raises():
    class DeadCap:
        def read(self):
            return False, None

        def release(self):
            pass

    src = FrameSource("camera", "camera 9", cap=DeadCap(), max_failures=3)
    assert src.read() is None and src.read() is None
    with pytest.raises(CameraError):
        src.read()


def test_missing_camera_is_reported():
    with pytest.raises(CameraError):
        FrameSource.camera(57)


def test_cli_headless_auto(tmp_path, scene, capsys):
    img = tmp_path / "scene.png"
    cv2.imwrite(str(img), scene.image)
    code = cli.main(["--image", str(img), "--no-gui", "--mode", "auto", "--output-dir", str(tmp_path / "out")])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["status"] == "ok"
    assert out["measurements"][0]["width_mm"] == pytest.approx(85.6, rel=0.02)


def test_cli_headless_manual_points_and_errors(tmp_path, scene, capsys):
    img = tmp_path / "scene.png"
    cv2.imwrite(str(img), scene.image)
    pts = ";".join(f"{x:.2f},{y:.2f}" for x, y in scene.object_corners_px[0])
    code = cli.main(["--image", str(img), "--no-gui", "--mode", "manual", "--points", pts,
                     "--output-dir", str(tmp_path / "out")])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert sorted([out["measurements"][0]["width_mm"], out["measurements"][0]["height_mm"]]) == \
        pytest.approx([53.98, 85.6], rel=0.01)
    assert cli.main(["--image", str(img), "--no-gui", "--mode", "manual", "--points", "1,2;3,4"]) == 1
    assert cli.main(["--image", str(tmp_path / "missing.png"), "--no-gui"]) == 1
    assert cli.main(["--no-gui"]) == 1


def test_cli_headless_without_marker_exit_code(tmp_path, capsys):
    img = tmp_path / "blank.png"
    cv2.imwrite(str(img), np.full((480, 640, 3), 190, np.uint8))
    assert cli.main(["--image", str(img), "--no-gui", "--output-dir", str(tmp_path / "o")]) == 3
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "no_marker" and out["measurements"] == []
