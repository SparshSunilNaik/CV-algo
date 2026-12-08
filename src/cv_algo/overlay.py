"""Drawing of measurement overlays and the information side panel (pure functions)."""

from __future__ import annotations

import cv2
import numpy as np

from .measurement import FrameResult, Measurement, Mode

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (60, 220, 60)
RED = (40, 40, 235)
YELLOW = (0, 215, 255)
CYAN = (255, 220, 0)
MAGENTA = (220, 60, 220)
WHITE = (245, 245, 245)
GREY = (160, 160, 160)
DARK = (32, 30, 28)
ORANGE = (0, 150, 255)

PANEL_WIDTH = 380

LEGEND = [
    ("A", "automatic detection"),
    ("M", "manual 4-corner"),
    ("D", "two-point distance"),
    ("C", "clear selection"),
    ("U / R-click", "undo last point"),
    ("SPACE", "freeze / unfreeze frame"),
    ("T", "detection tuning sliders"),
    ("S", "save screenshot + JSON"),
    ("H", "toggle this help"),
    ("Q / ESC", "quit"),
]


def fmt_len(mm: float) -> str:
    return f"{mm:.1f} mm ({mm / 10:.2f} cm)"


def _pt(p) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def text(img, s, org, scale=0.6, color=WHITE, thick=1, bg=None) -> None:
    """Text with a dark outline (or a filled background box) for legibility on any frame."""
    org = _pt(org)
    if bg is not None:
        (w, h), base = cv2.getTextSize(s, FONT, scale, thick)
        cv2.rectangle(img, (org[0] - 4, org[1] - h - 5), (org[0] + w + 4, org[1] + base + 3), bg, -1)
    else:
        cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_marker(img, result: FrameResult) -> None:
    if result.marker is None:
        return
    c = result.marker.corners
    cv2.polylines(img, [np.round(c).astype(np.int32)], True, GREEN, 2, cv2.LINE_AA)
    cv2.circle(img, _pt(c[0]), 5, RED, -1, cv2.LINE_AA)
    if result.mapping is not None:
        m = result.mapping
        s = m.marker_size_mm
        try:
            o, x, y = m.to_image([[0, 0], [s * 0.8, 0], [0, s * 0.8]])
            cv2.arrowedLine(img, _pt(o), _pt(x), RED, 2, cv2.LINE_AA, tipLength=0.2)
            cv2.arrowedLine(img, _pt(o), _pt(y), GREEN, 2, cv2.LINE_AA, tipLength=0.2)
        except ValueError:
            pass
        label = f"ref {s:g} mm"
    else:
        label = "ref marker (invalid)"
    text(img, label, c[:, :].min(axis=0) + [0, -8], 0.5, GREEN)
    if result.exclusion_polygon is not None:
        cv2.polylines(img, [np.round(result.exclusion_polygon).astype(np.int32)], True, GREY, 1, cv2.LINE_AA)


def _edge_labels(img, pts, lengths, color) -> None:
    centre = pts.mean(axis=0)
    for i, L in enumerate(lengths):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        mid = (a + b) / 2
        out = mid - centre
        out = out / (np.linalg.norm(out) + 1e-9) * 22
        s = f"{L:.1f}"
        (w, h), _ = cv2.getTextSize(s, FONT, 0.55, 1)
        text(img, s, mid + out - [w / 2, -h / 2], 0.55, color, 1, bg=(20, 20, 20))


def draw_measurement(img, m: Measurement, selected: bool, index: int | None = None) -> None:
    color = CYAN if selected else YELLOW
    if m.kind == "distance":
        a, b = m.image_points
        cv2.line(img, _pt(a), _pt(b), color, 2, cv2.LINE_AA)
        for p in (a, b):
            cv2.circle(img, _pt(p), 5, color, -1, cv2.LINE_AA)
        mid = (a + b) / 2
        text(img, fmt_len(m.length_mm), mid + [8, -10], 0.7, color, 2, bg=(20, 20, 20))
        return
    if m.kind == "object" and m.contour_px is not None:
        cv2.polylines(img, [m.contour_px.reshape(-1, 1, 2).astype(np.int32)], True,
                      MAGENTA if selected else GREY, 1, cv2.LINE_AA)
    pts = m.image_points
    cv2.polylines(img, [np.round(pts).astype(np.int32)], True, color, 2 if selected else 1, cv2.LINE_AA)
    if m.kind == "rectangle":
        for i, p in enumerate(pts):
            cv2.circle(img, _pt(p), 5, color, -1, cv2.LINE_AA)
            text(img, str(i + 1), p + [6, -6], 0.5, color)
    if selected:
        _edge_labels(img, pts, m.sides_mm or [float(np.linalg.norm(m.plane_points[(i + 1) % 4] - m.plane_points[i]))
                                              for i in range(4)], color)
        c = pts.mean(axis=0)
        label = f"{m.width_mm:.1f} x {m.height_mm:.1f} mm"
        (w, _), _ = cv2.getTextSize(label, FONT, 0.8, 2)
        text(img, label, c - [w / 2, 0], 0.8, color, 2, bg=(20, 20, 20))
    elif index is not None:
        c = pts.mean(axis=0)
        text(img, f"#{index + 1} {m.width_mm:.0f}x{m.height_mm:.0f}", c - [30, 0], 0.5, color)


def draw_pending(img, result: FrameResult) -> None:
    """Points clicked so far (manual/distance) before the selection is complete."""
    pts = result.pending_points
    if not pts or result.has_measurement:
        return
    color = ORANGE
    arr = np.asarray(pts, dtype=np.float64)
    for i in range(len(arr) - 1):
        cv2.line(img, _pt(arr[i]), _pt(arr[i + 1]), color, 1, cv2.LINE_AA)
    for i, p in enumerate(arr):
        cv2.circle(img, _pt(p), 5, color, -1, cv2.LINE_AA)
        text(img, str(i + 1), p + [6, -6], 0.5, color)


def draw_frame_overlay(frame, result: FrameResult, frozen: bool = False) -> np.ndarray:
    img = frame.copy()
    draw_marker(img, result)
    if result.has_measurement:
        for i, m in enumerate(result.measurements):
            if i != result.selected:
                draw_measurement(img, m, False, i)
        draw_measurement(img, result.measurements[result.selected or 0], True)
    draw_pending(img, result)
    if result.status == "no_marker" or result.status == "invalid_geometry":
        h, w = img.shape[:2]
        overlay = img.copy()
        cv2.rectangle(overlay, (0, h // 2 - 40), (w, h // 2 + 40), (0, 0, 120), -1)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
        msg = "MARKER NOT DETECTED - NO MEASUREMENT" if result.status == "no_marker" else "MARKER GEOMETRY UNUSABLE"
        (tw, _), _ = cv2.getTextSize(msg, FONT, 0.9, 2)
        text(img, msg, ((w - tw) / 2, h / 2 + 10), 0.9, WHITE, 2)
    if frozen:
        text(img, "FROZEN FRAME (SPACE to resume)", (12, 30), 0.7, ORANGE, 2, bg=(20, 20, 20))
    return img


def draw_panel(height: int, result: FrameResult, *, source: str, fps: float | None, show_help: bool,
               calibrated: bool, frozen: bool, detection_method: str) -> np.ndarray:
    panel = np.full((max(height, 640), PANEL_WIDTH, 3), DARK, np.uint8)
    y = 34
    x = 16

    def line(s, color=WHITE, scale=0.55, thick=1, dy=24):
        nonlocal y
        cv2.putText(panel, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
        y += dy

    line("CV-algo  planar measurement", WHITE, 0.65, 2, 30)
    mode_names = {Mode.AUTO: "AUTOMATIC (ambiguous)", Mode.MANUAL: "MANUAL 4-CORNER", Mode.DISTANCE: "2-POINT DISTANCE"}
    line(f"Mode: {mode_names[result.mode]}", CYAN, 0.55, 1)
    src = source if len(source) <= 34 else "..." + source[-31:]
    line(f"Source: {src}" + ("  [FROZEN]" if frozen else ""), GREY, 0.45, 1, 20)
    fps_s = f"{fps:4.1f}" if fps else "--"
    line(f"FPS: {fps_s}   Calibration: {'yes' if calibrated else 'none'}", GREY, 0.45, 1, 26)

    cv2.line(panel, (x, y - 14), (PANEL_WIDTH - x, y - 14), (80, 80, 80), 1)
    y += 6
    if result.mapping is not None:
        m = result.mapping
        line(f"Marker: OK  ({m.marker_size_mm:g} mm, {m.marker_side_px:.0f} px)", GREEN)
        line(f"Scale at marker: {m.mm_per_px():.3f} mm/px", GREY, 0.45, 1, 22)
    elif result.marker is not None:
        line("Marker: INVALID GEOMETRY", RED, 0.55, 2)
    else:
        line("Marker: NOT DETECTED", RED, 0.6, 2)

    color = GREEN if result.status == "ok" else ORANGE if result.status in ("waiting", "no_objects") else RED
    for chunk in _wrap(result.message, 40):
        line(chunk, color, 0.48, 1, 20)
    y += 6

    prim = result.primary
    if prim is not None:
        if prim.kind == "distance":
            line("Distance", GREY, 0.5, 1, 38)
            line(f"{prim.length_mm:.1f} mm", WHITE, 1.1, 2, 34)
            line(f"= {prim.length_mm / 10:.2f} cm", WHITE, 0.6, 1, 26)
        else:
            line("Width", GREY, 0.5, 1, 38)
            line(f"{prim.width_mm:.1f} mm", WHITE, 1.1, 2, 34)
            line(f"= {prim.width_mm / 10:.2f} cm", WHITE, 0.6, 1, 26)
            line("Height", GREY, 0.5, 1, 38)
            line(f"{prim.height_mm:.1f} mm", WHITE, 1.1, 2, 34)
            line(f"= {prim.height_mm / 10:.2f} cm", WHITE, 0.6, 1, 26)
            line(f"Area: {prim.area_mm2 / 100:.2f} cm^2", WHITE, 0.55)
        if prim.uncertainty_mm is not None:
            line(f"Rough +/- {prim.uncertainty_mm:.1f} mm (pixel noise only)", GREY, 0.42, 1, 22)
    else:
        line("No current measurement", GREY, 0.55, 1, 30)

    warns = list(result.warnings) + (list(prim.warnings) if prim is not None else [])
    for wmsg in warns[:4]:
        for chunk in _wrap("! " + wmsg, 44):
            line(chunk, ORANGE, 0.42, 1, 18)

    if result.mode is Mode.AUTO:
        line(f"Detection: {detection_method}  (T to tune)", GREY, 0.42, 1, 20)
    if result.mode is Mode.MANUAL and not result.has_measurement:
        for chunk in ("Click corners clockwise from top-left.", "Tip: SPACE freezes the frame first."):
            line(chunk, GREY, 0.42, 1, 18)

    if show_help:
        y = max(y + 8, panel.shape[0] - 22 * len(LEGEND) - 20)
        cv2.line(panel, (x, y - 14), (PANEL_WIDTH - x, y - 14), (80, 80, 80), 1)
        for key, desc in LEGEND:
            cv2.putText(panel, key, (x, y), FONT, 0.45, YELLOW, 1, cv2.LINE_AA)
            cv2.putText(panel, desc, (x + 110, y), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
            y += 22
    else:
        cv2.putText(panel, "H: show keys", (x, panel.shape[0] - 16), FONT, 0.45, GREY, 1, cv2.LINE_AA)
    return panel


def _wrap(s: str, width: int) -> list[str]:
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def compose(frame, result: FrameResult, **panel_kwargs) -> np.ndarray:
    """Annotated frame with the side panel to its right (the panel never covers the image)."""
    frozen = panel_kwargs.get("frozen", False)
    annotated = draw_frame_overlay(frame, result, frozen=frozen)
    panel = draw_panel(annotated.shape[0], result, **panel_kwargs)
    h = max(annotated.shape[0], panel.shape[0])
    canvas = np.full((h, annotated.shape[1] + panel.shape[1], 3), DARK, np.uint8)
    canvas[: annotated.shape[0], : annotated.shape[1]] = annotated
    canvas[: panel.shape[0], annotated.shape[1]:] = panel
    return canvas
