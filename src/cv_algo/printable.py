"""Print-ready reference sheet: vector PDF (exact physical scale) and a PNG preview.

The PDF is written by hand (no extra dependency). Marker modules and ruler
ticks are vector rectangles placed in PDF points (1 pt = 1/72 inch), so the
printed size is exact provided the user prints at 100 % / "Actual size".
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .marker import marker_bits

MM_TO_PT = 72.0 / 25.4
A4_MM = (210.0, 297.0)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def sheet_layout(marker_size_mm: float, page_mm=A4_MM) -> dict:
    """Positions (mm, origin top-left of the page) shared by the PDF and PNG renderers."""
    pw, ph = page_mm
    if marker_size_mm <= 0 or marker_size_mm > min(pw, ph) - 60:
        raise ValueError(f"marker size {marker_size_mm} mm does not fit on the page")
    x0 = (pw - marker_size_mm) / 2
    y0 = 45.0
    ruler_y = y0 + marker_size_mm + 30.0
    return {"page": (pw, ph), "marker": (x0, y0, marker_size_mm), "ruler": ((pw - 50) / 2, ruler_y, 50.0)}


def _instructions(dictionary: str, marker_id: int, size_mm: float) -> list[str]:
    return [
        f"CV-algo reference marker  |  {dictionary}  id {marker_id}  |  black square = {size_mm:g} mm",
        "Print at 100% / 'Actual size'. Disable 'Fit to page' / 'Scale to fit'.",
        f"Verify with a ruler: the black square must measure {size_mm:g} mm and the ruler 50 mm.",
        "If it does not, pass the measured size with --marker-size-mm.",
        "Keep the white margin around the marker. Lay the sheet flat, on the same",
        "surface (plane) as the objects you measure.",
    ]


def write_marker_pdf(path, dictionary: str = "DICT_4X4_50", marker_id: int = 0,
                     marker_size_mm: float = 50.0) -> Path:
    path = Path(path)
    bits = marker_bits(dictionary, marker_id)
    n = bits.shape[0]
    lay = sheet_layout(marker_size_mm)
    pw, ph = lay["page"]
    mx, my, ms = lay["marker"]
    rx, ry, rl = lay["ruler"]

    def r(x_mm, y_mm, w_mm, h_mm) -> str:  # rectangle in top-left mm coords -> PDF pt
        return (f"{x_mm * MM_TO_PT:.4f} {(ph - y_mm - h_mm) * MM_TO_PT:.4f} "
                f"{w_mm * MM_TO_PT:.4f} {h_mm * MM_TO_PT:.4f} re f\n")

    ops = ["0 g\n"]
    m = ms / n
    for i in range(n):
        for j in range(n):
            if not bits[i, j]:
                ops.append(r(mx + j * m, my + i * m, m, m))
    # 50 mm ruler: baseline + ticks every 1 mm (2/4/6 mm long for 1/5/10 mm)
    ops.append(r(rx, ry, rl, 0.3))
    for k in range(int(round(rl)) + 1):
        tl = 6.0 if k % 10 == 0 else 4.0 if k % 5 == 0 else 2.0
        ops.append(r(rx + k - 0.1, ry - tl, 0.2, tl))
    text = []

    def t(x_mm, y_mm, size, s):
        text.append(f"BT /F1 {size} Tf {x_mm * MM_TO_PT:.3f} {(ph - y_mm) * MM_TO_PT:.3f} Td "
                    f"({_pdf_escape(s)}) Tj ET\n")

    for k in range(0, int(rl) + 1, 10):
        t(rx + k - 1.2, ry - 7.5, 8, f"{k // 10}")
    t(rx + rl + 2, ry + 1, 8, "cm")
    t(rx, ry + 8, 9, "50 mm reference ruler")
    for idx, line in enumerate(_instructions(dictionary, marker_id, ms)):
        y_mm = 20.0 if idx == 0 else ry + 22 + idx * 6
        t(20, y_mm, 11 if idx == 0 else 10, line)
    content = ("".join(ops) + "".join(text)).encode("latin-1")

    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw * MM_TO_PT:.4f} {ph * MM_TO_PT:.4f}] "
         f"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>").encode(),
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def render_marker_sheet_png(dictionary: str = "DICT_4X4_50", marker_id: int = 0,
                            marker_size_mm: float = 50.0, dpi: int = 300) -> np.ndarray:
    """Raster version of the sheet (for preview or printing at the stated DPI)."""
    lay = sheet_layout(marker_size_mm)
    pw, ph = lay["page"]
    px = dpi / 25.4
    img = np.full((int(round(ph * px)), int(round(pw * px))), 255, np.uint8)
    bits = marker_bits(dictionary, marker_id)
    n = bits.shape[0]
    mx, my, ms = lay["marker"]
    edges = np.round((np.arange(n + 1) * ms / n) * px).astype(int)
    ox, oy = int(round(mx * px)), int(round(my * px))
    for i in range(n):
        for j in range(n):
            if not bits[i, j]:
                img[oy + edges[i]:oy + edges[i + 1], ox + edges[j]:ox + edges[j + 1]] = 0
    rx, ry, rl = lay["ruler"]
    cv2.rectangle(img, (int(rx * px), int(ry * px)), (int((rx + rl) * px), int((ry + 0.3) * px)), 0, -1)
    for k in range(int(round(rl)) + 1):
        tl = 6.0 if k % 10 == 0 else 4.0 if k % 5 == 0 else 2.0
        x = int(round((rx + k) * px))
        cv2.line(img, (x, int((ry - tl) * px)), (x, int(ry * px)), 0, max(1, int(0.2 * px)))
        if k % 10 == 0:
            cv2.putText(img, str(k // 10), (x - int(1.2 * px), int((ry - 7.5) * px)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.08 * px, 0, max(1, int(0.08 * px)), cv2.LINE_AA)
    lines = _instructions(dictionary, marker_id, ms)
    cv2.putText(img, lines[0], (int(20 * px), int(20 * px)), cv2.FONT_HERSHEY_SIMPLEX, 0.09 * px, 0,
                max(1, int(0.1 * px)), cv2.LINE_AA)
    for idx, line in enumerate(lines[1:], 1):
        cv2.putText(img, line, (int(20 * px), int((ry + 22 + idx * 6) * px)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.08 * px, 0, max(1, int(0.08 * px)), cv2.LINE_AA)
    return img
