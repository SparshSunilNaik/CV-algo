"""Saving annotated screenshots and structured (JSON) measurement results."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__

DISCLAIMER = ("Planar measurement relative to an ArUco marker of the stated size. Valid only for points on "
              "the marker's plane. Not a certified metrology instrument; see docs/LIMITATIONS.md.")


def build_record(result_dict: dict, source: str, extra: dict | None = None) -> dict:
    rec = {"software": {"name": "cv-algo", "version": __version__, "opencv": cv2.__version__},
           "source": source}
    rec.update(result_dict)
    if extra:
        rec.update(extra)
    rec["disclaimer"] = DISCLAIMER
    return rec


def _imwrite(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise OSError(f"could not encode image for {path}")
    buf.tofile(str(path))  # works with non-ASCII paths on Windows


def save_result(output_dir, record: dict, annotated: np.ndarray | None = None,
                raw: np.ndarray | None = None, stem: str | None = None,
                overwrite: bool = False) -> dict[str, Path]:
    """Write ``<stem>.json`` (+ ``<stem>_annotated.png`` / ``<stem>_raw.png``). Returns the paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or time.strftime("measurement_%Y%m%d_%H%M%S")
    base = stem
    i = 1
    while not overwrite and (out / f"{stem}.json").exists():
        stem = f"{base}_{i}"
        i += 1
    paths: dict[str, Path] = {}
    if annotated is not None:
        paths["annotated"] = out / f"{stem}_annotated.png"
        _imwrite(paths["annotated"], annotated)
    if raw is not None:
        paths["raw"] = out / f"{stem}_raw.png"
        _imwrite(paths["raw"], raw)
    record = dict(record)
    record["files"] = {k: p.name for k, p in paths.items()}
    paths["json"] = out / f"{stem}.json"
    paths["json"].write_text(json.dumps(record, indent=2), encoding="utf-8")
    return paths
