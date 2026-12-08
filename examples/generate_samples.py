"""Generate synthetic sample images with known ground truth.

Writes, for each scene, ``<name>.png`` and ``<name>_ground_truth.json``
(object sizes in mm and their true image corners), so the measurement CLI can
be tried and checked without a webcam:

    python examples/generate_samples.py --out examples/sample
    python main.py --image examples/sample/scene_tilted.png --no-gui --mode auto
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cv_algo.synthetic import RectObject, VirtualCamera, render_scene  # noqa: E402

# Everyday-object sizes (mm): ISO/IEC 7810 ID-1 card, a 100 x 60 mm sticky pad, a 30 mm square.
SCENES = {
    "scene_frontal": dict(
        objects=[RectObject("card", (95, 10), 85.60, 53.98, 12, (150, 60, 30)),
                 RectObject("pad", (-5, 110), 100.0, 60.0, -5, (40, 40, 170)),
                 RectObject("square", (150, 95), 30.0, 30.0, 30, (40, 120, 40))],
        camera=VirtualCamera(distance_mm=520, roll_deg=3, look_at_mm=(55, 55)),
        marker_center_mm=(-20, 0), marker_angle_deg=8, noise_sigma=1.5, blur_sigma=0.6, seed=1),
    "scene_tilted": dict(
        objects=[RectObject("card", (95, 10), 85.60, 53.98, 12, (150, 60, 30)),
                 RectObject("pad", (-5, 110), 100.0, 60.0, -5, (40, 40, 170)),
                 RectObject("square", (150, 95), 30.0, 30.0, 30, (40, 120, 40))],
        camera=VirtualCamera(distance_mm=480, pitch_deg=32, yaw_deg=-12, roll_deg=-6, look_at_mm=(55, 55)),
        marker_center_mm=(-20, 0), marker_angle_deg=8, noise_sigma=2.0, blur_sigma=0.8,
        illumination_gradient=0.15, jpeg_quality=90, seed=2),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="examples/sample")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in SCENES.items():
        sc = render_scene(**spec)
        cv2.imwrite(str(out / f"{name}.png"), sc.image)
        gt = {
            "image": f"{name}.png",
            "marker": {"dictionary": "DICT_4X4_50", "id": 0, "size_mm": sc.marker_size_mm,
                       "corners_px": np.round(sc.marker_corners_px, 3).tolist()},
            "objects": [{"name": o.name, "width_mm": o.width_mm, "height_mm": o.height_mm,
                         "corners_px": np.round(c, 2).tolist()}
                        for o, c in zip(sc.objects, sc.object_corners_px)],
            "render": {k: (v if not isinstance(v, tuple) else list(v)) for k, v in sc.meta.items() if k != "camera"},
            "camera": {k: (list(map(float, v)) if isinstance(v, tuple) else float(v) if isinstance(v, (int, float)) else v)
                       for k, v in sc.meta["camera"].items()},
        }
        (out / f"{name}_ground_truth.json").write_text(json.dumps(gt, indent=2, default=float))
        print(f"wrote {out / name}.png  (+ ground truth)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
