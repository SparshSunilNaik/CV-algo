"""End-to-end demo without a webcam.

1. Renders synthetic scenes with known object sizes (examples/sample/*.png).
2. Runs the real measurement pipeline on them (automatic + manual mode).
3. Saves annotated images and JSON results, and prints measured vs true sizes.

    python examples/demo.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from cv_algo.camera import load_image  # noqa: E402
from cv_algo.export import build_record, save_result  # noqa: E402
from cv_algo.measurement import MeasurementPipeline, Mode  # noqa: E402
from cv_algo.overlay import compose  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_samples  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "sample"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    generate_samples.main(["--out", str(out)])
    pipe = MeasurementPipeline(50.0)
    print()
    print(f"{'scene':<15} {'mode':<7} {'object':<7} {'true (mm)':>16} {'measured (mm)':>16} {'error %':>14}")
    worst = 0.0
    for name in generate_samples.SCENES:
        gt = json.loads((out / f"{name}_ground_truth.json").read_text())
        image = load_image(out / gt["image"])
        auto = pipe.analyze(image, Mode.AUTO)
        save_result(out, build_record(auto.to_dict(), gt["image"], {"calibration_applied": False}),
                    annotated=compose(image, auto, source=gt["image"], fps=None, show_help=False, calibrated=False,
                                      frozen=False, detection_method=pipe.params.method),
                    stem=f"{name}_auto_result", overwrite=True)
        for obj in gt["objects"]:
            corners = np.asarray(obj["corners_px"])
            true = sorted([obj["width_mm"], obj["height_mm"]])
            manual = pipe.analyze(image, Mode.MANUAL, corners)
            rows = [("manual", manual.primary)]
            match = [m for m in (auto.measurements if auto.status == "ok" else [])
                     if np.linalg.norm(m.image_points.mean(axis=0) - corners.mean(axis=0)) < 15]
            rows.append(("auto", match[0] if match else None))
            for mode, m in rows:
                if m is None:
                    print(f"{name:<15} {mode:<7} {obj['name']:<7} {true[1]:>7.2f} x {true[0]:<6.2f} {'not found':>16}")
                    continue
                got = sorted([m.width_mm, m.height_mm])
                err = [100 * (g / t - 1) for g, t in zip(got, true)]
                worst = max(worst, *map(abs, err))
                print(f"{name:<15} {mode:<7} {obj['name']:<7} {true[1]:>7.2f} x {true[0]:<6.2f} "
                      f"{got[1]:>7.2f} x {got[0]:<6.2f} {err[1]:>+6.2f} {err[0]:>+6.2f}")
        if name == "scene_tilted":
            card = np.asarray(gt["objects"][0]["corners_px"])
            manual = pipe.analyze(image, Mode.MANUAL, card)
            save_result(out, build_record(manual.to_dict(), gt["image"], {"calibration_applied": False}),
                        annotated=compose(image, manual, source=gt["image"], fps=None, show_help=False,
                                          calibrated=False, frozen=False, detection_method=pipe.params.method),
                        stem=f"{name}_manual_result", overwrite=True)
    print(f"\nworst dimension error in this demo: {worst:.2f} %  (synthetic scenes, not a real-world accuracy claim)")
    print(f"annotated images and JSON written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
