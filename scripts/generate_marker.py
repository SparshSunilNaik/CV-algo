"""Generate a print-ready ArUco reference sheet (vector PDF + PNG preview).

Example:
    python scripts/generate_marker.py --size-mm 50 --id 0 --out markers
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from cv_algo.marker import DEFAULT_DICTIONARY, available_dictionaries  # noqa: E402
from cv_algo.printable import render_marker_sheet_png, write_marker_pdf  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dictionary", default=DEFAULT_DICTIONARY, choices=available_dictionaries())
    ap.add_argument("--id", type=int, default=0, help="marker id (default 0)")
    ap.add_argument("--size-mm", type=float, default=50.0, help="side of the black square in mm (default 50)")
    ap.add_argument("--dpi", type=int, default=300, help="PNG preview resolution (default 300)")
    ap.add_argument("--out", default="markers", help="output directory (default ./markers)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    stem = f"aruco_{args.dictionary.lower()}_id{args.id}_{args.size_mm:g}mm"
    pdf = write_marker_pdf(out / f"{stem}.pdf", args.dictionary, args.id, args.size_mm)
    png_path = out / f"{stem}_{args.dpi}dpi.png"
    if not cv2.imwrite(str(png_path), render_marker_sheet_png(args.dictionary, args.id, args.size_mm, args.dpi)):
        raise OSError(f"could not write {png_path}")
    print(f"PDF (print this at 100% / Actual size): {pdf}")
    print(f"PNG preview ({args.dpi} dpi, A4):        {png_path}")
    print(f"After printing, check the black square measures {args.size_mm:g} mm with a ruler.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
