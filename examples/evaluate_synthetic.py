"""Report measurement error on held-out synthetic scenes (seeds >= 1000).

    python examples/evaluate_synthetic.py --scenes 40

Synthetic numbers show the algorithm's behaviour under controlled conditions;
they are NOT real-world accuracy figures (see docs/LIMITATIONS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cv_algo.evaluation import evaluate, held_out_seeds  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, default=40, help="held-out scenes per difficulty")
    ap.add_argument("--json", help="also write the table to this JSON file")
    args = ap.parse_args(argv)
    rows = []
    for difficulty in ("ideal", "moderate", "hard"):
        for mode, sigma in (("manual", 0.0), ("manual", 1.0), ("auto", 0.0)):
            s = evaluate(held_out_seeds(args.scenes), difficulty, mode, click_sigma_px=sigma).summary()
            s["mode"] = mode if not sigma else f"manual+{sigma:g}px clicks"
            rows.append(s)
    hdr = f"{'difficulty':<10} {'mode':<20} {'recall':>7} {'dims':>5} {'mean%':>7} {'median%':>8} {'p95%':>7} {'max%':>7} {'bias%':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['difficulty']:<10} {r['mode']:<20} {r['recall']:>7.3f} {r['dims_measured']:>5} "
              f"{r['mean_abs_rel_err_pct']:>7.3f} {r['median_abs_rel_err_pct']:>8.3f} {r['p95_abs_rel_err_pct']:>7.3f} "
              f"{r['max_abs_rel_err_pct']:>7.3f} {r['mean_signed_rel_err_pct']:>7.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
