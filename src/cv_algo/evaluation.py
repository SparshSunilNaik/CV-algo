"""Accuracy evaluation of the full pipeline on synthetic scenes with known geometry.

Seed policy: seeds 0-99 were used while developing the algorithm (e.g. to
choose the contour boundary offset). Reported numbers and the accuracy tests
use *held-out* seeds >= 1000 that were never inspected during development.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .measurement import MeasurementPipeline, Mode
from .synthetic import random_scene

HELD_OUT_START = 1000


@dataclass
class EvalStats:
    difficulty: str
    mode: str
    scenes: int = 0
    objects: int = 0
    found: int = 0
    marker_failures: int = 0
    rel_errors: list[float] = field(default_factory=list)  # signed, one per dimension

    @property
    def recall(self) -> float:
        return self.found / self.objects if self.objects else 0.0

    def summary(self) -> dict:
        e = np.abs(np.asarray(self.rel_errors)) if self.rel_errors else np.array([np.nan])
        return {
            "difficulty": self.difficulty, "mode": self.mode, "scenes": self.scenes, "objects": self.objects,
            "found": self.found, "recall": round(self.recall, 3), "marker_failures": self.marker_failures,
            "dims_measured": len(self.rel_errors),
            "mean_abs_rel_err_pct": round(float(np.mean(e)) * 100, 3),
            "median_abs_rel_err_pct": round(float(np.median(e)) * 100, 3),
            "p95_abs_rel_err_pct": round(float(np.percentile(e, 95)) * 100, 3),
            "max_abs_rel_err_pct": round(float(np.max(e)) * 100, 3),
            "mean_signed_rel_err_pct": round(float(np.mean(self.rel_errors)) * 100, 3) if self.rel_errors else None,
        }


def evaluate(seeds, difficulty: str = "moderate", mode: str = "manual", click_sigma_px: float = 0.0,
             pipeline: MeasurementPipeline | None = None) -> EvalStats:
    """Measure every object of every scene and compare with ground truth.

    ``manual``: the true corner pixels (plus optional Gaussian click noise) are
    fed to the manual mode. ``auto``: objects are segmented automatically and
    matched to ground truth by centroid (unmatched = missed).
    """
    pipe = pipeline or MeasurementPipeline(50.0)
    stats = EvalStats(difficulty, mode)
    for seed in seeds:
        sc = random_scene(int(seed), difficulty=difficulty)
        rng = np.random.default_rng(int(seed) + 7)
        stats.scenes += 1
        auto_res = pipe.analyze(sc.image, Mode.AUTO) if mode == "auto" else None
        for obj, corners in zip(sc.objects, sc.object_corners_px):
            stats.objects += 1
            if mode == "manual":
                clicks = corners + rng.normal(0, click_sigma_px, corners.shape) if click_sigma_px else corners
                res = pipe.analyze(sc.image, Mode.MANUAL, clicks)
                if res.status == "no_marker":
                    stats.marker_failures += 1
                    continue
                if not res.has_measurement:
                    continue
                m = res.primary
                # Manual width = mean of the visually top/bottom edges; compare against
                # the matching true side by checking which pairing is consistent.
                gt = sorted([obj.width_mm, obj.height_mm])
                got = sorted([m.width_mm, m.height_mm])
            else:
                if auto_res.status == "no_marker":
                    stats.marker_failures += 1
                    continue
                centre = corners.mean(axis=0)
                match = None
                for cand in auto_res.measurements if auto_res.status == "ok" else []:
                    if np.linalg.norm(cand.image_points.mean(axis=0) - centre) < 15:
                        match = cand
                if match is None:
                    continue
                gt = sorted([obj.width_mm, obj.height_mm])
                got = sorted([match.width_mm, match.height_mm])
            stats.found += 1
            stats.rel_errors += [got[0] / gt[0] - 1, got[1] / gt[1] - 1]
    return stats


def held_out_seeds(n: int) -> range:
    return range(HELD_OUT_START, HELD_OUT_START + n)
