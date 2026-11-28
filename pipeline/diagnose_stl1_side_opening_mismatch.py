"""Measure whether an opposing side-opening mismatch survives coordinate changes."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.audit_stl1_side_openings import (
    OUTPUT as AUDIT_ROOT, _background_grid, _holes, _shift,
)
from pipeline.benchmark_stl1_four_view_holdout import OUTPUT as HULL_ROOT, VIEWS
from pipeline.reconstruct_dataset_phase3 import _calibrated_grids, _cell, _fit_volume, _projections, _read
from pipeline.run_saraswati_blind_benchmark import _foreground_mask, _sha256, _write_json
from pipeline.train_dataset_phases import _binary_iou


OUTPUT = Path("dataset/phase_runs/v1/stl1_side_opening_diagnostics_v1")
OBJECTS = ("ring_003", "ring_010", "ring_004")
RESOLUTIONS = (128, 256, 512)


def _nearest_hole(components, anchor, radius):
    nearby = [(float(np.linalg.norm(center - anchor)), region, center)
              for region, center in components if np.linalg.norm(center - anchor) <= radius]
    if not nearby:
        return None
    _, region, center = min(nearby, key=lambda item: item[0])
    return region, center


def _normalize_area(mask, center, target_area, target_center):
    scale = np.sqrt(target_area / np.count_nonzero(mask))
    affine = np.column_stack([np.eye(2) * scale, target_center - scale * center])
    return cv2.warpAffine(mask.astype(np.uint8), affine, mask.shape[::-1],
                          flags=cv2.INTER_NEAREST) > 0


def _measure(left, right, left_center, right_center, left_outline, right_outline):
    a, b = int(left.sum()), int(right.sum())
    midpoint = (left_center + right_center) / 2
    aligned_left = _shift(left, midpoint - left_center)
    aligned_right = _shift(right, midpoint - right_center)
    normalized_left = _normalize_area(left, left_center, max(a, b), midpoint)
    normalized_right = _normalize_area(right, right_center, max(a, b), midpoint)
    return {
        "left_area_px": a,
        "right_area_px": b,
        "smaller_to_larger_opening_area": min(a, b) / max(a, b),
        "smaller_to_larger_whole_outline_area": int(min(left_outline.sum(), right_outline.sum()))
        / int(max(left_outline.sum(), right_outline.sum())),
        "center_gap_px": float(np.linalg.norm(left_center - right_center)),
        "iou_before_center_alignment": _binary_iou(left, right),
        "iou_after_center_alignment": _binary_iou(aligned_left, aligned_right),
        "iou_after_center_and_area_alignment_diagnostic_only": _binary_iou(normalized_left, normalized_right),
        "smaller_centered_mask_covered_fraction": int((aligned_left & aligned_right).sum())
        / min(int(aligned_left.sum()), int(aligned_right.sum())),
    }


def _photo_crop(image, foreground, anchor, scale, size, mirror=False):
    x, y, w, h = cv2.boundingRect(foreground.astype(np.uint8))
    origin = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    center = origin + (anchor - (size - 1) / 2) / scale
    radius = int(round(12 * size / 128 / scale))
    cx, cy = np.rint(center).astype(int)
    crop = image[max(0, cy - radius):cy + radius, max(0, cx - radius):cx + radius]
    return np.fliplr(crop).copy() if mirror else crop


def _preview(left_image, right_image, left, right, occupied, center, size):
    canvas = np.full((size, size, 3), 245, dtype=np.uint8)
    canvas[left] = (75, 170, 90)
    canvas[right] = (210, 120, 55)
    canvas[left & right] = (140, 85, 135)
    canvas[left & right & occupied] = (45, 65, 210)
    x, y = np.rint(center).astype(int)
    radius = round(12 * size / 128)
    zoom = canvas[max(0, y - radius):y + radius, max(0, x - radius):x + radius]
    return np.hstack([
        _cell(left_image, "LEFT / OPENING DETAIL"),
        _cell(right_image, "RIGHT MIRRORED / DETAIL"),
        _cell(zoom, "GREEN LEFT / PURPLE COMMON"),
    ])


def run():
    frozen = json.loads((AUDIT_ROOT / "report.json").read_text(encoding="utf-8"))
    audited = {row["object_id"]: row for row in frozen["objects"]}
    hull = json.loads((HULL_ROOT / "report.json").read_text(encoding="utf-8"))
    records = {row["object_id"]: row for row in hull["objects"]}
    results = []
    for object_id in OBJECTS:
        row = records[object_id]
        record = json.loads(Path(row["generation_record"]).read_text(encoding="utf-8"))
        reference = audited[object_id]
        pair = reference["pair_diagnostics"][0]
        base_size = int(record["resolution"])
        masks, images, metadata = {}, {}, {}
        for view in VIEWS:
            source = record["source_images"][view]
            path = Path(source["path"])
            if _sha256(path) != source["sha256"] or source["sha256"] != reference["source_image_hashes"][view]:
                raise ValueError(f"Source image changed: {object_id}/{view}")
            masks[view], metadata[view] = _foreground_mask(path)
            images[view] = _read(path)
        folder = OUTPUT / object_id
        folder.mkdir(parents=True, exist_ok=True)
        baseline, _, baseline_fit, _ = _fit_volume(masks, base_size)
        if baseline_fit["selected_projection_iou"] != record["fit"]["selected_projection_iou"]:
            raise ValueError(f"Baseline projection changed: {object_id}")
        occupied = _projections(baseline)["lsv"]
        scales, axes_checks = [], None
        for size in RESOLUTIONS:
            grids, alignment = _calibrated_grids(masks, size)
            factor = (size - 8) / (base_size - 8)
            left_anchor = (np.asarray(pair["left_center_grid_xy"]) - (base_size - 1) / 2) * factor + (size - 1) / 2
            right_anchor = (np.asarray(pair["right_center_mirrored_grid_xy"]) - (base_size - 1) / 2) * factor + (size - 1) / 2
            bg = {
                view: _background_grid(images[view], masks[view], metadata[view]["background_bgr"],
                                       alignment["warp_scales_input_px_to_voxel"][view], size)
                for view in ("lsv", "rsv")
            }
            left_outline, right_outline = grids["lsv"], np.fliplr(grids["rsv"])
            lhs = _nearest_hole(_holes(left_outline, bg["lsv"]), left_anchor, 3 * factor)
            rhs = _nearest_hole(_holes(right_outline, np.fliplr(bg["rsv"])), right_anchor, 3 * factor)
            if lhs is None or rhs is None:
                scales.append({"grid_size": size, "status": "unresolved"})
                continue
            left, lc = lhs
            right, rc = rhs
            scales.append({"grid_size": size, **_measure(left, right, lc, rc, left_outline, right_outline)})
            if size == base_size:
                common = left & right
                axes_checks = {
                    "common_observed_open_pixels": int(common.sum()),
                    "common_pixels_filled_in_hull": int((common & occupied).sum()),
                    "left_only_open_pixels": int((left & ~right).sum()),
                    "right_only_open_pixels": int((right & ~left).sum()),
                }
            if size == RESOLUTIONS[-1]:
                photo_scales = alignment["warp_scales_input_px_to_voxel"]
                left_image = _photo_crop(images["lsv"], masks["lsv"], lc, photo_scales["lsv"], size)
                right_image = _photo_crop(images["rsv"], masks["rsv"], np.array([size - 1 - rc[0], rc[1]]),
                                          photo_scales["rsv"], size, mirror=True)
                shift = (size - 1) / 2 - factor * (base_size - 1) / 2
                affine = np.column_stack([np.eye(2) * factor, np.full(2, shift)])
                hull_pixels = cv2.warpAffine(np.uint8(occupied), affine, (size, size),
                                             flags=cv2.INTER_NEAREST) > 0
                preview = _preview(left_image, right_image, left, right, hull_pixels, (lc + rc) / 2, size)
                if not cv2.imwrite(str(folder / "comparison.png"), preview):
                    raise OSError(f"Could not save comparison for {object_id}")
        result = {
            "object_id": object_id, "split": row["split"], "frozen_decision": reference["decision"],
            "source_image_hashes": reference["source_image_hashes"], "per_resolution": scales,
            "frozen_frame_hull_evidence": axes_checks,
            "preview": str(folder / "comparison.png") if (folder / "comparison.png").is_file() else None,
        }
        _write_json(folder / "report.json", result)
        results.append(result)
        print(object_id, scales[-1], flush=True)
    _write_json(OUTPUT / "report.json", {
        "method": "compare matched source regions under centering and diagnostic area normalization at three resolutions",
        "scope": "two train controls and one validation diagnosis",
        "claims": {"changes_prior_gate_or_meshes": False, "physical_occlusion_established": False},
        "interpretation": "Direct agreement is the overlap of the unshifted observations in the frozen hull frame. "
                          "Any cut outside that overlap is an inferred boundary refinement.",
        "objects": results,
    })


if __name__ == "__main__":
    run()
