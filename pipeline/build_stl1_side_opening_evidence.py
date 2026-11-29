"""Retain agreed and disputed negative space in the frozen hull frame."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.audit_stl1_side_openings import OUTPUT as PROPOSALS, _background_grid, _holes
from pipeline.benchmark_stl1_four_view_holdout import OUTPUT as HULL_ROOT, VIEWS, _load_upright
from pipeline.reconstruct_dataset_phase3 import _cell, _fit_volume, _read
from pipeline.run_saraswati_blind_benchmark import _foreground_mask, _sha256, _write_json


OUTPUT = Path("dataset/phase_runs/v1/stl1_side_opening_evidence_v1")
LEFT_ONLY, RIGHT_ONLY, BOTH = 1, 2, 3


def _observed_holes(outline, background):
    components = _holes(outline, background)
    return np.logical_or.reduce([mask for mask, _ in components]) if components else np.zeros_like(outline)


def measure_side_rays(mesh, labels, voxel_scale):
    """Test axis rays through the measured pixel centers against the triangles."""
    if labels.ndim != 2 or labels.shape[0] != labels.shape[1] or voxel_scale <= 0:
        raise ValueError("Opening labels require the square hull grid and a positive voxel scale")
    # The upright frame flips Y and Z relative to the grid in the hull builder.
    vertices = np.asarray(mesh.vertices)[:, [1, 2]] * -1 / voxel_scale + (labels.shape[0] - 1) / 2
    triangles = vertices[mesh.faces]
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    occupied = np.zeros_like(labels, dtype=bool)
    for row, col in np.argwhere(labels > 0):
        point = np.array([col, row])
        valid = ((low <= point + 1e-7) & (high >= point - 1e-7)).all(axis=1)
        if not valid.any():
            continue
        a, b, c = triangles[valid].transpose(1, 0, 2)
        ab, bc, ca = b - a, c - b, a - c

        def det(u, v):
            return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

        area = det(ab, c - a)
        signs = np.column_stack([det(ab, point - a), det(bc, point - b), det(ca, point - c)])
        inside = (signs >= -1e-7).all(axis=1) | (signs <= 1e-7).all(axis=1)
        occupied[row, col] = bool(np.any((np.abs(area) > 1e-9) & inside))
    agreed = labels == BOTH
    disputed = (labels == LEFT_ONLY) | (labels == RIGHT_ONLY)
    return {
        "confirmed_rays": int(agreed.sum()),
        "confirmed_rays_blocked": int((occupied & agreed).sum()),
        "disputed_rays": int(disputed.sum()),
        "disputed_rays_open": int((~occupied & disputed).sum()),
    }


def _preview(left, right, labels):
    swatch = np.full((*labels.shape, 3), 245, dtype=np.uint8)
    swatch[labels == BOTH] = (55, 155, 68)
    swatch[labels == LEFT_ONLY] = (49, 147, 224)
    swatch[labels == RIGHT_ONLY] = (170, 114, 56)
    rows, cols = np.where(labels > 0)
    margin = 8
    crop = swatch[max(0, rows.min() - margin):rows.max() + margin + 1,
                  max(0, cols.min() - margin):cols.max() + margin + 1]
    return np.hstack([
        _cell(left, "LEFT SOURCE"), _cell(np.fliplr(right), "RIGHT SOURCE MIRRORED"),
        _cell(crop, "GREEN BOTH / AMBER L / BLUE R"),
    ])


def run():
    archive = json.loads((HULL_ROOT / "report.json").read_text(encoding="utf-8"))
    proposed = json.loads((PROPOSALS / "report.json").read_text(encoding="utf-8"))
    drafts = {row["object_id"]: row for row in proposed["objects"] if row.get("mesh")}
    results = []
    for row in archive["objects"]:
        object_id = row["object_id"]
        if row["split"] not in {"train", "val"}:
            continue
        record = json.loads(Path(row["generation_record"]).read_text(encoding="utf-8"))
        masks, images, extraction = {}, {}, {}
        for view in VIEWS:
            source = record["source_images"][view]
            path = Path(source["path"])
            if _sha256(path) != source["sha256"]:
                raise ValueError(f"Source image changed for {object_id}/{view}")
            masks[view], extraction[view] = _foreground_mask(path)
            if view in ("lsv", "rsv"):
                images[view] = _read(path)
        size = record["resolution"]
        volume, _, fit, grids = _fit_volume(masks, size)
        if fit["selected_projection_iou"] != record["fit"]["selected_projection_iou"]:
            raise ValueError(f"Frozen hull projection changed: {object_id}")
        scales = fit["axis_alignment"]["warp_scales_input_px_to_voxel"]
        observed = {
            view: _observed_holes(grids[view], _background_grid(
                images[view], masks[view], extraction[view]["background_bgr"], scales[view], size))
            for view in ("lsv", "rsv")
        }
        labels = np.uint8(observed["lsv"]) * LEFT_ONLY + np.uint8(np.fliplr(observed["rsv"])) * RIGHT_ONLY
        hull_file = Path(row["mesh"])
        hull_hash = _sha256(hull_file)
        if hull_hash != record["proposal"]["sha256"]:
            raise ValueError(f"Frozen hull mesh changed: {object_id}")
        voxel_scale = float(50.0 / (np.ptp(np.argwhere(volume), axis=0).max() + 1))
        result = {
            "object_id": object_id, "split": row["split"], "hull_sha256": hull_hash,
            "source_hashes": {view: record["source_images"][view]["sha256"] for view in VIEWS},
            "voxel_scale_display_units": voxel_scale, "grid_size": size,
            "confirmed_pixels": int((labels == BOTH).sum()),
            "disputed_pixels": int(((labels == LEFT_ONLY) | (labels == RIGHT_ONLY)).sum()),
            "status": "no_aperture_evidence",
        }
        if labels.any():
            output = OUTPUT / object_id
            output.mkdir(parents=True, exist_ok=True)
            label_path = output / "side_opening_labels.png"
            preview = output / "side_opening_evidence.png"
            if not cv2.imwrite(str(label_path), labels) or not cv2.imwrite(
                str(preview), _preview(images["lsv"], images["rsv"], labels)
            ):
                raise OSError(f"Could not write aperture evidence for {object_id}")
            hull_evidence = measure_side_rays(_load_upright(hull_file), labels, voxel_scale)
            status = "source_disagreement_only"
            if result["confirmed_pixels"]:
                status = "confirmed_core_preserved" if not hull_evidence["confirmed_rays_blocked"] else "review_blocked_core"
            result.update({
                "status": status, "label_image": str(label_path), "label_sha256": _sha256(label_path),
                "preview": str(preview), "hull_evidence": hull_evidence,
            })
            if object_id in drafts:
                draft = drafts[object_id]
                candidate = Path(draft["mesh"])
                if _sha256(candidate) != draft["mesh_sha256"]:
                    raise ValueError(f"Boundary proposal changed: {object_id}")
                trial = measure_side_rays(_load_upright(candidate), labels, voxel_scale)
                result["boundary_proposal"] = {
                    "mesh": str(candidate), "measurements": trial,
                    "confirmed_rays_unblocked_delta": hull_evidence["confirmed_rays_blocked"] - trial["confirmed_rays_blocked"],
                    "disputed_rays_open_delta": trial["disputed_rays_open"] - hull_evidence["disputed_rays_open"],
                    "decision": "retain_as_boundary_hypothesis",
                }
        results.append(result)
    _write_json(OUTPUT / "report.json", {
        "method": "unshifted overlap of independent backdrop-like enclosed regions; triangle ray checks in the same hull frame",
        "labels": {"0": "unlabelled", "1": "left_only", "2": "right_only", "3": "both_sides_open"},
        "policy": {"confirmed_rays_blocked_allowed": 0, "disputed_pixels_authorize_cut": False,
                   "no_evidence_counts_as_clear": False},
        "limitations": ["Approximate axis registration.", "Disputed rays are unknown, not solid or empty ground truth.",
                        "Matching projections do not resolve physical cavity dimensions."],
        "summary": dict(Counter(row["status"] for row in results)), "objects": results,
    })
    print(json.dumps(dict(Counter(row["status"] for row in results)), indent=2))


if __name__ == "__main__":
    run()
