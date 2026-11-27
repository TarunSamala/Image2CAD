"""Test a rounded four-view hull with the frozen STL-1 angled benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.benchmark_stl1_four_view_holdout import (
    OUTPUT as HULL_ROOT, VIEWS, _angle_candidates, _load_upright, _normalize_mask, _project, _score,
)
from pipeline.reconstruct_dataset_phase3 import (
    _cell, _error_overlay, _fit_volume, _mesh_from_volume, _projections, _read, _side_candidates,
)
from pipeline.run_saraswati_blind_benchmark import _foreground_mask, _sha256, _write_json
from pipeline.train_dataset_phases import _binary_iou


OUTPUT = Path("dataset/phase_runs/v1/stl1_rounded_hull_v1")
RADII = (1.0, 2.0, 4.0, 6.0)
MAX_INPUT_LOSS = 0.01
MIN_MEAN_GAIN = 0.02
MAX_RING_LOSS = 0.005


def _signed_distance(mask):
    foreground = mask.astype(np.uint8)
    inside = cv2.distanceTransform(foreground, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - foreground, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Samples sit at pixel centers, half a grid step from the interface.
    return np.where(mask, inside - 0.5, 0.5 - outside)


def _rounded_volume(base, fields, radius):
    front, top, side = fields
    # A smooth minimum trims corners where multiple view boundaries coincide.
    # Choosing only from existing occupied voxels preserves every empty ray.
    penalty = np.exp(-front / radius)[:, None, :] + np.exp(-top / radius)[None, :, :]
    penalty += np.exp(-side / radius)[:, :, None]
    return base & (penalty <= 1)


def _prepare(row):
    generation = json.loads(Path(row["generation_record"]).read_text(encoding="utf-8"))
    masks = {}
    for view in VIEWS:
        source = generation["source_images"][view]
        path = Path(source["path"])
        if _sha256(path) != source["sha256"]:
            raise ValueError(f"Changed source image: {path}")
        masks[view] = _foreground_mask(path)[0]
    volume, side, fit, grids = _fit_volume(masks, generation["resolution"])
    if side != generation["side_candidate"] or fit != generation["fit"]:
        raise ValueError(f"Frozen reconstruction changed: {row['object_id']}")
    fields = [_signed_distance(mask) for mask in (
        grids["front"], grids["top"], _side_candidates(grids["lsv"], grids["rsv"])[side],
    )]
    path = Path(row["mesh"])
    if _sha256(path) != generation["proposal"]["sha256"]:
        raise ValueError(f"Frozen mesh changed: {path}")
    return volume, grids, fields, _load_upright(path)


def _trial(row, radii, camera):
    volume, grids, fields, base = _prepare(row)
    frozen_path = Path(row["iso_path"])
    if _sha256(frozen_path) != row["iso_sha256"]:
        raise ValueError(f"Changed angled reference: {frozen_path}")
    target = _normalize_mask(_foreground_mask(frozen_path)[0])
    projection = _project(base, camera)
    before = _score(target, projection)
    if before != row["four_view"]:
        raise ValueError(f"Could not reproduce the baseline: {row['object_id']}")
    result = {"object_id": row["object_id"], "split": row["split"], "baseline": before, "trials": []}
    for radius in radii:
        rounded = _rounded_volume(volume, fields, radius)
        removed = int(np.count_nonzero(volume) - np.count_nonzero(rounded))
        projected = _projections(rounded)
        changes = {
            view: round(_binary_iou(grids[view], projected[view]) - row["input_view_iou"][view], 6)
            for view in VIEWS
        }
        mesh = _mesh_from_volume(rounded, nominal_size_mm=50.0) if rounded.any() and removed else None
        checks = {
            "changed_geometry": removed > 0,
            "input_overlap_retained": min(changes.values()) >= -MAX_INPUT_LOSS,
            "closed_metal_body_and_tunnel_count_retained": mesh is not None and bool(
                mesh.is_volume and mesh.body_count == base.body_count == 1 and mesh.euler_number == base.euler_number
            ),
        }
        trial = {"radius_voxels": radius, "removed_voxels": removed, "input_iou_delta": changes,
                 "checks": checks, "eligible": all(checks.values())}
        if mesh is not None:
            mesh.vertices *= [1, -1, -1]
            after_projection = _project(mesh, camera)
            trial["angled"] = _score(target, after_projection)
        if row["split"] == "val" and mesh is not None:
            folder = OUTPUT / row["object_id"]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "rounded_hull.obj"
            mesh.vertices *= [1, -1, -1]
            mesh.export(path)
            exported = _load_upright(path)
            if _score(target, _project(exported, camera)) != trial["angled"] or exported.euler_number != mesh.euler_number:
                raise ValueError(f"Export changed the measured mesh: {path}")
            preview = folder / "angled_comparison.png"
            score = trial["angled"]["silhouette_iou"]
            comparison = np.hstack([
                _cell(_read(frozen_path), "UNUSED ANGLED IMAGE"),
                _cell(target, "REFERENCE SILHOUETTE"),
                _cell(_error_overlay(target, projection), f"FROZEN HULL {before['silhouette_iou']:.3f}"),
                _cell(_error_overlay(target, after_projection), f"ROUNDED HULL {score:.3f}"),
            ])
            if not cv2.imwrite(str(preview), comparison):
                raise OSError(f"Could not write {preview}")
            trial.update(mesh=str(path), mesh_sha256=_sha256(path), preview=str(preview))
        result["trials"].append(trial)
    return result


def _summarize(rows, radius):
    trials = [next(trial for trial in row["trials"] if trial["radius_voxels"] == radius) for row in rows]
    chosen = [trial.get("angled", row["baseline"]) for row, trial in zip(rows, trials)]
    deltas = [after["silhouette_iou"] - row["baseline"]["silhouette_iou"] for row, after in zip(rows, chosen)]
    return {
        "objects": len(rows), "eligible_objects": sum(trial["eligible"] for trial in trials),
        "baseline_mean_iou": float(np.mean([row["baseline"]["silhouette_iou"] for row in rows])),
        "candidate_mean_iou": float(np.mean([after["silhouette_iou"] for after in chosen])),
        "mean_iou_delta": float(np.mean(deltas)), "worst_iou_delta": min(deltas),
        "mean_boundary_f1_delta": float(np.mean([
            after["boundary_f1_2px"] - row["baseline"]["boundary_f1_2px"] for row, after in zip(rows, chosen)
        ])),
    }


def run():
    path = HULL_ROOT / "report.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    pose = frozen["camera"]
    camera = next(camera for a, e, camera in _angle_candidates()
                  if (a, e) == (pose["azimuth"], pose["elevation"]))
    train = [_trial(row, RADII, camera) for row in frozen["objects"] if row["split"] == "train"]
    summaries = {radius: _summarize(train, radius) for radius in RADII}
    # Score the strongest admissible setting. If none pass across train, still
    # evaluate the least disruptive setting and mark it diagnostic only.
    admissible = [radius for radius, result in summaries.items() if result["eligible_objects"] == len(train)]
    selected = max(admissible, key=lambda radius: summaries[radius]["mean_iou_delta"]) if admissible else RADII[0]
    print(f"Train selected radius {selected}: {summaries[selected]}", flush=True)
    validation = [_trial(row, (selected,), camera) for row in frozen["objects"] if row["split"] == "val"]
    result = _summarize(validation, selected)
    promote = (
        bool(admissible) and result["eligible_objects"] == len(validation)
        and result["mean_iou_delta"] >= MIN_MEAN_GAIN and result["worst_iou_delta"] >= -MAX_RING_LOSS
        and result["mean_boundary_f1_delta"] >= 0
    )
    _write_json(OUTPUT / "report.json", {
        "method": "smooth intersection of front, top and selected side signed distance fields",
        "frozen_benchmark_sha256": _sha256(path),
        "camera": {"azimuth": pose["azimuth"], "elevation": pose["elevation"]},
        "settings": {"radii_voxels": RADII, "max_input_iou_loss": MAX_INPUT_LOSS,
                     "min_validation_mean_iou_gain": MIN_MEAN_GAIN, "max_validation_ring_iou_loss": MAX_RING_LOSS},
        "selected_radius_voxels": selected, "train": summaries, "validation": result,
        "decision": "promote" if promote else "retain_frozen_hull",
        "limits": ["Approximate camera and display scale.", "This geometry trial only removes material.",
                   "Paired OBJ and test-ring images were not used."],
        "objects": train + validation,
    })
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    run()
