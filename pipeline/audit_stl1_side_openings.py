"""Match visible side apertures and test a bounded correction on the STL-1 hulls."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.benchmark_stl1_four_view_holdout import (
    OUTPUT as HULL_ROOT, VIEWS, _load_upright, _normalize_mask, _score,
)
from pipeline.pilot_stl1_hunyuan_relief_transfer import FRAME, _project_fixed
from pipeline.reconstruct_dataset_phase3 import _cell, _error_overlay, _fit_volume, _mesh_from_volume, _projections, _read
from pipeline.refine_phase3_1 import _jewelry_transform
from pipeline.run_saraswati_blind_benchmark import _foreground_mask, _sha256, _write_json
from pipeline.train_dataset_phases import _binary_iou
from pipeline.validate_phase3_2 import _basis_camera, _clean_render


OUTPUT = Path("dataset/phase_runs/v1/stl1_side_openings_v1")
MIN_AREA = 6
MAX_CENTER_DISTANCE = 4.0
MIN_SHAPE_IOU = 0.50
MIN_BACKGROUND_SUPPORT = 0.80
PIXEL_ALLOWANCE = 2
MAX_AXIS_LOSS = 0.005
MAX_ANGLED_LOSS = 0.01


def _background_grid(image, foreground, color, scale, size):
    distance = np.linalg.norm(image.astype(np.float32) - np.asarray(color), axis=2)
    x, y, width, height = cv2.boundingRect(foreground.astype(np.uint8))
    origin = np.array([x + (width - 1) / 2, y + (height - 1) / 2])
    matrix = np.column_stack([np.eye(2) * scale, (size - 1) / 2 - scale * origin])
    return cv2.warpAffine(np.uint8(distance <= 12), matrix, (size, size), flags=cv2.INTER_NEAREST) > 0


def _holes(mask, background):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(np.uint8(~mask), connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    result = []
    for idx in range(1, count):
        if idx in border or stats[idx, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        region = labels == idx
        if float(background[region].mean()) >= MIN_BACKGROUND_SUPPORT:
            result.append((region, centroids[idx]))
    return result


def _shift(mask, delta):
    affine = np.column_stack([np.eye(2), delta])
    return cv2.warpAffine(mask.astype(np.uint8), affine, mask.shape[::-1], flags=cv2.INTER_NEAREST) > 0


def _signed_distance(mask):
    return cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 5) - cv2.distanceTransform(
        np.uint8(~mask), cv2.DIST_L2, 5
    )


def _paired_openings(left, right, left_bg, right_bg):
    lhs, rhs = _holes(left, left_bg), _holes(right, right_bg)
    pair_options = []
    diagnostics = []
    for i, (a, center_a) in enumerate(lhs):
        for j, (b, center_b) in enumerate(rhs):
            delta = center_b - center_a
            distance = float(np.linalg.norm(delta))
            centered_a = _shift(a, delta / 2)
            centered_b = _shift(b, -delta / 2)
            overlap = _binary_iou(centered_a, centered_b)
            diagnostics.append({
                "left_center_grid_xy": center_a.tolist(), "right_center_mirrored_grid_xy": center_b.tolist(),
                "center_distance_grid_px": distance, "registered_shape_iou": overlap,
                "within_center_distance": distance <= MAX_CENTER_DISTANCE, "passes_shape_overlap": overlap >= MIN_SHAPE_IOU,
            })
            if distance <= MAX_CENTER_DISTANCE and overlap >= MIN_SHAPE_IOU:
                pair_options.append((i, j, distance, overlap, centered_a, centered_b))
    pairs = []
    mask = np.zeros_like(left)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PIXEL_ALLOWANCE + 1,) * 2)
    for i, j, distance, overlap, ca, cb in pair_options:
        # Ambiguous repeated openings require a uniquely matched feature.
        if sum(row[0] == i or row[1] == j for row in pair_options) != 1:
            continue
        a, center_a = lhs[i]
        b, center_b = rhs[j]
        fused = (_signed_distance(ca) + _signed_distance(cb)) > 0
        fused &= (cv2.dilate(np.uint8(a), kernel) > 0) & (cv2.dilate(np.uint8(b), kernel) > 0)
        if not fused.any():
            continue
        mask |= fused
        pairs.append({
            "left_center_grid_xy": center_a.tolist(), "right_center_mirrored_grid_xy": center_b.tolist(),
            "center_distance_grid_px": distance, "registered_shape_iou": overlap,
            "left_area_px": int(a.sum()), "right_area_px": int(b.sum()), "fused_area_px": int(fused.sum()),
        })
    left_holes = np.logical_or.reduce([region for region, _ in lhs], axis=0) if lhs else np.zeros_like(left)
    right_holes = np.logical_or.reduce([region for region, _ in rhs], axis=0) if rhs else np.zeros_like(right)
    return mask, pairs, {"left": len(lhs), "right": len(rhs)}, diagnostics, left_holes, right_holes


def _opening_preview(left, right, fused, before, after, left_image, right_image, left_holes, right_holes):
    mask = np.full((*left.shape, 3), 245, dtype=np.uint8)
    mask[fused & ~before] = (75, 160, 85)
    mask[fused & before & ~after] = (50, 165, 229)
    mask[fused & after] = (45, 65, 210)
    if not fused.any():
        mask[left_holes] = (75, 160, 85)
        mask[right_holes] = (225, 110, 45)
        mask[left_holes & right_holes] = (140, 75, 150)
    return np.hstack([
        _cell(left_image, "LEFT SOURCE"),
        _cell(np.fliplr(right_image), "RIGHT MIRRORED"),
        _cell(_error_overlay(left, before), "HULL / LEFT OVERLAP"),
        _cell(_error_overlay(right, after), "CANDIDATE / RIGHT OVERLAP"),
        _cell(mask, "OPEN / CORRECTED / FILLED" if fused.any() else "UNPAIRED LEFT (GREEN) / RIGHT (BLUE)"),
    ])


def run():
    archive = json.loads((HULL_ROOT / "report.json").read_text(encoding="utf-8"))
    a, e = np.deg2rad([archive["camera"]["azimuth"], archive["camera"]["elevation"]])
    iso_camera = _basis_camera("stl1_iso", (np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)))
    side_camera = _basis_camera("left", (-1, 0, 0))
    results = []
    for row in archive["objects"]:
        object_id = row["object_id"]
        if row["split"] not in {"train", "val"}:
            continue
        record = json.loads(Path(row["generation_record"]).read_text(encoding="utf-8"))
        masks, metadata, images = {}, {}, {}
        for view in VIEWS:
            source = record["source_images"][view]
            path = Path(source["path"])
            if _sha256(path) != source["sha256"]:
                raise ValueError(f"Baseline source changed for {object_id}/{view}")
            masks[view], metadata[view] = _foreground_mask(path)
            images[view] = _read(path)
        size = record["resolution"]
        volume, _, fit, grids = _fit_volume(masks, size)
        if fit["selected_projection_iou"] != record["fit"]["selected_projection_iou"]:
            raise ValueError(f"Hull differs from the recorded run for {object_id}")
        scales = fit["axis_alignment"]["warp_scales_input_px_to_voxel"]
        visible = {view: _background_grid(images[view], masks[view], metadata[view]["background_bgr"], scales[view], size)
                   for view in ("lsv", "rsv")}
        right = np.fliplr(grids["rsv"])
        fused, pairs, openings, diagnostics, left_holes, right_holes = _paired_openings(
            grids["lsv"], right, visible["lsv"], np.fliplr(visible["rsv"])
        )
        projected = _projections(volume)
        result = {"object_id": object_id, "split": row["split"], "candidate_holes": openings, "matches": pairs,
                  "pair_diagnostics": diagnostics,
                  "source_image_hashes": {view: record["source_images"][view]["sha256"] for view in VIEWS},
                  "matched_pixels": int(fused.sum()), "baseline_filled_pixels": int((fused & projected["lsv"]).sum()),
                  "decision": "no_matched_opening" if not pairs else "baseline_already_open"}
        if not any(openings.values()):
            results.append(result)
            continue
        source = Path(row["mesh"])
        if _sha256(source) != record["proposal"]["sha256"]:
            raise ValueError(f"Hull mesh changed for {object_id}")
        base = _load_upright(source)
        candidate = base
        after = projected
        folder = OUTPUT / object_id
        folder.mkdir(parents=True, exist_ok=True)
        filtered = volume & ~fused[:, :, None]
        removed = int(volume.sum() - filtered.sum())
        result["removed_voxels_proposed"] = removed
        if removed:
            old_span = np.ptp(np.argwhere(volume), axis=0).max() + 1
            new_span = np.ptp(np.argwhere(filtered), axis=0).max() + 1
            mesh = _mesh_from_volume(filtered, nominal_size_mm=50.0 * new_span / old_span)
            mesh.vertices *= [1, -1, -1]
            after = _projections(filtered)
            changes = {view: _binary_iou(grids[view], after[view]) - _binary_iou(grids[view], projected[view])
                       for view in VIEWS}
            checks = {
                "closed_connected_body": bool(mesh.is_volume and mesh.body_count == base.body_count == 1),
                "tunnel_count_change_bounded": bool(0 <= base.euler_number - mesh.euler_number <= 2 * len(pairs)),
                "source_iou_preserved": min(changes.values()) >= -MAX_AXIS_LOSS,
                "matched_region_cleared": not bool((after["lsv"] & fused).any()),
            }
            result["candidate_checks"] = checks
            result["source_iou_deltas"] = changes
            result["baseline_euler"] = int(base.euler_number)
            result["candidate_euler"] = int(mesh.euler_number)
            if all(checks.values()):
                candidate = mesh
                result["decision"] = "passes_source_structure_checks"
            else:
                result["decision"] = "retain_hull_after_source_checks"

        iso = Path(row["iso_path"])
        if _sha256(iso) != row["iso_sha256"]:
            raise ValueError(f"Angled image changed for {object_id}")
        target = _normalize_mask(_foreground_mask(iso)[0])
        transform = _jewelry_transform(base, iso_camera, FRAME)
        scores = {
            name: _score(target, _project_fixed(mesh, iso_camera, transform))
            for name, mesh in (("baseline", base), ("candidate", candidate))
        }
        result["unused_angled_view"] = scores
        angle_loss = scores["baseline"]["silhouette_iou"] - scores["candidate"]["silhouette_iou"]
        result["unused_angle_guard_passed"] = angle_loss <= MAX_ANGLED_LOSS
        if candidate is not base and angle_loss > MAX_ANGLED_LOSS:
            result["decision"] = "retain_hull_after_independent_view_check"
        if result["decision"] == "passes_source_structure_checks":
            mesh_path = folder / "side_opening_candidate.obj"
            export = candidate.copy()
            export.vertices *= [1, -1, -1]
            export.export(mesh_path)
            reread = _load_upright(mesh_path)
            if not reread.is_volume or reread.body_count != candidate.body_count or reread.euler_number != candidate.euler_number:
                raise ValueError(f"Export changed topology for {object_id}")
            result["mesh"] = str(mesh_path)
            result["mesh_sha256"] = _sha256(mesh_path)
        side_frame = _jewelry_transform(base, side_camera, FRAME)
        shade = lambda mesh: cv2.cvtColor(_clean_render(mesh, side_camera, target.shape, side_frame), cv2.COLOR_BGR2GRAY)
        preview = folder / "comparison.png"
        before_after = _opening_preview(grids["lsv"], right, fused, projected["lsv"], after["lsv"],
                                        images["lsv"], images["rsv"], left_holes, right_holes)
        geometry = np.hstack([
            _cell(shade(base), "HULL / LEFT"), _cell(shade(candidate), "SELECTED / LEFT"),
            _cell(_read(iso), "UNUSED ANGLED SOURCE"),
            _cell(_error_overlay(target, _project_fixed(candidate, iso_camera, transform)), "SELECTED / ANGLED OVERLAP"),
            _cell(np.full(target.shape, 248, dtype=np.uint8), result["decision"].replace("_", " ")),
        ])
        if not cv2.imwrite(str(preview), np.vstack([before_after, geometry])):
            raise OSError(f"Could not write {preview}")
        result["preview"] = str(preview)
        _write_json(folder / "report.json", result)
        results.append(result)
        print(object_id, len(pairs), removed, result["decision"], flush=True)
    _write_json(OUTPUT / "report.json", {
        "method": "match backdrop-like enclosed holes in the opposing side images; clear matched silhouette rays",
        "settings": {"minimum_area_px": MIN_AREA, "maximum_center_distance_px": MAX_CENTER_DISTANCE,
                     "minimum_pair_iou": MIN_SHAPE_IOU, "minimum_background_support": MIN_BACKGROUND_SUPPORT,
                     "pixel_allowance": PIXEL_ALLOWANCE, "maximum_source_iou_loss": MAX_AXIS_LOSS,
                     "maximum_unused_angle_iou_loss": MAX_ANGLED_LOSS},
        "limits": ["Only the 18 training and three validation rings were inspected.",
                   "The angled image is used for independent screening. It does not define the cut.",
                   "The projection uses approximate cameras; visible negative space does not establish hidden interior shape."],
        "objects": results,
    })


if __name__ == "__main__":
    run()
