"""Prepare posed STL-1 views for Pixal3D and grade returned GLB geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from trimesh.sample import sample_surface

from pipeline.benchmark_stl1_four_view_holdout import (
    AUDIT_SIZE, MARGIN, OUTPUT as HULL_ROOT, VIEWS, _angle_candidates, _load_upright, _normalize_mask, _score,
)
from pipeline.pilot_stl1_hunyuan import _align_mesh
from pipeline.pilot_stl1_hunyuan_relief_transfer import _project_fixed
from pipeline.reconstruct_dataset_phase3 import _cell, _error_overlay, _read
from pipeline.refine_phase3_1 import _jewelry_transform
from pipeline.run_saraswati_blind_benchmark import _foreground_mask, _normalize, _sha256, _write_json
from pipeline.screen_stl1_generated_rings import SIDE_ROOT, _screen, _screen_side, _side_labels
from pipeline.validate_phase3_2 import _basis_camera, _clean_render


OUTPUT = Path("dataset/phase_runs/v1/stl1_pixal3d_v1")
INPUT_SIZE = 1024
FOV = np.deg2rad(20)
RADIUS = 3.1192
FRAME = (MARGIN, MARGIN, AUDIT_SIZE - MARGIN - 1, AUDIT_SIZE - MARGIN - 1)
MIN_ANGLED_IOU = 0.85
DIRECTIONS = {"front": (0, -1, 0), "top": (0, 0, 1), "lsv": (-1, 0, 0), "rsv": (1, 0, 0)}


def _prepare(row, output):
    folder = output / row["object_id"] / "views"
    folder.mkdir(parents=True, exist_ok=True)
    generation = json.loads(Path(row["generation_record"]).read_text(encoding="utf-8"))
    scales = generation["fit"]["axis_alignment"]["warp_scales_input_px_to_voxel"]
    frames, provenance = [], {}
    for view in VIEWS:
        source = generation["source_images"][view]
        path = Path(source["path"])
        if _sha256(path) != source["sha256"]:
            raise ValueError(f"Input image changed: {path}")
        mask, _ = _foreground_mask(path)
        rgba = cv2.cvtColor(_read(path), cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = mask.astype(np.uint8) * 255
        x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
        center = np.array([x + (width - 1) / 2, y + (height - 1) / 2])
        scale = scales[view] * (INPUT_SIZE - 1) / (generation["resolution"] - 1)
        affine = np.column_stack([np.eye(2) * scale, (INPUT_SIZE - 1) / 2 - scale * center])
        canvas = cv2.warpAffine(rgba, affine, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)
        # Keep source RGB interpolation independent of the binary alpha.
        canvas[:, :, 3] = cv2.warpAffine(rgba[:, :, 3], affine, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_NEAREST)
        canvas[canvas[:, :, 3] == 0] = 0
        filename = f"{view}.png"
        prepared = folder / filename
        if not cv2.imwrite(str(prepared), canvas):
            raise OSError(f"Could not save {prepared}")
        camera = _basis_camera(view, DIRECTIONS[view])
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([camera.right, camera.up, camera.direction])
        pose[:3, 3] = RADIUS * np.asarray(camera.direction)
        frames.append({"file_path": filename, "name": view, "transform_matrix": pose.tolist()})
        provenance[view] = {"source_sha256": source["sha256"], "input_sha256": _sha256(prepared)}
    transforms = folder / "transforms.json"
    _write_json(transforms, {"camera_angle_x": FOV, "mesh_scale": 1.0, "frames": frames})
    return {"object_id": row["object_id"], "transforms_sha256": _sha256(transforms), "inputs": provenance}


def _evaluate(row, mesh_path, folder, camera, side):
    generation = json.loads(Path(row["generation_record"]).read_text(encoding="utf-8"))
    base_path = Path(row["mesh"])
    base_hash = _sha256(base_path)
    labels = _side_labels(side, generation, base_hash)
    base = _load_upright(base_path)
    top_path = Path(generation["source_images"]["top"]["path"])
    iso_path = Path(row["iso_path"])
    if (_sha256(iso_path) != row["iso_sha256"] or base_hash != generation["proposal"]["sha256"]
            or _sha256(top_path) != generation["source_images"]["top"]["sha256"]):
        raise ValueError(f"Frozen benchmark changed: {row['object_id']}")
    scene = trimesh.load(mesh_path, force="scene", process=False)
    candidate = trimesh.util.concatenate(scene.dump())
    if not len(candidate.faces) or not np.isfinite(candidate.vertices).all():
        raise ValueError(f"No finite triangle mesh: {mesh_path}")
    # GLB export duplicates positions along UV seams. Weld identical positions
    # on the geometry-only audit mesh while retaining all faces and shells.
    candidate.visual = trimesh.visual.ColorVisuals()
    candidate.merge_vertices(digits_vertex=8)
    candidate.remove_unreferenced_vertices()
    fit = _align_mesh(candidate, base)
    _, center, extent = _normalize(sample_surface(base, 12000, seed=456)[0])
    candidate.vertices = candidate.vertices * extent + center
    top_target = _normalize_mask(_foreground_mask(top_path)[0])
    angle_target = _normalize_mask(_foreground_mask(iso_path)[0])
    top_camera = _basis_camera("top", DIRECTIONS["top"])
    top_frame = _jewelry_transform(base, top_camera, FRAME)
    angle_frame = _jewelry_transform(base, camera, FRAME)
    angle_base = _project_fixed(base, camera, angle_frame)
    angle_candidate = _project_fixed(candidate, camera, angle_frame)
    baseline = _score(angle_target, angle_base)
    if baseline != row["four_view"]:
        raise ValueError(f"Frozen angled baseline changed: {row['object_id']}")
    angled = _score(angle_target, angle_candidate)
    structure = _screen(candidate, top_target, _project_fixed(candidate, top_camera, top_frame), 0.90, 0.75)
    _screen_side(structure, candidate, side, labels)
    preview = folder / f"{row['object_id']}_comparison.png"
    rendered = _clean_render(candidate, camera, angle_target.shape, angle_frame)
    comparison = np.hstack([
        _cell(_read(iso_path), "UNUSED ANGLED REFERENCE"),
        _cell(rendered, "IMPORTED MESH / NO TEXTURE"),
        _cell(_error_overlay(angle_target, angle_base), f"BASELINE {baseline['silhouette_iou']:.3f}"),
        _cell(_error_overlay(angle_target, angle_candidate), f"CANDIDATE {angled['silhouette_iou']:.3f}"),
    ])
    if not cv2.imwrite(str(preview), comparison):
        raise OSError(f"Could not save {preview}")
    return {
        "object_id": row["object_id"], "candidate_mesh_sha256": _sha256(mesh_path), "alignment": fit,
        "baseline_angled": baseline, "candidate_angled": angled, "structure": structure, "preview": str(preview),
        "passes_visual_gate": angled["silhouette_iou"] >= MIN_ANGLED_IOU
        and structure["eligible_for_next_geometry_review"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--candidate-dir", type=Path, help="Folder containing <object_id>.glb files to grade")
    args = parser.parse_args()
    path = HULL_ROOT / "report.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    cohort = [row for row in frozen["objects"] if row["split"] == "val"]
    if args.candidate_dir is None:
        inputs = [_prepare(row, args.output) for row in cohort]
        _write_json(args.output / "inputs.json", {"camera_kind": "axis-based hypotheses", "objects": inputs})
        print(f"Prepared {len(inputs)} rings in {args.output}")
        return
    pose = frozen["camera"]
    camera = next(camera for azimuth, elevation, camera in _angle_candidates()
                  if (azimuth, elevation) == (pose["azimuth"], pose["elevation"]))
    side_path = SIDE_ROOT / "report.json"
    side_rows = {row["object_id"]: row for row in json.loads(side_path.read_text(encoding="utf-8"))["objects"]}
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for row in cohort:
        mesh_path = args.candidate_dir / f"{row['object_id']}.glb"
        if mesh_path.is_file():
            results.append(_evaluate(row, mesh_path, args.output, camera, side_rows[row["object_id"]]))
    accepted = sum(row["passes_visual_gate"] for row in results)
    _write_json(args.output / "evaluation.json", {
        "frozen_benchmark_sha256": _sha256(path), "side_opening_report_sha256": _sha256(side_path),
        "camera": {"azimuth": pose["azimuth"], "elevation": pose["elevation"]},
        "min_angled_iou_per_ring": MIN_ANGLED_IOU, "required": len(cohort), "scored": len(results),
        "passed": accepted, "cohort_passes": accepted == len(cohort), "objects": results,
        "candidate_input_provenance": "external import; inspect provider run records before promotion",
    })
    print(f"{accepted}/{len(cohort)} passed, {len(results)} scored")


if __name__ == "__main__":
    main()
