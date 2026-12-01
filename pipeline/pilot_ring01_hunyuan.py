"""Run a local shape-only pilot on the original Ring01 solitaire images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from trimesh.sample import sample_surface

from pipeline.benchmark_stl1_four_view_holdout import AUDIT_SIZE, _normalize_mask, _score
from pipeline.benchmark_stl1_pixal3d import FRAME, _fit_source_silhouettes
from pipeline.pilot_stl1_hunyuan import OUTPUT, _align_mesh, generate
from pipeline.pilot_stl1_hunyuan_relief_transfer import _project_fixed
from pipeline.reconstruct_dataset_phase3 import _cell, _error_overlay, _read
from pipeline.reconstruct_phase3 import CAMERAS, _mesh_from_volume, _project, _sample, _voxel_points
from pipeline.refine_phase3_1 import _camera, _jewelry_transform
from pipeline.run_saraswati_blind_benchmark import _load_mesh, _normalize, _sha256, _write_json
from pipeline.train_dataset_phases import _binary_iou
from pipeline.validate_phase3_2 import _clean_render


OBJECT_ID = "ring01_solitaire"
ROOT = OUTPUT / OBJECT_ID
PHASE1_MANIFEST = Path("data/ring01_ground_truth_v1/manifest.json")
VARIANTS = ("front-only", "front-left")
FIT_VIEWS = ("front", "side")
REVIEW_VIEWS = ("front", "side", "top", "back", "angled")


def prepare():
    views = json.loads(PHASE1_MANIFEST.read_text(encoding="utf-8"))["views"]
    folder = ROOT / "input"
    folder.mkdir(parents=True, exist_ok=True)
    inputs = {}
    # Both projections share the horizontal band axis. Rotate it into the
    # common up axis required by the model's front and left camera slots.
    for slot, view in (("front", "side"), ("left", "front")):
        image = views[view]["source"]
        mask = views[view]["proposals"]["jewelry"]
        source, silhouette = Path(image["path"]), Path(mask["path"])
        if _sha256(source) != image["sha256"] or _sha256(silhouette) != mask["sha256"]:
            raise ValueError(f"Ring01 source or mask changed: {view}")
        rgba = cv2.cvtColor(_read(source), cv2.COLOR_BGR2BGRA)
        alpha = _read(silhouette, cv2.IMREAD_GRAYSCALE)
        rgba[:, :, 3] = np.where(alpha > 127, 255, 0).astype(np.uint8)
        rgba[rgba[:, :, 3] == 0] = 0
        target = folder / f"{slot}.png"
        if not cv2.imwrite(str(target), cv2.rotate(rgba, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            raise OSError(f"Could not save {target}")
        inputs[slot] = {
            "path": str(target), "sha256": _sha256(target), "source_view": view,
            "source_sha256": image["sha256"], "mask_sha256": mask["sha256"], "rotation_ccw_deg": 90,
        }
    _write_json(folder / "manifest.json", {"object_id": OBJECT_ID, "inputs": inputs})


def _reference_hull(masks):
    """Intersect the two source masks in a common frame set by band width."""
    resolution = 128
    points = _voxel_points(resolution)
    occupied = np.ones(len(points), dtype=bool)
    for view in FIT_VIEWS:
        mask = masks[view]
        x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
        center_x, center_y = x + (width - 1) / 2, y + (height - 1) / 2
        # Allow the solitaire to extend higher than its shared horizontal span.
        radius_px = (width - 1) / 1.5
        frame = center_x - radius_px, center_y - radius_px, center_x + radius_px, center_y + radius_px
        cols, rows = _project(points, CAMERAS[view], frame)
        occupied &= _sample(mask, cols, rows)
    return _mesh_from_volume(occupied.reshape((resolution,) * 3))


def _diagnostic_camera(hull, target):
    """Estimate a shared preview pose using the source hull and angled mask."""
    best = (-1.0, 45, 0, CAMERAS["angled"])
    for tilt in range(20, 81, 10):
        for roll in range(-60, 61, 10):
            camera = _camera(tilt, roll)
            transform = _jewelry_transform(hull, camera, FRAME)
            score = _binary_iou(target, _project_fixed(hull, camera, transform))
            if score > best[0]:
                best = (score, tilt, roll, camera)
    return best[3], {"tilt_deg": best[1], "roll_deg": best[2], "angled_mask_used_for_camera_fit": True}


def evaluate():
    views = json.loads(PHASE1_MANIFEST.read_text(encoding="utf-8"))["views"]
    source_paths, masks = {}, {}
    for view in REVIEW_VIEWS:
        source = views[view]["source"]
        proposal = views[view]["proposals"]["jewelry"]
        source_path, mask_path = Path(source["path"]), Path(proposal["path"])
        if _sha256(source_path) != source["sha256"] or _sha256(mask_path) != proposal["sha256"]:
            raise ValueError(f"Ring01 review input changed: {view}")
        source_paths[view] = source_path
        masks[view] = _read(mask_path, cv2.IMREAD_GRAYSCALE) > 127

    hull = _reference_hull(masks)
    targets = {view: _normalize_mask(mask) for view, mask in masks.items()}
    fit_targets = {view: targets[view] for view in FIT_VIEWS}
    fit_cameras = {view: CAMERAS[view] for view in FIT_VIEWS}
    _, center, extent = _normalize(sample_surface(hull, 12000, seed=456)[0])
    variants = {}
    for variant in VARIANTS:
        directory = ROOT / variant
        path = directory / "hunyuan_shape.obj"
        generation = json.loads((directory / "generation.json").read_text(encoding="utf-8"))
        if _sha256(path) != generation["mesh_sha256"]:
            raise ValueError(f"Generated Ring01 mesh changed: {variant}")
        candidate = _load_mesh(path)
        alignment = _align_mesh(candidate, hull)
        candidate.vertices = candidate.vertices * extent + center
        fitted, registration = _fit_source_silhouettes(candidate, hull, fit_targets, cameras=fit_cameras)
        aligned_path = directory / "aligned_preview.glb"
        fitted.export(aligned_path)
        variants[variant] = (fitted, {
            "generation": generation,
            "alignment": alignment,
            "source_registration": registration,
            "mesh_path": str(aligned_path),
            "triangles": int(len(fitted.faces)),
            "watertight": bool(fitted.is_watertight),
            "consistent_winding": bool(fitted.is_winding_consistent),
            "connected_bodies": int(fitted.body_count),
            "views": {},
        })

    diagnostic, diagnostic_pose = _diagnostic_camera(hull, targets["angled"])
    audit_views = [(view, view, CAMERAS[view]) for view in REVIEW_VIEWS]
    audit_views.append(("angled_pose_diagnostic", "angled", diagnostic))
    results, panels = {}, []
    for name, view, camera in audit_views:
        transform = _jewelry_transform(hull, camera, FRAME)
        target = targets[view]
        baseline = _project_fixed(hull, camera, transform)
        results[name] = _score(target, baseline)
        reference_label = "ANGLE / POSE FIT DIAGNOSTIC" if name != view else f"{view.upper()} REFERENCE"
        row = [_cell(_read(source_paths[view]), reference_label),
               _cell(_error_overlay(target, baseline), f"MASK HULL {results[name]['silhouette_iou']:.3f}")]
        for variant, (mesh, report) in variants.items():
            projected = _project_fixed(mesh, camera, transform)
            score = _score(target, projected)
            report["views"][name] = score
            rendered = _clean_render(mesh, camera, (AUDIT_SIZE, AUDIT_SIZE), transform)
            label = "ONE VIEW" if variant == "front-only" else "TWO VIEWS"
            row.append(_cell(rendered, f"{label} {score['silhouette_iou']:.3f}"))
        panels.append(np.hstack(row))

    preview = ROOT / "ring01_comparison.png"
    if not cv2.imwrite(str(preview), np.vstack(panels)):
        raise OSError(f"Could not save {preview}")
    _write_json(ROOT / "evaluation.json", {
        "object_id": OBJECT_ID,
        "fit_views": list(FIT_VIEWS),
        "additional_review_views": [view for view in REVIEW_VIEWS if view not in FIT_VIEWS],
        "camera_source": "fixed Ring01 orthographic hypotheses from reconstruct_phase3; uncalibrated",
        "angled_pose_diagnostic": diagnostic_pose,
        "mask_source": str(PHASE1_MANIFEST),
        "reference_cad_used": False,
        "visual_hull": results,
        "candidates": {variant: report for variant, (_, report) in variants.items()},
        "preview": str(preview),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate", "evaluate"))
    parser.add_argument("--variant", choices=VARIANTS, default="front-left")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "generate":
        generate([OBJECT_ID], "cuda", 8, 192, args.variant)
    else:
        evaluate()


if __name__ == "__main__":
    main()
