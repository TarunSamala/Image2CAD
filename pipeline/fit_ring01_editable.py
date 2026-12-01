"""Fit and edit the original Ring01 solitaire using its front and side photos."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import trimesh

from pipeline.benchmark_stl1_four_view_holdout import AUDIT_SIZE, MARGIN
from pipeline.build_phase3_3_1 import build_solitaire
from pipeline.phase3_objective import bbox, detail_regions, evaluate_regions
from pipeline.pilot_ring01_hunyuan import _diagnostic_camera, _reference_hull
from pipeline.pilot_stl1_hunyuan_relief_transfer import _project_fixed
from pipeline.prong_geometry import PRONG_IDS, default_claw_parameters
from pipeline.reconstruct_dataset_phase3 import _cell, _error_overlay, _read
from pipeline.reconstruct_phase3 import CAMERAS
from pipeline.refine_phase3_1 import _jewelry_transform
from pipeline.refine_phase3_3 import SEARCH, VIEW_WEIGHTS, VISIBILITY, defaults
from pipeline.refine_phase3_3_1 import _build_proxy
from pipeline.run_saraswati_blind_benchmark import _sha256, _write_json
from pipeline.validate_phase3_2 import _clean_render


OUTPUT = Path("data/ring01_editable_fit_v1")
MASK_ROOT = Path("data/ring01_phase2_refined/masks")
IMAGE_ROOT = Path("data/ring01_reference_images")
FIT_VIEWS = ("front", "side")
COMPONENTS = ("jewelry", "shank", "stone_amodal", "setting", "prongs")
FRAME = (MARGIN, MARGIN, AUDIT_SIZE - MARGIN - 1, AUDIT_SIZE - MARGIN - 1)
FIT_PARAMETERS = (
    "shank_radius", "shank_depth_radius", "stone_radius", "shoulder_control_x",
    "shoulder_radius", "lower_gallery_z", "gallery_gap", "stone_girdle_z",
    "stone_top_z", "prong_cap_radius",
)
TARGET_ANGLED_IOU = 0.70
RESIZE_FACTOR = 1.08


def _targets(views):
    """Normalize all part masks in the same image frame for each view."""
    result = {}
    for view in views:
        values = {part: _read(MASK_ROOT / part / f"ring01_{view}_{part}.png", cv2.IMREAD_GRAYSCALE)
                  for part in COMPONENTS}
        x0, y0, x1, y1 = bbox(values["jewelry"])
        scale = (FRAME[2] - FRAME[0]) / max(x1 - x0, y1 - y0, 1)
        center = (AUDIT_SIZE - 1) / 2
        warp = np.array([[scale, 0, center - scale * (x0 + x1) / 2],
                         [0, scale, center - scale * (y0 + y1) / 2]])
        result[view] = {part: cv2.warpAffine(value, warp, (AUDIT_SIZE, AUDIT_SIZE), flags=cv2.INTER_NEAREST)
                        for part, value in values.items()}
    return result


def _evaluate_views(meshes, targets, cameras):
    projections = {}
    for view in targets:
        camera = cameras[view]
        frame = _jewelry_transform(meshes["jewelry"], camera, FRAME)
        projections[view] = {part: _project_fixed(meshes[part], camera, frame).astype(np.uint8) * 255
                             for part in COMPONENTS}
    objective, metrics = evaluate_regions(targets, projections, detail_regions(targets), VISIBILITY, VIEW_WEIGHTS)
    return objective, metrics, projections


def fit(targets):
    if set(targets) != set(FIT_VIEWS):
        raise ValueError("Ring01 fit requires only the front and side views")
    start = {**defaults(), **default_claw_parameters()}
    p = start.copy()
    bounds = {**SEARCH, "prong_cap_radius": ((0.30, 0.65), 0.10)}
    best, _, _ = _evaluate_views(_build_proxy(p), targets, CAMERAS)
    initial_score = best
    evaluations = 1
    for step_scale in (1, 0.5):
        for key in FIT_PARAMETERS:
            (low, high), step = bounds[key]
            origin = p[key]
            for sign in (-1, 1):
                value = round(float(np.clip(origin + sign * step * step_scale, low, high)), 6)
                if value == p[key]:
                    continue
                trial = {**p, key: value}
                score, _, _ = _evaluate_views(_build_proxy(trial), targets, CAMERAS)
                evaluations += 1
                if score > best:
                    best, p = score, trial
    return start, p, {"initial_objective": initial_score, "fitted_objective": best, "evaluations": evaluations}


def _tessellate(shape):
    vertices, faces = shape.tessellate(0.035, 0.16)
    return trimesh.Trimesh(vertices=[v.toTuple() for v in vertices], faces=faces, process=False)


def _exact_meshes(built):
    parts = {name: _tessellate(shape) for name, shape in built["components"].items()}
    prongs = [parts[name] for name in PRONG_IDS.values()]
    return {
        # A projection of the individually tessellated source parts preserves
        # their exact union silhouette without bridging across fused CAD seams.
        "jewelry": trimesh.util.concatenate(list(parts.values())),
        "shank": parts["band"],
        "stone_amodal": parts["stone"],
        "setting": trimesh.util.concatenate([mesh for name, mesh in parts.items() if name not in ("band", "stone")]),
        "prongs": trimesh.util.concatenate(prongs),
    }


def _inspect(cq, built, directory):
    directory.mkdir(parents=True, exist_ok=True)
    metal, stone, hole = built["metal"].val(), built["stone"].val(), built["seat_cavity"]
    parts = built["components"]
    hashes = {}
    with TemporaryDirectory() as scratch:
        for component, shape in {**parts, "seat_cavity": hole}.items():
            path = Path(scratch) / f"{component}.brep"
            shape.exportBrep(str(path))
            hashes[component] = _sha256(path)

    assembly = cq.Assembly(name="Ring01")
    for name, shape in parts.items():
        color = cq.Color(0.73, 0.88, 0.97) if name == "stone" else cq.Color(0.78, 0.79, 0.82)
        assembly.add(shape, name=name, color=color)
    path = directory / "ring01_parts.step"
    assembly.save(str(path))
    solids = cq.importers.importStep(str(path)).solids().vals()
    overlap = metal.copy().intersect(stone.copy()).Volume()
    cavity_overlap = metal.copy().intersect(hole.copy()).Volume()
    return {
        "named_step": str(path),
        "component_hashes": hashes,
        "checks": {
            "independent_parts_valid": all(shape.isValid() and shape.Volume() > 0 for shape in parts.values()),
            "metal_one_valid_solid": len(metal.Solids()) == 1 and metal.isValid(),
            "stone_one_valid_solid": len(stone.Solids()) == 1 and stone.isValid(),
            "four_named_prongs": set(PRONG_IDS.values()) <= set(parts),
            "step_reload_preserves_valid_solids": len(solids) == len(parts) and all(shape.isValid() for shape in solids),
            "seat_cavity_open": cavity_overlap < 1e-6,
            "stone_metal_no_volume_interference": overlap < 1e-6,
        },
        "stone_metal_overlap_nominal_units_cubed": overlap,
        "cavity_metal_overlap_nominal_units_cubed": cavity_overlap,
        "cavity_volume_nominal_units_cubed": hole.Volume(),
    }


def _preview_mesh(meshes, camera):
    mesh = meshes["jewelry"]
    transform = _jewelry_transform(mesh, camera, FRAME)
    return _clean_render(mesh, camera, (AUDIT_SIZE, AUDIT_SIZE), transform)


def run(output):
    import cadquery as cq

    started = time.monotonic()
    fit_targets = _targets(FIT_VIEWS)
    nominal, parameters, search = fit(fit_targets)
    print(f"Source-only fit completed in {time.monotonic() - started:.1f}s", flush=True)
    _write_json(output / "parameters.json", {"source_views": list(FIT_VIEWS), "nominal": nominal, "fitted": parameters})

    fitted = build_solitaire(cq, parameters)
    replacement = {**parameters, "stone_radius": parameters["stone_radius"] * RESIZE_FACTOR}
    resized = build_solitaire(cq, replacement)
    _write_json(output / "resized" / "parameters.json", replacement)
    fitted_check = _inspect(cq, fitted, output / "fitted")
    resized_check = _inspect(cq, resized, output / "resized")
    before_hashes, after_hashes = fitted_check["component_hashes"], resized_check["component_hashes"]
    changed = sorted(name for name in before_hashes if before_hashes[name] != after_hashes[name])
    edit_checks = {
        "band_brep_unchanged": "band" not in changed,
        "stone_seat_cavity_and_four_prongs_changed": {"stone", "seat", "seat_cavity", *PRONG_IDS.values()} <= set(changed),
        "seat_cavity_grew": resized_check["cavity_volume_nominal_units_cubed"] > fitted_check["cavity_volume_nominal_units_cubed"],
    }
    print("Completed exact CAD generation and STEP reload", flush=True)

    meshes = _exact_meshes(fitted)
    edited_meshes = _exact_meshes(resized)
    review_targets = {**fit_targets, **_targets(("angled",))}
    _, before_scores, _ = _evaluate_views(_build_proxy(nominal), review_targets, CAMERAS)
    _, scores, projections = _evaluate_views(meshes, review_targets, CAMERAS)
    raw_hull_inputs = {view: _read(MASK_ROOT / "jewelry" / f"ring01_{view}_jewelry.png", cv2.IMREAD_GRAYSCALE) > 127
                       for view in FIT_VIEWS}
    diagnostic_camera, diagnostic_pose = _diagnostic_camera(_reference_hull(raw_hull_inputs),
                                                             review_targets["angled"]["jewelry"] > 0)
    _, diagnostic_scores, _ = _evaluate_views(meshes, {"angled": review_targets["angled"]}, {"angled": diagnostic_camera})

    rows = []
    for view in review_targets:
        pose = CAMERAS[view]
        score = scores[view]["silhouette_iou"]
        rows.append(np.hstack([
            _cell(_read(IMAGE_ROOT / f"ring01_{view}.png"), f"{view.upper()} REFERENCE"),
            _cell(_preview_mesh(meshes, pose), f"FITTED EXACT CAD {score:.3f}"),
            _cell(_error_overlay(review_targets[view]["jewelry"] > 0, projections[view]["jewelry"] > 0), "SILHOUETTE ERROR"),
            _cell(_preview_mesh(edited_meshes, pose), "STONE DIAMETER +8%"),
        ]))
    preview = output / "comparison.png"
    if not cv2.imwrite(str(preview), np.vstack(rows)):
        raise OSError(f"Could not write {preview}")
    image_pass = scores["angled"]["silhouette_iou"] >= TARGET_ANGLED_IOU
    _write_json(output / "report.json", {
        "object_id": "ring01",
        "scale": "nominal units; physical scale unverified",
        "search": search,
        "fit_views": list(FIT_VIEWS),
        "fit_input_hashes": {view: {
            "image_sha256": _sha256(IMAGE_ROOT / f"ring01_{view}.png"),
            "mask_sha256": {part: _sha256(MASK_ROOT / part / f"ring01_{view}_{part}.png") for part in COMPONENTS},
        } for view in FIT_VIEWS},
        "fixed_camera_assessment": {"nominal_proxy": before_scores, "fitted_exact": scores,
                                    "angled_iou_gate": TARGET_ANGLED_IOU, "passed": image_pass},
        "reference_informed_camera_diagnostic": {"pose": diagnostic_pose, "scores": diagnostic_scores["angled"]},
        "fitted": fitted_check,
        "resized": resized_check,
        "resize": {"stone_diameter_ratio": RESIZE_FACTOR, "changed_components": changed, "checks": edit_checks},
        "preview": str(preview),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
