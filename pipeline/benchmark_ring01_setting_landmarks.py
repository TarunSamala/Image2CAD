"""Test setting-parameter recovery with known cameras and labelled landmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

from pipeline.build_phase3_3_1 import build_solitaire
from pipeline.fit_ring01_editable import (
    TARGET_ANGLED_IOU, _evaluate_views, _exact_meshes, _preview_mesh, _targets,
)
from pipeline.pilot_stl1_hunyuan_relief_transfer import _project_fixed
from pipeline.prong_geometry import PRONG_ANGLES, claw_control, cubic_points
from pipeline.reconstruct_dataset_phase3 import _cell, _error_overlay, _read
from pipeline.reconstruct_phase3 import CAMERAS
from pipeline.refine_phase3_3 import _camera_with_azimuth
from pipeline.run_saraswati_blind_benchmark import _sha256, _write_json
from pipeline.train_dataset_phases import _binary_iou
from pipeline.validate_phase3_2 import _clean_render


OUTPUT = Path("data/ring01_setting_landmarks_v1")
BASELINE = Path("data/ring01_editable_fit_v1/parameters.json")
REAL_AUDIT = BASELINE.with_name("report.json")
PRONG_EVIDENCE = Path("data/phase4_prong_instances_v1/report.json")
SOURCE_FIT_CAMERAS = {name: CAMERAS[name] for name in ("front", "side")}
RENDER_FRAME = (8.2, (0.0, 1.8), (12, 12, 243, 243))
CHANGES = {
    "stone_radius": 0.09,
    "lower_gallery_z": 0.05,
    "gallery_gap": 0.17,
    "prong_tip_inset": -0.16,
    "prong_tip_z": 0.10,
    "prong_c1_extra": 0.16,
    "prong_c2_inset": 0.12,
}
PARAMETER_TOLERANCE = 0.12
MIN_SYNTHETIC_IOU = 0.90


def _landmarks(parameters):
    p = parameters
    radius, girdle_z = p["stone_radius"], p["stone_girdle_z"]
    lower_z = p["lower_gallery_z"]
    front = {"girdle_left": (-radius, 0, girdle_z), "girdle_right": (radius, 0, girdle_z)}
    side = {
        "lower_rail_center": (0, 0, lower_z + p["lower_gallery_height"] / 2),
        "upper_rail_center": (0, 0, lower_z + p["gallery_gap"] + p["upper_gallery_height"] / 2),
    }
    for angle in PRONG_ANGLES:
        claw = claw_control(p, angle)
        front[f"{claw.prong_id}_tip"] = claw.tip
        if angle in (45, 135):
            points, _ = cubic_points(claw, count=4)
            side[f"{claw.prong_id}_tip"] = claw.tip
            side[f"{claw.prong_id}_stem_lower"] = points[1]
            side[f"{claw.prong_id}_stem_upper"] = points[2]
    return {"front": front, "side": side}


def _pixels(parameters):
    pixels = {}
    scale, center, frame = RENDER_FRAME
    origin = np.array([(frame[0] + frame[2]) / 2, (frame[1] + frame[3]) / 2])
    for view, points in _landmarks(parameters).items():
        camera = SOURCE_FIT_CAMERAS[view]
        axes = np.array([camera.right, camera.up])
        pixels[view] = {
            name: origin + (axes @ np.asarray(point) - center) * (scale, -scale)
            for name, point in points.items()
        }
    return pixels


def recover(parameters, observations):
    if set(observations) != set(SOURCE_FIT_CAMERAS):
        raise ValueError("The setting solver accepts front and side landmarks only")
    keys = tuple(CHANGES)
    start = np.array([parameters[key] for key in keys])

    def residual(values):
        projected = _pixels({**parameters, **dict(zip(keys, values))})
        return np.concatenate([
            projected[view][name] - point
            for view, points in observations.items() for name, point in points.items()
        ])

    # Check whether the supplied landmarks constrain every fitted parameter
    # before allocating a new CAD assembly. The camera frames stay fixed.
    base = residual(start)
    step = 1e-5
    jacobian = np.column_stack([(residual(start + column * step) - base) / step for column in np.eye(len(keys))])
    rank = int(np.linalg.matrix_rank(jacobian, tol=1e-6))
    if rank < len(keys):
        return None, {"rank": rank, "parameters": len(keys), "reason": "insufficient_independent_landmarks"}
    solution = least_squares(residual, start, bounds=(start - 0.55, start + 0.55), x_scale="jac")
    if not solution.success:
        raise RuntimeError(solution.message)
    return {**parameters, **dict(zip(keys, solution.x.tolist()))}, {
        "rank": rank, "parameters": len(keys), "pixel_rmse": float(np.sqrt(np.mean(solution.fun**2))),
        "residual_evaluations": int(solution.nfev),
    }


def _cad(cq, parameters):
    result = build_solitaire(cq, parameters)
    metal, stone = result["metal"].val(), result["stone"].val()
    if len(metal.Solids()) != 1 or not metal.isValid() or not stone.isValid():
        raise ValueError("Setting experiment did not build valid exact solids")
    return _exact_meshes(result)["jewelry"]


def _real_evidence():
    prongs = json.loads(PRONG_EVIDENCE.read_text(encoding="utf-8"))["views"]
    front = prongs["front"]["component_observations"]
    side = prongs["side"]["component_observations"]
    images = {view: _read(Path("data/ring01_reference_images") / f"ring01_{view}.png") for view in ("front", "side")}
    for entry in front.values():
        center = tuple(round(entry["center_px"][axis]) for axis in ("x", "y"))
        cv2.drawMarker(images["front"], center, (35, 125, 227), cv2.MARKER_CROSS, 9, 1)
    groups = {entry["overlap_group_id"]: entry for entry in side.values()}
    coordinates = {}
    for name, entry in groups.items():
        box = entry["bbox_px"]
        x, y = box["x"], box["y"]
        cv2.rectangle(images["side"], (x, y), (x + box["width"] - 1, y + box["height"] - 1), (200, 115, 25), 1)
        mask_path = Path(entry["visible_mask"])
        if _sha256(mask_path) != entry["sha256"]:
            raise ValueError(f"Ring01 overlap mask changed: {mask_path}")
        rows, cols = np.where(_read(mask_path, cv2.IMREAD_GRAYSCALE) > 127)
        # Measure each whole overlap group at both ends of its projection.
        relative_y = (rows - y) / max(1, box["height"] - 1)
        upper = relative_y <= 0.25
        lower = relative_y >= 0.75
        points = [tuple(round(float(np.median(axis[select]))) for axis in (cols, rows)) for select in (upper, lower)]
        coordinates[name] = points
        cv2.line(images["side"], *points, (45, 175, 245), 1, cv2.LINE_AA)
        for point in points:
            cv2.circle(images["side"], point, 2, (45, 175, 245), -1)
    left, right = coordinates["left_projection_group"], coordinates["right_projection_group"]
    upper_width, lower_width = [aft[0] - fore[0] for fore, aft in zip(left, right)]
    if not 0 < lower_width < upper_width:
        raise ValueError("The measured side groups do not support a tapered lower basket")
    preview = np.hstack([_cell(images["front"], "FRONT / FOUR CLAW PROPOSALS"),
                         _cell(images["side"], "SIDE / TWO OVERLAPPING GROUPS")])
    return {
        "front_tip_proposals": len(front),
        "side_overlap_groups": len(groups),
        "side_group_centers_upper_then_lower_px": coordinates,
        "side_group_upper_separation_px": upper_width,
        "side_group_lower_separation_px": lower_width,
        "side_group_lower_to_upper_ratio": lower_width / upper_width,
        "individual_side_stem_landmarks": False,
        "separately_labelled_gallery_rails": False,
        "metric_camera_calibration": False,
        "decision": "blocked_for_landmark_fit",
        "retained_angled_iou": json.loads(REAL_AUDIT.read_text(encoding="utf-8"))["fixed_camera_assessment"]["fitted_exact"]["angled"]["silhouette_iou"],
    }, preview


def _test_basket_taper(cq, start, real, output):
    """Test the measured taper once while keeping the stone and shank fixed."""
    ratio = real["side_group_lower_to_upper_ratio"]
    radius = start["stone_radius"]
    tip_radius = radius - start["prong_tip_inset"]
    root_radius = ratio * tip_radius
    shoulder_radius = math.hypot(start["shoulder_end_x"], start["shoulder_end_y"])
    shoulder_scale = (root_radius + 0.12) / shoulder_radius
    proposed = {
        **start,
        "prong_base_extra": root_radius - radius,
        "prong_c1_extra": (2 * root_radius + tip_radius) / 3 - radius,
        "strut_base_extra": root_radius - radius,
        "lower_outer_extra": root_radius + 0.27 - radius,
        "lower_inner_inset": radius - max(0.6, root_radius - 0.27),
        "shoulder_end_x": start["shoulder_end_x"] * shoulder_scale,
        "shoulder_end_y": start["shoulder_end_y"] * shoulder_scale,
    }
    summary = {"proposal": "narrow lower basket and move its attachment points together",
               "source_width_ratio": ratio,
               "changed_parameters": {key: value for key, value in proposed.items() if value != start[key]}}
    try:
        built = build_solitaire(cq, proposed)
    except ValueError as error:
        return {**summary, "decision": "rejected_cad_fusion", "reason": str(error)}
    metal, stone, cavity = built["metal"].val(), built["stone"].val(), built["seat_cavity"]
    structural = {
        "metal_valid_single_solid": metal.isValid() and len(metal.Solids()) == 1,
        "named_parts_valid": all(shape.isValid() for shape in built["components"].values()),
        "separate_stone_without_overlap": stone.isValid() and metal.copy().intersect(stone.copy()).Volume() < 1e-6,
        "cavity_open": metal.copy().intersect(cavity.copy()).Volume() < 1e-6,
    }
    meshes = _exact_meshes(built)
    targets = _targets(("front", "side", "angled"))
    _, scores, projections = _evaluate_views(meshes, targets, CAMERAS)
    baseline = json.loads(REAL_AUDIT.read_text(encoding="utf-8"))["fixed_camera_assessment"]["fitted_exact"]
    before = real["retained_angled_iou"]
    after = scores["angled"]["silhouette_iou"]
    passes = all(structural.values()) and after >= TARGET_ANGLED_IOU
    rows = []
    for view in ("side", "angled"):
        score = scores[view]["silhouette_iou"]
        source = _read(Path("data/ring01_reference_images") / f"ring01_{view}.png")
        rows.append(np.hstack([
            _cell(source, f"{view.upper()} REFERENCE"),
            _cell(_preview_mesh(meshes, CAMERAS[view]), f"TAPERED BASKET / IoU {score:.3f}"),
            _cell(_error_overlay(targets[view]["jewelry"] > 0, projections[view]["jewelry"] > 0), "SILHOUETTE ERROR"),
        ]))
    preview = output / "tapered_basket_comparison.png"
    if not cv2.imwrite(str(preview), np.vstack(rows)):
        raise OSError(f"Could not save {preview}")
    return {**summary, "decision": "eligible_for_resize_retest" if passes else "retain_existing_fit",
            "structural_checks": structural, "before_angled_iou": before, "after_angled_iou": after,
            "side_head_iou_before": baseline["side"]["detail_region_iou"],
            "side_head_iou_after": scores["side"]["detail_region_iou"],
            "preview": str(preview)}


def run(output):
    import cadquery as cq

    started = time.monotonic()
    start = json.loads(BASELINE.read_text(encoding="utf-8"))["fitted"]
    truth = {**start, **{key: start[key] + change for key, change in CHANGES.items()}}
    points = _pixels(truth)
    noise = np.random.default_rng(1202)
    observations = {view: {name: point + noise.uniform(-0.25, 0.25, 2) for name, point in landmarks.items()}
                    for view, landmarks in points.items()}
    fitted, fit = recover(start, observations)
    if fitted is None:
        raise ValueError("The labelled synthetic fixture is underconstrained")
    _, merged = recover(start, {"front": observations["front"], "side": {}})
    known_angle = _camera_with_azimuth(34, 24, 28)
    truth_mesh, fitted_mesh = _cad(cq, truth), _cad(cq, fitted)
    target = _project_fixed(truth_mesh, known_angle, RENDER_FRAME)
    recovered = _project_fixed(fitted_mesh, known_angle, RENDER_FRAME)
    wrong_pose = _project_fixed(truth_mesh, CAMERAS["angled"], RENDER_FRAME)
    iou, mismatched_camera_iou = _binary_iou(target, recovered), _binary_iou(target, wrong_pose)
    errors = {key: abs(fitted[key] - truth[key]) for key in CHANGES}
    real, real_preview = _real_evidence()
    synthetic_preview = np.hstack([
        _cell(_clean_render(truth_mesh, known_angle, target.shape, RENDER_FRAME), "KNOWN CAD / UNUSED ANGLE"),
        _cell(_clean_render(fitted_mesh, known_angle, target.shape, RENDER_FRAME), f"RECOVERED CAD / IoU {iou:.3f}"),
        _cell(_error_overlay(target, wrong_pose), f"SAME TRUTH, WRONG CAMERA / {mismatched_camera_iou:.3f}"),
    ])
    output.mkdir(parents=True, exist_ok=True)
    for name, image in (("synthetic_comparison.png", synthetic_preview), ("ring01_observations.png", real_preview)):
        if not cv2.imwrite(str(output / name), image):
            raise OSError(f"Could not save {output / name}")
    _write_json(output / "report.json", {
        "scope": "synthetic recovery from labelled image landmarks followed by a real image evidence audit",
        "baseline_parameters_sha256": _sha256(BASELINE),
        "source_views": list(SOURCE_FIT_CAMERAS),
        "label_noise_bound_px": 0.25,
        "synthetic_held_out_camera": {"tilt_deg": 34, "roll_deg": 24, "azimuth_deg": 28},
        "recovery": fit,
        "parameters": {key: {"initial": start[key], "target": truth[key], "recovered": fitted[key], "absolute_error": errors[key]}
                       for key in CHANGES},
        "synthetic_angled_iou": iou,
        "unchanged_truth_under_legacy_camera_iou": mismatched_camera_iou,
        "synthetic_gate": {"min_iou": MIN_SYNTHETIC_IOU, "max_parameter_error": PARAMETER_TOLERANCE,
                           "passed": iou >= MIN_SYNTHETIC_IOU and max(errors.values()) <= PARAMETER_TOLERANCE},
        "synthetic_front_landmarks_only": merged,
        "real_ring01": real,
        "real_basket_taper_trial": _test_basket_taper(cq, start, real, output),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    })
    print(f"Synthetic recovery: rank {fit['rank']}/{fit['parameters']}, angled IoU {iou:.4f}; "
          f"unchanged CAD under the legacy camera: {mismatched_camera_iou:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
