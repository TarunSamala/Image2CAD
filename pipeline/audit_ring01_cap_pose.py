"""Check whether visible Ring01 claw caps and the shank support the same camera."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.audit_ring01_aperture_pose import BASELINE, MASKS, REFERENCE, REFLECTION
from pipeline.build_phase3_3_1 import build_solitaire
from pipeline.fit_ring01_editable import _exact_meshes, _tessellate
from pipeline.image_only_reflection_correction import largest_inner_opening
from pipeline.prong_geometry import PRONG_ANGLES, claw_control
from pipeline.reconstruct_dataset_phase3 import _cell, _error_overlay, _read
from pipeline.run_saraswati_blind_benchmark import _sha256, _write_json
from pipeline.train_dataset_phases import _binary_iou


OUTPUT = Path("data/ring01_claw_correspondences_v1")
OBSERVATIONS = OUTPUT / "observations.json"
PROPOSALS = Path("data/phase4_prong_instances_v1/report.json")
FOCAL_WIDTH_RATIOS = (0.65, 0.85, 1.15, 1.5, 2.0, 3.0, 4.5)
MIN_APERTURE_IOU = 0.70
MAX_CAP_ERROR_PX = 3.0


def _camera_matrix(shape, focal):
    h, w = shape
    return np.array([[focal, 0.0, (w - 1) / 2], [0.0, focal, (h - 1) / 2], [0.0, 0.0, 1.0]])


def _project_points(points, camera, rotation, translation):
    pixels, _ = cv2.projectPoints(np.asarray(points, dtype=np.float64), rotation, translation, camera, None)
    return pixels[:, 0, :]


def _mesh_mask(mesh, shape, camera, rotation, translation):
    matrix, _ = cv2.Rodrigues(rotation)
    camera_vertices = mesh.vertices @ matrix.T + translation.ravel()
    if np.any(camera_vertices[:, 2] <= 0):
        return None
    pixels = (camera_vertices @ camera.T)[:, :2] / camera_vertices[:, 2, None]
    mask = np.zeros(shape, np.uint8)
    for face in np.rint(pixels).astype(np.int32)[mesh.faces]:
        cv2.fillConvexPoly(mask, face, 255)
    return mask


def _band_opening(mesh, shape, camera, rotation, translation):
    mask = _mesh_mask(mesh, shape, camera, rotation, translation)
    if mask is None:
        return None
    try:
        hole, _ = largest_inner_opening(mask)
    except ValueError:
        return None
    return hole > 0


def _cyclic_assignments():
    # The quartet is symmetric. Preserve the cyclic adjacency instead of
    # trusting that a quadrant label carries over from one view to another.
    indices = np.arange(4)
    for order in (indices, indices[::-1]):
        for shift in range(4):
            yield np.roll(order, shift)


def cap_cameras(points, observed, shape, focals, *, assignments=None):
    points = np.asarray(points, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    if points.shape != (4, 3) or observed.shape != (4, 2) or not np.isfinite(points).all() or not np.isfinite(observed).all():
        raise ValueError("Four finite planar cap correspondences are required")
    height = float(points[0, 2])
    if not np.allclose(points[:, 2], height):
        raise ValueError("The cap plane is required for this camera solver")
    offset = np.array([0.0, 0.0, height])
    plane = np.ascontiguousarray(points - offset)
    orders = tuple(_cyclic_assignments() if assignments is None else assignments)
    for focal in focals:
        camera = _camera_matrix(shape, focal)
        for order in orders:
            matched = np.ascontiguousarray(observed[order])
            ok, rotations, translations, _ = cv2.solvePnPGeneric(plane, matched, camera, None, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            for rotation, relative in zip(rotations, translations):
                matrix, _ = cv2.Rodrigues(rotation)
                translation = relative - (matrix @ offset)[:, None]
                position = -matrix.T @ translation.ravel()
                reprojection = _project_points(points, camera, rotation, translation)
                errors = np.linalg.norm(reprojection - matched, axis=1)
                if position[2] <= height or not np.isfinite(errors).all() or errors.max() > MAX_CAP_ERROR_PX:
                    continue
                yield {"focal_px": float(focal), "order": order.tolist(), "camera_center": position.tolist(),
                       "cap_rmse_px": float(np.sqrt(np.mean(errors**2))), "max_cap_error_px": float(errors.max()),
                       "projected_caps_px": reprojection.tolist(), "rotation_vector": rotation.ravel().tolist(),
                       "translation_vector": translation.ravel().tolist()}, camera, rotation, translation


def _audit_cameras(band, points, caps, shape, focals, raw, corrected, *, assignments=None):
    candidates = []
    for result, camera, rotation, translation in cap_cameras(points, caps, shape, focals, assignments=assignments):
        aperture = _band_opening(band, shape, camera, rotation, translation)
        raw_iou = _binary_iou(raw, aperture) if aperture is not None else 0.0
        corrected_iou = _binary_iou(corrected, aperture) if aperture is not None else 0.0
        scores = {"raw_aperture_iou": raw_iou, "corrected_aperture_iou": corrected_iou,
                  "minimum_aperture_iou": min(raw_iou, corrected_iou)}
        candidates.append(({**result, **scores}, aperture))
    # This is an optimistic compatibility bound over all cap-fitting cameras,
    # not an independent score for the best camera or a calibrated pose claim.
    return sorted(candidates, key=lambda row: row[0]["minimum_aperture_iou"], reverse=True)


def _synthetic(band, points):
    shape = (256, 256)
    f = 1.5 * shape[1]
    camera = _camera_matrix(shape, f)
    position = np.array([22.0, -30.0, 47.0])
    forward = (np.array([0.0, 0.0, 1.5]) - position)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    matrix = np.vstack([right, np.cross(forward, right), forward])
    rotation, _ = cv2.Rodrigues(matrix)
    translation = -(matrix @ position)[:, None]
    truth = _band_opening(band, shape, camera, rotation, translation)
    if truth is None:
        raise ValueError("The synthetic camera has no visible finger opening")
    caps = _project_points(points, camera, rotation, translation)
    candidates = _audit_cameras(band, points, caps, shape, [f], truth, truth, assignments=(np.arange(4),))
    if not candidates:
        raise ValueError("No pose recovered from the known synthetic landmarks")
    best = candidates[0][0]
    return {"known_focal_px": f, "known_camera_center": position.tolist(), "best": best,
            "passed": best["minimum_aperture_iou"] > 0.98 and best["cap_rmse_px"] < 0.05}


def _observations(path, nominal):
    report = json.loads(path.read_text(encoding="utf-8"))
    proposals = json.loads(PROPOSALS.read_text(encoding="utf-8"))["views"]
    front_top, deltas, views, panels = [], {}, {}, []
    for label, view in report["views"].items():
        path = REFERENCE / f"ring01_{label}.png"
        if _sha256(path) != view["sha256"]:
            raise ValueError(f"Source image has changed since the cap audit: {path}")
        image = _read(path)
        caps = np.array(view["cap_centers_xy_px"], dtype=float)
        entries = proposals[label]["component_observations"]
        machine = np.array([[entries[name]["center_px"][axis] for axis in ("x", "y")]
                            for name in ("prong_001", "prong_002", "prong_004", "prong_003")])
        machine_distances = np.linalg.norm(machine[:, None, :] - caps[None, :, :], axis=2)
        deltas[label] = machine_distances.min(axis=1).tolist()
        for manual, proposed in zip(caps, machine):
            cv2.circle(image, tuple(np.rint(manual).astype(int)), 4, (30, 160, 245), 1, cv2.LINE_AA)
            cv2.drawMarker(image, tuple(np.rint(proposed).astype(int)), (195, 85, 40), cv2.MARKER_CROSS, 7, 1)
        panels.append(_cell(image, f"{label.upper()} / CAP CENTERS"))
        views[label] = caps
        if label in ("front", "top"):
            mask = _read(MASKS / "jewelry" / f"ring01_{label}_jewelry.png", cv2.IMREAD_GRAYSCALE)
            _, _, span, _ = cv2.boundingRect(mask)
            width = ((caps[1] - caps[0])[0] + (caps[2] - caps[3])[0]) / 2
            height = ((caps[3] - caps[0])[1] + (caps[2] - caps[1])[1]) / 2
            front_top.append(np.array([width, height]) / (span - 1))
    mean_span = np.mean(front_top, axis=0)
    diameter = 2 * (nominal["hoop_radius"] + nominal["shank_radius"])
    return views, {"machine_center_distance_to_nearest_visible_cap_px": deltas,
                   "front_and_top_width_height_fraction_of_band_span": [p.tolist() for p in front_top],
                   "photo_derived_nominal_width_height": (mean_span * diameter).tolist(),
                   "manual_estimated_pixel_uncertainty": report["estimated_pixel_uncertainty"]}, np.hstack(panels)


def _exterior(mask):
    filled = np.zeros_like(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled > 0


def _check_exterior(mesh, raw, cutoff, head_region, candidate):
    camera = _camera_matrix(raw.shape, candidate["focal_px"])
    projected = _mesh_mask(mesh, raw.shape, camera,
                           np.array(candidate["rotation_vector"]), np.array(candidate["translation_vector"]))
    if projected is None:
        return None, None
    # Fill the opening before grading the lower exterior. The previously used
    # cap points and aperture pixels cannot contribute to this check.
    lower_iou = _binary_iou(_exterior(raw)[cutoff:], _exterior(projected)[cutoff:])
    x0, y0, x1, y1 = head_region
    head_iou = _binary_iou(raw[y0:y1, x0:x1] > 0, projected[y0:y1, x0:x1] > 0)
    return {"exterior_iou_below_claws": lower_iou, "head_window_iou_diagnostic": head_iou,
            "whole_unchanged_cad_iou_diagnostic": _binary_iou(raw > 0, projected > 0)}, projected


def run(output, observations):
    import cadquery as cq

    nominal = json.loads(BASELINE.read_text(encoding="utf-8"))["fitted"]
    actual = np.array([claw_control(nominal, angle).tip for angle in (135, 45, 315, 225)])
    if len(actual) != len(PRONG_ANGLES):
        raise ValueError("Ring01 must have exactly four claws")
    built = build_solitaire(cq, nominal)
    band = _tessellate(built["components"]["band"])
    mesh = _exact_meshes(built)["jewelry"]
    control = _synthetic(band, actual)
    caps, observations_audit, preview = _observations(observations, nominal)
    half_x, half_y = np.array(observations_audit["photo_derived_nominal_width_height"]) * 0.5
    inferred = actual.copy()
    inferred[:, :2] = np.sign(actual[:, :2]) * (half_x, half_y)
    raw_mask = _read(MASKS / "jewelry/ring01_angled_jewelry.png", cv2.IMREAD_GRAYSCALE)
    raw, _ = largest_inner_opening(raw_mask)
    corrected, _ = largest_inner_opening(_read(REFLECTION, cv2.IMREAD_GRAYSCALE))
    angles = caps["angled"]
    focals = [ratio * raw.shape[1] for ratio in FOCAL_WIDTH_RATIOS]
    lower_band_row = int(np.ceil(angles[:, 1].max())) + 10
    head_region = [max(0, int(angles[:, 0].min()) - 8), max(0, int(angles[:, 1].min()) - 8),
                   min(raw.shape[1], int(np.ceil(angles[:, 0].max())) + 9), lower_band_row]
    results, panels, exterior_panels = {}, [], []
    for label, source in (("current_cad_cap_positions", actual), ("front_top_derived_cap_spread", inferred)):
        candidates = _audit_cameras(band, source, angles, raw.shape, focals, raw > 0, corrected > 0)
        passing = [row for row, _ in candidates if row["minimum_aperture_iou"] >= MIN_APERTURE_IOU]
        exterior = []
        for candidate in passing:
            scores, projection = _check_exterior(mesh, raw_mask, lower_band_row, head_region, candidate)
            if scores is None:
                continue
            exterior.append({"focal_px": candidate["focal_px"], "order": candidate["order"], **scores})
            if len(exterior) == 1:
                overlay = _error_overlay(raw_mask > 0, projection > 0)
                cv2.line(overlay, (0, lower_band_row), (raw.shape[1] - 1, lower_band_row), (185, 110, 25), 1)
                label_short = "CURRENT CAPS" if label.startswith("current") else "PHOTO SPREAD"
                exterior_panels.append(_cell(overlay, f"{label_short} / CAD OVERLAY"))
        results[label] = {"cap_compatible_cameras": len(candidates), "jointly_compatible_cameras": len(passing),
                          "lower_exterior_checks_for_compatible_cameras": exterior,
                          "best_diagnostic": candidates[0][0] if candidates else None,
                          "cap_positions_nominal": source.tolist(), "candidates": [row for row, _ in candidates]}
        if candidates:
            best, aperture = candidates[0]
            panel = _error_overlay(corrected > 0, np.zeros_like(corrected, dtype=bool) if aperture is None else aperture)
            title = "CURRENT CLAW POSITIONS" if label.startswith("current") else "PHOTO-DERIVED SPREAD"
            panels.append(_cell(panel, f"{title} / {best['minimum_aperture_iou']:.3f}"))
    output.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output / "cap_annotations.png"), preview):
        raise OSError("Could not write the cap annotations")
    if panels and not cv2.imwrite(str(output / "aperture_check.png"), np.hstack(panels)):
        raise OSError("Could not write the aperture check")
    if exterior_panels:
        reference = _read(REFERENCE / "ring01_angled.png")
        cv2.line(reference, (0, lower_band_row), (raw.shape[1] - 1, lower_band_row), (185, 110, 25), 1)
        exterior_panels.insert(0, _cell(reference, "REFERENCE / LOWER EXTERIOR"))
        if not cv2.imwrite(str(output / "lower_band_check.png"), np.hstack(exterior_panels)):
            raise OSError("Could not write the lower band check")
    _write_json(output / "report.json", {
        "method": "perspective cameras from planar cap centers; check the independently reserved finger opening",
        "cad_parameters_sha256": _sha256(BASELINE), "observation_sha256": _sha256(observations),
        "synthetic_control": control, "observations": observations_audit, "results": results,
        "exterior_check": {"first_row_px": lower_band_row, "aperture_filled_before_scoring": True,
                           "used_to_select_camera": False, "geometry_rendered": "unchanged fitted CAD",
                           "head_diagnostic_window_xyxy": head_region},
        "thresholds": {"max_cap_error_px": MAX_CAP_ERROR_PX, "min_both_opening_iou": MIN_APERTURE_IOU,
                       "focal_to_image_width_ratios": list(FOCAL_WIDTH_RATIOS)},
        "assumptions": "Principal point at crop center, zero distortion, front/top approximate face projections, and four coplanar claw caps. Focal sweep is finite; the best diagnostic opening score is an upper bound for that tested set.",
        "policy": "No CAD edit or camera calibration claim from this audit.",
    })
    print("Synthetic control:", control["passed"], "; compatible real cameras:",
          {key: row["jointly_compatible_cameras"] for key, row in results.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--observations", type=Path, default=OBSERVATIONS)
    options = parser.parse_args()
    run(options.output, options.observations)


if __name__ == "__main__":
    main()
