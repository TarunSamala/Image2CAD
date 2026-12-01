"""Audit image-derived camera pose and visible gallery edges for Ring01."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

from pipeline.build_phase3_3_1 import build_solitaire
from pipeline.fit_ring01_editable import _exact_meshes, _tessellate
from pipeline.image_only_reflection_correction import largest_inner_opening
from pipeline.pilot_stl1_hunyuan_relief_transfer import _project_fixed
from pipeline.reconstruct_dataset_phase3 import _cell, _error_overlay, _read
from pipeline.reconstruct_phase3 import CameraHypothesis
from pipeline.refine_phase3_3 import _camera_with_azimuth
from pipeline.run_saraswati_blind_benchmark import _sha256, _write_json
from pipeline.train_dataset_phases import _binary_iou
from pipeline.validate_phase3_2 import _clean_render


OUTPUT = Path("data/ring01_aperture_pose_v1")
BASELINE = Path("data/ring01_editable_fit_v1/parameters.json")
REFERENCE = Path("data/ring01_reference_images")
MASKS = Path("data/ring01_phase2_refined/masks")
REFLECTION = Path("data/ring01_image_only/reflection_correction_v1/masks/jewelry/ring01_angled_jewelry.png")
CONTROL_POSES = ((34, 24, 28), (50, -18, -20), (65, 36, 37))
MAX_CONTROL_AXIS_ERROR = 6.0
MIN_CONTROL_IOU = 0.80
MAX_ANCHOR_SCALE_RESIDUAL = 0.15


def fit_aperture_pose(ellipse, head_center, inner_radius, *, band_profile=None):
    """Recover a weak-perspective pose from a circular opening and an up landmark."""
    center, axes, angle = ellipse
    wide, narrow = max(axes), min(axes)
    if inner_radius <= 0 or narrow <= 0:
        raise ValueError("The aperture has no usable radius")
    observed_ratio = narrow / wide
    if observed_ratio < 0.15 or observed_ratio > 0.96:
        raise ValueError("The aperture is too edge-on or too circular to orient reliably")
    facing, radius_major = observed_ratio, inner_radius
    if band_profile is not None:
        ratios, facings, radii = band_profile.T
        if not ratios[0] <= observed_ratio <= ratios[-1]:
            raise ValueError("The observed opening is outside the band's simulated range")
        facing = float(np.interp(observed_ratio, ratios, facings))
        radius_major = float(np.interp(observed_ratio, ratios, radii))
    theta = math.radians(angle + (90 if axes[1] > axes[0] else 0))
    basis = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    ellipse_map = basis @ np.diag([1.0, facing])
    offset = np.asarray(head_center, dtype=float) - center
    if np.linalg.norm(offset) < 1:
        raise ValueError("The up landmark is indistinguishable from the aperture center")
    unwarped = np.linalg.solve(ellipse_map, offset)
    vertical = unwarped / np.linalg.norm(unwarped)
    horizontal = np.array([vertical[1], -vertical[0]])
    # The planar columns describe world X and Z. Orthogonality completes the
    # Y column up to sign. The projected circle alone cannot choose a facing.
    planar = ellipse_map @ np.column_stack((horizontal, vertical))
    values, vectors = np.linalg.eigh(np.eye(2) - planar @ planar.T)
    normal = math.sqrt(max(0.0, values[-1])) * vectors[:, -1]
    cameras = []
    for x_sign in (-1, 1):
        for y_sign in (-1, 1):
            right, down = np.column_stack((x_sign * planar[:, 0], y_sign * normal, planar[:, 1]))
            direction = np.cross(right, down)
            if direction[2] > 0:
                cameras.append(CameraHypothesis("aperture", tuple(right), tuple(-down), tuple(direction),
                                                "weak_perspective_aperture", 0.0))
    if not cameras:
        raise ValueError("The aperture has no crown-facing pose")
    scale = wide / (2 * radius_major)
    cx, cy = center
    transform = scale, (0.0, 0.0), (cx, cy, cx, cy)
    return cameras, transform, {
        "center_px": list(center), "axes_px": list(axes), "minor_major_ratio": observed_ratio,
        "estimated_absolute_camera_y": facing,
        "nominal_px_per_unit": scale, "crown_facing_hypotheses": len(cameras),
        "apparent_head_height_nominal_units": float(np.linalg.norm(unwarped) / scale),
    }


def _pose_from_mask(mask, head_center, radius, *, band_profile=None):
    opening, contour = largest_inner_opening(mask.astype(np.uint8) * 255)
    ellipse = cv2.fitEllipse(contour)
    modeled = np.zeros_like(opening)
    cv2.ellipse(modeled, ellipse, 255, cv2.FILLED)
    cameras, transform, evidence = fit_aperture_pose(ellipse, head_center, radius, band_profile=band_profile)
    evidence["ellipse_opening_iou"] = _binary_iou(opening > 0, modeled > 0)
    return cameras, transform, evidence, ellipse


def _choose_symmetric_facing(cameras):
    # Resolve the sign for display using the project convention, without
    # ranking poses by their match to the photo.
    return max(cameras, key=lambda camera: camera.direction[1])


def _simulate_band_aperture(band):
    """Tabulate how the known band cross-section narrows its own opening."""
    scale = 16.0
    canvas = (384, 384)
    transform = scale, (0.0, 0.0), (191.5, 191.5, 191.5, 191.5)
    profile = []
    for facing in np.linspace(0.24, 0.96, 25):
        tilt = math.degrees(math.asin(facing))
        camera = _camera_with_azimuth(tilt, 0, 0)
        mask = _project_fixed(band, camera, transform, shape=canvas)
        _, contour = largest_inner_opening(mask.astype(np.uint8) * 255)
        _, axes, _ = cv2.fitEllipse(contour)
        profile.append((min(axes) / max(axes), facing, max(axes) / (2 * scale)))
    result = np.asarray(profile)
    if not np.all(np.diff(result[:, 0]) > 0):
        raise ValueError("The band's simulated opening is not invertible over the tested poses")
    return result


def _control(mesh, band, radius, head_z, angles, *, band_profile=None):
    known = _camera_with_azimuth(*angles)
    transform = (8.2, (0.0, 0.0), (127.5, 135.5, 127.5, 135.5))
    opening_image = _project_fixed(band, known, transform)
    head_center = np.array([127.5, 135.5]) + head_z * np.array([known.right[2], -known.up[2]]) * transform[0]
    cameras, estimated_frame, evidence, _ = _pose_from_mask(opening_image, head_center, radius, band_profile=band_profile)
    camera = _choose_symmetric_facing(cameras)
    # Ring01 is bilateral along X and Y in this fixture. An image of its
    # circular opening cannot distinguish these reflected directions.
    cosine = np.abs(camera.direction) @ np.abs(known.direction)
    axis_error = math.degrees(math.acos(float(np.clip(cosine, -1, 1))))
    target = _project_fixed(mesh, known, transform)
    projection = _project_fixed(mesh, camera, estimated_frame)
    agreement = _binary_iou(target, projection)
    return {**evidence, "known_tilt_roll_azimuth_deg": list(angles), "axis_error_deg_modulo_symmetry": axis_error,
            "unchanged_cad_iou": agreement, "passed": axis_error <= MAX_CONTROL_AXIS_ERROR and agreement >= MIN_CONTROL_IOU}


def gallery_edges(gray, stone):
    """Find central intensity bands without assigning their material or depth."""
    x, y, width, height = cv2.boundingRect(stone.astype(np.uint8))
    if width < 12 or height < 15:
        raise ValueError("The stone mask is too small for a gallery edge audit")
    center = x + width // 2
    margin = max(3, round(width * 0.17))
    row_min, row_max = y + round(height * 0.35), y + round(height * 0.89)
    band_profile = gray[row_min:row_max, center - margin:center + margin + 1].mean(axis=1)
    peaks, properties = find_peaks(-band_profile, distance=4, prominence=32)
    prioritized = sorted(zip(peaks + row_min, properties["prominences"]), key=lambda pair: pair[1], reverse=True)[:2]
    ordered = sorted((int(row), round(float(strength), 2)) for row, strength in prioritized)
    return {"candidate_dark_rows_y_px": [point[0] for point in ordered],
            "prominence_8bit_gray": [point[1] for point in ordered],
            "sample_x_px": [center - margin, center + margin], "stone_top_y_px": y, "stone_height_px": height}


def _real_gallery():
    marks, images = {}, []
    for view in ("side", "back"):
        image = _read(REFERENCE / f"ring01_{view}.png")
        mask = _read(MASKS / "stone_visible" / f"ring01_{view}_stone_visible.png", cv2.IMREAD_GRAYSCALE) > 127
        marks[view] = gallery_edges(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)
        x0, x1 = marks[view]["sample_x_px"]
        for row in marks[view]["candidate_dark_rows_y_px"]:
            cv2.line(image, (x0, row), (x1, row), (40, 190, 250), 1, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        images.append(_cell(image[max(0, y - 6):y+h+14, max(0, x - 20):x+w+20], f"{view.upper()} / CENTRAL DARK BANDS"))
    matched = all(len(item["candidate_dark_rows_y_px"]) == 2 for item in marks.values())
    if matched:
        gaps = [abs(a - b) for a, b in zip(marks["side"]["candidate_dark_rows_y_px"], marks["back"]["candidate_dark_rows_y_px"])]
        matched = max(gaps) <= 2
    return {"views": marks, "two_bands_within_2px_in_both_views": matched,
            "gallery_rail_identities_verified": False,
            "claw_attachment_depth_verified": False}, np.hstack(images)


def run(output):
    import cadquery as cq

    original_hash = _sha256(BASELINE)
    report = json.loads(BASELINE.read_text(encoding="utf-8"))
    p = report["fitted"]
    built = build_solitaire(cq, p)
    mesh = _exact_meshes(built)["jewelry"]
    band = _tessellate(built["components"]["band"])
    radius, head_z = p["hoop_radius"] - p["shank_radius"], p["stone_girdle_z"]
    band_profile = _simulate_band_aperture(band)
    circle_controls = [_control(mesh, band, radius, head_z, angles) for angles in CONTROL_POSES]
    controls = [_control(mesh, band, radius, head_z, angles, band_profile=band_profile) for angles in CONTROL_POSES]
    controls_pass = all(row["passed"] for row in controls)

    image = _read(REFERENCE / "ring01_angled.png")
    raw_mask_path = MASKS / "jewelry" / "ring01_angled_jewelry.png"
    raw = _read(raw_mask_path, cv2.IMREAD_GRAYSCALE) > 127
    anchor_mask_path = MASKS / "stone_visible" / "ring01_angled_stone_visible.png"
    stone = _read(anchor_mask_path, cv2.IMREAD_GRAYSCALE) > 127
    ys, xs = np.where(stone)
    if not len(xs):
        raise ValueError("The Ring01 angled image has no visible stone landmark")
    head_center = (float(xs.mean()), float(ys.mean()))
    real, panels = {}, []
    for kind, mask_path in (("raw", raw_mask_path), ("reflection_corrected", REFLECTION)):
        silhouette = _read(mask_path, cv2.IMREAD_GRAYSCALE) > 127
        cameras, frame, evidence, ellipse = _pose_from_mask(silhouette, head_center, radius, band_profile=band_profile)
        camera = _choose_symmetric_facing(cameras)
        projected = _project_fixed(mesh, camera, frame, shape=raw.shape)
        height_error = abs(evidence["apparent_head_height_nominal_units"] - head_z) / head_z
        real[kind] = {**evidence, "height_model_relative_error": height_error,
                      "camera_direction": list(camera.direction), "silhouette_sha256": _sha256(mask_path),
                      "same_raw_photo_mask_iou": _binary_iou(raw, projected)}
        annotated = image.copy()
        cv2.ellipse(annotated, ellipse, (40, 160, 235), 2, cv2.LINE_AA)
        cv2.drawMarker(annotated, tuple(round(x) for x in head_center), (45, 145, 220), cv2.MARKER_CROSS, 11, 2)
        label = "RAW APERTURE CUES" if kind == "raw" else "REFLECTION-CORRECTED CUES"
        panels.append(np.hstack([
            _cell(annotated, label),
            _cell(_clean_render(mesh, camera, raw.shape, frame), "CAD AT ESTIMATED POSE"),
            _cell(_error_overlay(raw, projected), f"REFERENCE MASK IoU {real[kind]['same_raw_photo_mask_iou']:.3f}"),
        ]))
    gallery, gallery_preview = _real_gallery()
    output.mkdir(parents=True, exist_ok=True)
    for name, panel in (("aperture_pose_comparison.png", np.vstack(panels)), ("gallery_edges.png", gallery_preview)):
        if not cv2.imwrite(str(output / name), panel):
            raise OSError(f"Could not save {output / name}")
    consistency = all(row["height_model_relative_error"] <= MAX_ANCHOR_SCALE_RESIDUAL for row in real.values())
    _write_json(output / "report.json", {
        "object": "ring01",
        "inputs": {"prior_parameters_sha256": original_hash, "angled_image_sha256": _sha256(REFERENCE / "ring01_angled.png"),
                   "stone_anchor_mask_sha256": _sha256(anchor_mask_path), "stone_anchor_center_px": list(head_center)},
        "method": "orthographic aperture pose with a CAD band cross-section correction and a stone centroid up direction",
        "ideal_circle_controls": circle_controls,
        "synthetic_controls": controls,
        "band_simulation_observed_ratio_camera_y_radius": band_profile.tolist(),
        "control_gate": {"max_axis_error_deg": MAX_CONTROL_AXIS_ERROR, "min_cad_reprojection_iou": MIN_CONTROL_IOU,
                         "passed": controls_pass},
        "real_ring01": real,
        "head_height_consistency": {"max_relative_error": MAX_ANCHOR_SCALE_RESIDUAL, "passed": consistency},
        "gallery_evidence": gallery,
        "original_geometry_retained": _sha256(BASELINE) == original_hash,
        "decision": "retain_editable_checkpoint_pending_verified_pose_and_gallery_labels",
        "calibration_limits": "Circular-band and orthographic assumptions. The angled image supplies pose cues; the reprojection is diagnostic, not independent geometry validation or metric calibration.",
    })
    print(f"Pose controls: {sum(item['passed'] for item in controls)}/{len(controls)}; "
          f"real height consistency: {consistency}; paired gallery bands: {gallery['two_bands_within_2px_in_both_views']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
