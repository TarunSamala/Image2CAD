"""Rebuild a local front surface inside the four-view hull using donor depth."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from skimage.measure import marching_cubes
import trimesh

from pipeline.benchmark_stl1_four_view_holdout import (
    AUDIT_SIZE, MARGIN, OUTPUT as HULL_ROOT, VIEWS, _load_upright, _normalize_mask, _score,
)
from pipeline.pilot_stl1_hunyuan import OBJECTS, OUTPUT as HUNYUAN_ROOT
from pipeline.pilot_stl1_hunyuan_relief_transfer import (
    FRAME, FRONT_AXIS_FRACTION, _compare_head_surfaces, _front_depth, _masked_blur, _project_fixed,
)
from pipeline.reconstruct_dataset_phase3 import _cell, _error_overlay, _fit_volume, _manifest, _mesh_from_volume, _read
from pipeline.refine_phase3_1 import _jewelry_transform
from pipeline.run_saraswati_blind_benchmark import _foreground_mask, _load_mesh, _sha256, _write_json
from pipeline.screen_stl1_generated_rings import (
    MAXIMUM_OPEN_FRACTION_LOSS, MAXIMUM_TOP_IOU_LOSS, MINIMUM_OPEN_FRACTION,
    MINIMUM_TOP_IOU, _candidate, _screen,
)
from pipeline.train_dataset_phases import _binary_iou
from pipeline.validate_phase3_2 import _basis_camera, _clean_render


OUTPUT = Path("dataset/phase_runs/v1/stl1_hunyuan_front_patch_v1")
ALIGNED_OUTPUT = Path("dataset/phase_runs/v1/stl1_hunyuan_head_alignment_v1")
MAX_CUT_FRACTION = 0.12
MINIMUM_AXIS_OVERLAP = 0.98
MINIMUM_OPENING_RETAINED = 0.99
STRENGTHS = (1.0, 0.65, 0.35, 0.15)
AXES = {"front": (0, -1, 0), "top": (0, 0, 1), "left": (-1, 0, 0), "right": (1, 0, 0)}
ALIGNMENT_SCALES = (0.94, 1.0, 1.06)
ALIGNMENT_SHIFTS = (-6, -3, 0, 3, 6)
MINIMUM_ALIGNMENT_GAIN = 0.005
MAXIMUM_VIEW_LOSS = 0.02


def _local_head_alignment(donor, volume, image_grids, voxel_scale):
    """Refit the donor in the shared grid using the front and side head outlines."""
    size = volume.shape[0]
    occupied_y = np.flatnonzero(volume.any(axis=(0, 2)))
    start = int(np.ceil(occupied_y[-1] - FRONT_AXIS_FRACTION * (occupied_y[-1] - occupied_y[0])))
    center = np.array([(size - 1) / 2, occupied_y[-1], (size - 1) / 2])
    grid = np.asarray(donor.vertices) * [1, -1, -1] / voxel_scale + (size - 1) / 2

    def raster(points):
        mask = np.zeros((size, size), dtype=np.uint8)
        polygons = np.rint(points[donor.faces]).astype(np.int32)
        for polygon in polygons:
            cv2.fillConvexPoly(mask, polygon, 1)
        return mask

    front_source = raster(grid[:, [0, 2]])
    side_source = raster(grid[:, [1, 2]])
    front_target = image_grids["front"] & volume[:, start:, :].any(axis=1)
    # Both side observations refer to the same volume after mirroring the right view.
    left_target = image_grids["lsv"][:, start:]
    right_target = np.fliplr(image_grids["rsv"])[:, start:]

    def warp(image, scale, tx, tz, anchor):
        transform = np.array([
            [scale, 0, tx + (1 - scale) * anchor],
            [0, scale, tz + (1 - scale) * center[2]],
        ])
        return cv2.warpAffine(image, transform, (size, size), flags=cv2.INTER_NEAREST) > 0

    def score(front, side):
        return {"front": _binary_iou(front_target, front),
                "left": _binary_iou(left_target, side[:, start:]),
                "right": _binary_iou(right_target, side[:, start:])}

    def objective(values):
        return 0.5 * values["front"] + 0.25 * (values["left"] + values["right"])

    before = score(front_source > 0, side_source > 0)
    best = object_score = objective(before)
    selected = (1.0, 0, 0, 0)
    tested = 0
    for scale in ALIGNMENT_SCALES:
        front_masks = {(x, z): warp(front_source, scale, x, z, center[0])
                       for x, z in product(ALIGNMENT_SHIFTS, repeat=2)}
        side_masks = {(y, z): warp(side_source, scale, y, z, center[1])
                      for y, z in product(ALIGNMENT_SHIFTS, repeat=2)}
        for x, y, z in product(ALIGNMENT_SHIFTS, repeat=3):
            tested += 1
            values = score(front_masks[x, z], side_masks[y, z])
            if any(values[view] < before[view] - MAXIMUM_VIEW_LOSS for view in before):
                continue
            value = objective(values)
            if value > best:
                selected, best = (scale, x, y, z), value
    scale, x, y, z = selected
    applied = False
    after = before
    # Confirm the raster search with actual triangle projections before moving the donor.
    if best - object_score >= MINIMUM_ALIGNMENT_GAIN:
        transformed = (grid - center) * scale + center + [x, y, z]
        rerendered = score(raster(transformed[:, [0, 2]]) > 0, raster(transformed[:, [1, 2]]) > 0)
        if (objective(rerendered) - object_score >= MINIMUM_ALIGNMENT_GAIN
                and all(rerendered[view] >= before[view] - MAXIMUM_VIEW_LOSS for view in before)):
            donor = donor.copy()
            donor.vertices = (transformed - (size - 1) / 2) * [1, -1, -1] * voxel_scale
            after, applied = rerendered, True
    return donor, {
        "method": "bounded shared-grid transform fit against three source head silhouettes",
        "candidates_scored": tested, "tested_scale": scale, "tested_translation_grid_xyz": [x, y, z],
        "applied": applied, "before_iou": before, "after_iou": after,
        "before_objective": object_score, "after_objective": objective(after),
        "minimum_objective_gain": MINIMUM_ALIGNMENT_GAIN, "maximum_per_view_loss": MAXIMUM_VIEW_LOSS,
    }


def _patch_depth(volume, donor, base, voxel_scale):
    """Estimate tapered inward cuts in the frontmost occupied run of each ray."""
    size = volume.shape[0]
    offset = (size - 1) / 2
    y = np.arange(size)[None, :, None]
    outer = np.where(volume, y, -1).max(axis=1)
    last_gap = np.where(~volume & (y < outer[:, None, :]), y, -1).max(axis=1)
    thickness = outer - last_gap
    z, x = np.indices(outer.shape)
    front = -(outer + 0.5 - offset) * voxel_scale
    image_center = (base.bounds[0] + base.bounds[1]) / 2
    pixels_per_unit = (AUDIT_SIZE - 2 * MARGIN - 1) / float(base.extents[[0, 2]].max())

    def pixels(points):
        return (points[:, [0, 2]] - image_center[[0, 2]]) * [pixels_per_unit, -pixels_per_unit] + (AUDIT_SIZE - 1) / 2

    donor_depth, donor_valid = _front_depth(donor, pixels, seed=4054)
    points = np.column_stack([x.ravel() - offset, np.zeros(x.size), offset - z.ravel()]) * voxel_scale
    px, py = pixels(points).T
    coordinates = [py.reshape(x.shape), px.reshape(x.shape)]
    donor_y = map_coordinates(donor_depth, coordinates, order=1, mode="nearest")
    support = map_coordinates(donor_valid.astype(float), coordinates, order=1, mode="constant") > 0.75
    region = support & (thickness >= 4)
    region &= front <= base.bounds[0, 1] + FRONT_AXIS_FRACTION * base.extents[1]
    region &= np.abs(donor_y - front) <= 0.20 * base.extents.max()
    inside_distance = distance_transform_edt(region)
    rim = region & (inside_distance >= 2) & (inside_distance <= 6)
    if not rim.any():
        return outer, np.zeros_like(front), {"rim_samples": 0, "supported_rays": int(region.sum())}
    # Use the transition rim for depth alignment and retain donor relief within it.
    bias = float(np.median((donor_y - front)[rim]))
    smooth_donor = _masked_blur(donor_y, region, sigma=0.9)
    retreat = np.maximum(0, (smooth_donor - bias - front) / voxel_scale)
    max_cut = np.minimum(thickness - 3.0, MAX_CUT_FRACTION * base.extents.max() / voxel_scale)
    taper = np.clip((inside_distance - 2) / 5, 0, 1)
    cut = np.where(region, np.minimum(retreat, max_cut) * taper, 0)
    return outer, cut, {"rim_samples": int(rim.sum()), "supported_rays": int(region.sum()), "depth_bias_display_units": bias}


def _carved_mesh(volume, outer, cut, voxel_scale):
    y = np.arange(volume.shape[1], dtype=np.float32)[None, :, None]
    limit = outer.astype(np.float32) + 0.5 - cut.astype(np.float32)
    source_field = np.where(volume, np.float32(0.5), np.float32(-0.5))
    # Limit the cut to the front of the last occupied run. The thickness cap
    # keeps the cut plane above every earlier occupied run on the same ray.
    field = np.where(cut[:, None, :] > 0, np.minimum(source_field, limit[:, None, :] - y), source_field)
    vertices, faces, _, _ = marching_cubes(np.pad(field, 1, constant_values=-0.5), level=0)
    vertices = (vertices[:, [2, 1, 0]] - (np.asarray(volume.shape)[[2, 1, 0]] + 1) / 2) * voxel_scale
    mesh = trimesh.Trimesh(vertices=vertices * [1, -1, -1], faces=faces, process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _pick_patch(base, volume, outer, cut, voxel_scale):
    cameras = {key: _basis_camera(key, direction) for key, direction in AXES.items()}
    frames = {key: _jewelry_transform(base, camera, FRAME) for key, camera in cameras.items()}
    baseline = {key: _project_fixed(base, camera, frames[key]) for key, camera in cameras.items()}
    trials = []
    for strength in STRENGTHS:
        candidate = _carved_mesh(volume, outer, cut * strength, voxel_scale)
        axes = {}
        for key, camera in cameras.items():
            projection = _project_fixed(candidate, camera, frames[key])
            axes[key] = {
                "overlap_with_hull": _binary_iou(baseline[key], projection),
                "openings": _score(baseline[key], projection)["enclosed_openings_largest_first"],
            }
        topology = {
            "closed_volume": bool(candidate.is_volume),
            "connected_bodies": int(candidate.body_count),
            "euler": int(candidate.euler_number),
        }
        guard = (bool(np.any(cut * strength > 0.25)) and topology["closed_volume"]
                 and topology["connected_bodies"] == base.body_count == 1
                 and topology["euler"] == base.euler_number
                 and all(view["overlap_with_hull"] >= MINIMUM_AXIS_OVERLAP
                         and all(opening["projected_empty_fraction"] >= MINIMUM_OPENING_RETAINED
                                 for opening in view["openings"]) for view in axes.values()))
        trials.append({"strength": strength, "passed": guard, "axes": axes, "topology": topology,
                       "maximum_cut_display_units": float(cut.max() * strength * voxel_scale),
                       "rays_cut_over_quarter_voxel": int(np.count_nonzero(cut * strength > 0.25))})
        if guard:
            return candidate, trials
    return base, trials


def run(local_alignment=False):
    destination = ALIGNED_OUTPUT if local_alignment else OUTPUT
    archive = json.loads((HULL_ROOT / "report.json").read_text(encoding="utf-8"))
    rows = {row["object_id"]: row for row in archive["objects"]}
    prepared = {row["object_id"]: row for row in _manifest(Path("dataset/prepared_v1"))}
    a, e = np.deg2rad([archive["camera"]["azimuth"], archive["camera"]["elevation"]])
    camera = _basis_camera("stl1_iso", (np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)))
    front_camera = _basis_camera("front", AXES["front"])
    results = []
    for object_id in OBJECTS:
        row = rows[object_id]
        parent = Path(row["mesh"])
        record = json.loads(Path(row["generation_record"]).read_text(encoding="utf-8"))
        if _sha256(parent) != record["proposal"]["sha256"]:
            raise ValueError(f"Baseline mesh changed for {object_id}")
        masks = {}
        for view in VIEWS:
            source = record["source_images"][view]
            path = Path(source["path"])
            if _sha256(path) != source["sha256"]:
                raise ValueError(f"Baseline image changed for {object_id}/{view}")
            masks[view] = _foreground_mask(path)[0]
        volume, _, fit, grids = _fit_volume(masks, record["resolution"])
        if fit["selected_projection_iou"] != record["fit"]["selected_projection_iou"]:
            raise ValueError(f"Hull reproduction differs for {object_id}")
        grid_hull = _mesh_from_volume(volume, nominal_size_mm=50.0)
        base = _load_upright(parent)
        grid_hull.vertices *= [1, -1, -1]
        if (grid_hull.vertices.shape != base.vertices.shape
                or not np.allclose(grid_hull.vertices, base.vertices, atol=1e-6)
                or not np.array_equal(grid_hull.faces, base.faces)):
            raise ValueError(f"Hull mesh does not match frozen export for {object_id}")
        indices = np.argwhere(volume)
        voxel_scale = 50.0 / (np.ptp(indices, axis=0).max() + 1)
        donor, donor_hash = _candidate(HUNYUAN_ROOT / object_id, "hunyuan", base, parent)
        alignment = None
        if local_alignment:
            donor, alignment = _local_head_alignment(donor, volume, grids, voxel_scale)
        outer, cut, support = _patch_depth(volume, donor, base, voxel_scale)
        candidate, trials = _pick_patch(base, volume, outer, cut, voxel_scale)
        output = destination / object_id
        output.mkdir(parents=True, exist_ok=True)
        export = output / "front_patch_candidate.obj"
        original_frame = candidate.copy()
        original_frame.vertices *= [1, -1, -1]
        original_frame.export(export)
        reread = _load_upright(export)
        if not reread.is_volume or reread.body_count != base.body_count or reread.euler_number != base.euler_number:
            raise ValueError(f"Export failed topology checks for {object_id}")

        # Access independent imagery and the proxy only after exporting the selected candidate.
        iso_path = Path(row["iso_path"])
        if _sha256(iso_path) != row["iso_sha256"]:
            raise ValueError(f"Angled reference changed for {object_id}")
        target = _normalize_mask(_foreground_mask(iso_path)[0])
        frame = _jewelry_transform(base, camera, FRAME)
        front_frame = _jewelry_transform(base, front_camera, FRAME)
        top_camera = _basis_camera("top", AXES["top"])
        top_frame = _jewelry_transform(base, top_camera, FRAME)
        top_target = _normalize_mask(masks["top"])
        top_hull = _screen(base, top_target, _project_fixed(base, top_camera, top_frame),
                           MINIMUM_OPEN_FRACTION, MINIMUM_TOP_IOU)
        top_opening = top_hull["largest_top_opening"]
        min_open = MINIMUM_OPEN_FRACTION
        if top_opening is not None:
            min_open = max(min_open, top_opening["projected_empty_fraction"] - MAXIMUM_OPEN_FRACTION_LOSS)
        min_iou = max(MINIMUM_TOP_IOU, top_hull["top_silhouette_iou"] - MAXIMUM_TOP_IOU_LOSS)
        top_patch = _screen(reread, top_target, _project_fixed(reread, top_camera, top_frame), min_open, min_iou)
        scores, panels = {}, []
        for name, mesh in (("hull", base), ("front_patch", reread)):
            projection = _project_fixed(mesh, camera, frame)
            scores[name] = _score(target, projection)
            shade = cv2.cvtColor(_clean_render(mesh, camera, target.shape, frame), cv2.COLOR_BGR2GRAY)
            front_shade = cv2.cvtColor(_clean_render(mesh, front_camera, target.shape, front_frame), cv2.COLOR_BGR2GRAY)
            panels.append(np.hstack([
                _cell(_read(iso_path), "UNUSED ANGLED IMAGE"), _cell(front_shade, f"{name.upper()} FRONT"),
                _cell(shade, f"{name.upper()} ANGLED"), _cell(_error_overlay(target, projection), "ANGLED SILHOUETTE"),
            ]))
        preview = output / "comparison.png"
        if not cv2.imwrite(str(preview), np.vstack(panels)):
            raise OSError(f"Could not write {preview}")
        proxies = list((Path("dataset/STL-1") / prepared[object_id]["source_object_name"]).glob("*.obj"))
        if len(proxies) != 1:
            raise ValueError(f"Expected exactly one paired OBJ for {object_id}")
        proxy_scores = _compare_head_surfaces(base, reread, _load_mesh(proxies[0]))
        result = {
            "object_id": object_id, "split": row["split"], "cut_support": support, "trials": trials,
            "local_head_alignment": alignment,
            "patch_admitted_by_source_guards": candidate is not base,
            "angled": scores, "paired_obj_head": proxy_scores,
            "source_top_screen": {"hull": top_hull, "front_patch": top_patch},
            "baseline_sha256": record["proposal"]["sha256"], "donor_sha256": donor_hash,
            "proxy_sha256": _sha256(proxies[0]), "angled_reference_sha256": row["iso_sha256"],
            "mesh": str(export), "mesh_sha256": _sha256(export), "preview": str(preview),
        }
        if local_alignment:
            comparison_path = OUTPUT / object_id / "report.json"
            prior = json.loads(comparison_path.read_text(encoding="utf-8"))
            for key in ("baseline_sha256", "donor_sha256", "proxy_sha256", "angled_reference_sha256"):
                if result[key] != prior[key]:
                    raise ValueError(f"Comparison inputs changed for {object_id}: {key}")
            result["global_alignment_control"] = {
                "report": str(comparison_path),
                "patch_admitted_by_source_guards": prior["patch_admitted_by_source_guards"],
                "angled_iou": prior["angled"]["front_patch"]["silhouette_iou"],
                "head_surface_f_score_1pct": prior["paired_obj_head"]["relief_candidate"]["surface_f_scores"]["1pct"]["f_score"],
            }
        _write_json(output / "report.json", result)
        results.append(result)
        print(object_id, trials[-1]["strength"], trials[-1]["passed"], scores["front_patch"]["silhouette_iou"], flush=True)
    _write_json(destination / "report.json", {
        "method": "cut only within the supported front cap, then extract a new surface from a scalar field",
        "settings": {"local_head_alignment": local_alignment, "max_cut_fraction": MAX_CUT_FRACTION, "strengths": STRENGTHS,
                     "minimum_axis_overlap": MINIMUM_AXIS_OVERLAP, "minimum_opening_retained": MINIMUM_OPENING_RETAINED},
        "limits": ["Donor alignment and cameras are approximate.",
                   "Euler, connectivity and opening checks do not certify absence of intersections.",
                   "Unused images and paired generated meshes are used only in evaluation."],
        "objects": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-alignment", action="store_true")
    run(local_alignment=parser.parse_args().local_alignment)
