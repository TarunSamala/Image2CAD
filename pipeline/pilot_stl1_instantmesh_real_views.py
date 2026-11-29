"""Replay InstantMesh's published NeRF reconstructor with real STL-1 views."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
import sys
import time
from types import ModuleType
from unittest.mock import patch

import cv2
import numpy as np
from skimage.measure import marching_cubes
import trimesh

from pipeline.benchmark_stl1_four_view_holdout import OUTPUT as HULL_ROOT, VIEWS
from pipeline.pilot_stl1_hunyuan import OBJECTS, evaluate
from pipeline.reconstruct_dataset_phase3 import _calibrated_grids, _read
from pipeline.run_saraswati_blind_benchmark import _foreground_mask, _sha256, _write_json
from pipeline.validate_phase3_2 import _basis_camera


OUTPUT = Path("dataset/phase_runs/v1/stl1_instantmesh_real_views_v1")
MODEL_DIR = Path("models/instantmesh/b785b4e")
SOURCE = "08822c52fdc399b93ea00e4fa9e596344ed52ccc"
SOURCE_ROOT = Path(f"models/instantmesh/runtime/InstantMesh-{SOURCE}")
REVISION = "b785b4ecfb6636ef34a08c748f96f6a5686244d0"
CHECKPOINT_SHA = "bcbfff8be8545f8206110f432afddedfb4311abc1146b843ab2bdb6678f8d9c9"
DIRECTIONS = {"front": (0, -1, 0), "top": (0, 0, 1), "lsv": (-1, 0, 0), "rsv": (1, 0, 0)}
SIZE = 320
CAMERA_RADIUS = 4.0
FOV = 30.0
THRESHOLD = 10.0


def _load_model(device):
    import torch
    from omegaconf import OmegaConf
    from transformers import ViTConfig, ViTImageProcessor

    # These optional dependencies implement texture rasterization and the
    # upstream mesher. This worker calls only the encoder and density decoder.
    optional = {name: ModuleType(name) for name in ("nvdiffrast", "nvdiffrast.torch", "mcubes", "xatlas")}
    optional["nvdiffrast"].torch = optional["nvdiffrast.torch"]
    previous = {name: sys.modules.get(name) for name in optional}
    sys.modules.update(optional)
    try:
        from src.models.encoder import dino_wrapper
        from src.models.lrm import InstantNeRF
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    def build_dino(_name):
        config = ViTConfig.from_json_file("models/triposr/5b52193/dino-vitb16-config.json")
        processor = ViTImageProcessor.from_json_file(str(MODEL_DIR / "dino-preprocessor_config.json"))
        return dino_wrapper.ViTModel(config, add_pooling_layer=False), processor

    config = OmegaConf.load(SOURCE_ROOT / "configs/instant-nerf-base.yaml")
    with patch.object(dino_wrapper.DinoWrapper, "_build_dino", staticmethod(build_dino)):
        model = InstantNeRF(**OmegaConf.to_container(config.model_config.params, resolve=True))
    path = MODEL_DIR / "instant_nerf_base.ckpt"
    if _sha256(path) != CHECKPOINT_SHA:
        raise ValueError("InstantMesh checkpoint hash mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    prefix = "lrm_generator."
    model.load_state_dict({name[len(prefix):]: tensor for name, tensor in saved.items() if name.startswith(prefix)})
    for layer in model.transformer.layers:
        # Inference discards attention weights. Skipping that output permits
        # PyTorch's memory-efficient attention kernel on the laptop GPU.
        for attention in (layer.cross_attn, layer.self_attn):
            attention.forward = partial(attention.forward, need_weights=False)
    return model.eval().to(device)


def _source_batch(record):
    masks, images = {}, {}
    for view in VIEWS:
        source = record["source_images"][view]
        path = Path(source["path"])
        if _sha256(path) != source["sha256"]:
            raise ValueError(f"Source hash changed for {path}")
        images[view] = _read(path)
        masks[view] = _foreground_mask(path)[0]
    resolution = int(record["resolution"])
    _, alignment = _calibrated_grids(masks, resolution)
    canvases, cameras = [], []
    for view in VIEWS:
        x, y, width, height = cv2.boundingRect(masks[view].astype(np.uint8))
        source_center = np.array([x + (width - 1) / 2, y + (height - 1) / 2])
        scale = alignment["warp_scales_input_px_to_voxel"][view] * 0.83 * (SIZE - 1) / (resolution - 1)
        matrix = np.column_stack([np.eye(2) * scale, (SIZE - 1) / 2 - scale * source_center])
        bgr = np.where(masks[view][..., None], images[view], 255)
        fitted = cv2.warpAffine(bgr, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        canvases.append(cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB))
        camera = _basis_camera(view, DIRECTIONS[view])
        extrinsic = np.column_stack([camera.right, camera.up, camera.direction,
                                     CAMERA_RADIUS * np.asarray(camera.direction)])
        focal = 0.5 / np.tan(np.deg2rad(FOV) / 2)
        cameras.append([*extrinsic.ravel(), focal, focal, 0.5, 0.5])
    return np.stack(canvases), np.asarray(cameras, dtype=np.float32)


def _mesh(model, planes, resolution):
    import torch

    axis = torch.linspace(-1, 1, resolution, dtype=torch.float32, device=planes.device)
    grid = torch.cartesian_prod(axis, axis, axis)[None]
    values = model.synthesizer.forward_points(planes.float(), grid, chunk_size=16384)["sigma"]
    volume = values.reshape((resolution,) * 3).cpu().numpy()
    vertices, faces, _, _ = marching_cubes(volume, level=THRESHOLD)
    mesh = trimesh.Trimesh(vertices=vertices * (2 / (resolution - 1)) - 1, faces=faces, process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh, {"minimum": float(volume.min()), "maximum": float(volume.max()),
                  "fraction_over_threshold": float(np.mean(volume >= THRESHOLD))}


def run(object_ids, device, resolution):
    import torch

    archive = json.loads((HULL_ROOT / "report.json").read_text(encoding="utf-8"))
    baseline = {row["object_id"]: row for row in archive["objects"]}
    print("Loading InstantMesh reconstruction weights", flush=True)
    model = _load_model(device)
    for object_id in object_ids:
        path = Path(baseline[object_id]["generation_record"])
        record = json.loads(path.read_text(encoding="utf-8"))
        images, cameras = _source_batch(record)
        with torch.inference_mode():
            start = time.monotonic()
            batch = torch.from_numpy(images).to(device).permute(0, 3, 1, 2)[None].float() / 255
            conditioned = torch.from_numpy(cameras)[None].to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                planes = model.forward_planes(batch, conditioned)
            mesh, density = _mesh(model, planes, resolution)
        output = OUTPUT / object_id
        output.mkdir(parents=True, exist_ok=True)
        mesh_path = output / "instantmesh_shape.obj"
        mesh.export(mesh_path)
        grid = np.hstack(images)
        if not cv2.imwrite(str(output / "conditioning_images.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save conditioning views for {object_id}")
        _write_json(output / "generation.json", {
            "model": "InstantMesh InstantNeRF-base", "source_revision": SOURCE, "model_revision": REVISION,
            "checkpoint_sha256": CHECKPOINT_SHA, "input_views": list(VIEWS),
            "input_hashes": {view: record["source_images"][view]["sha256"] for view in VIEWS},
            "synthetic_view_generation_used": False, "camera_kind": "uncalibrated axis-based perspective approximation",
            "camera_vectors": cameras.tolist(), "triplane_shape": list(planes.shape), "density": density,
            "resolution": resolution, "density_threshold": THRESHOLD, "device": device,
            "seconds": round(time.monotonic() - start, 3), "mesh_sha256": _sha256(mesh_path),
        })
        print(f"{object_id}: {len(mesh.faces):,} faces", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "evaluate"))
    parser.add_argument("--objects", nargs="+", choices=OBJECTS, default=list(OBJECTS))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resolution", type=int, default=160)
    args = parser.parse_args()
    if args.stage == "generate":
        run(args.objects, args.device, args.resolution)
    else:
        evaluate(args.objects, candidate_root=OUTPUT, generator="instantmesh")


if __name__ == "__main__":
    main()
