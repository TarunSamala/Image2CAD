# 2D-to-3D model benchmark

This benchmark compares external image-to-3D generators without allowing any model's own preview or confidence score to decide whether its output is accurate.

## Scope

The initial registry contains these relevant model families:

- the existing five-view Image2CAD visual-hull baseline;
- Shap-E;
- TripoSR;
- Stable Fast 3D;
- SPAR3D;
- CRM;
- Wonder3D;
- Unique3D;
- InstantMesh;
- LGM;
- DreamGaussian;
- TRELLIS, TRELLIS.2 and Pixal3D;
- Hunyuan3D-2mv and Hunyuan3D 2.1;
- PartCrafter.

“All models” means all relevant, reproducible models admitted to the versioned registry. It cannot mean every repository using the phrase image-to-3D. A candidate is excluded until its official source, checkpoint, input contract and license can be identified.

The registry is [models.json](../../benchmarks/2d_to_3d/models.json). It contains no executable shell commands. This prevents a downloaded or edited registry from becoming an arbitrary command-execution mechanism.

## Why the models are isolated

These projects require incompatible Python, PyTorch, CUDA, xFormers and compiled-extension versions. Installing all of them into the current Image2CAD environment would make results irreproducible and would likely break the validated pipeline.

Each generator will therefore use one of:

- a pinned Docker image;
- a pinned container built from its official repository;
- a remote GPU job using the same pinned environment.

Model caches belong under `/home`, not the small root filesystem. Every adapter must record its source commit, checkpoint hash, code license and checkpoint license.

## Current laptop boundary

The detected GPU is an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB VRAM. At the time of planning, only about 2.7 GB was free. This is enough for the current visual-hull baseline but below the official practical requirements of most modern image-to-3D generators:

- TripoSR and Stable Fast 3D: approximately 6 GB;
- SPAR3D low-VRAM mode: approximately 7 GB;
- LGM: approximately 10 GB;
- TRELLIS: approximately 16 GB;
- TRELLIS.2: at least 24 GB.

CPU fallbacks can be recorded, but an extremely slow or memory-starved run is not a fair comparison. Large models should run on a remote 24 GB or larger GPU after the benchmark input and acceptance rules are frozen.

## STL-1 Hunyuan shape pilot

[The pilot module](../../pipeline/pilot_stl1_hunyuan.py) runs the pinned
[Hunyuan3D-2 source](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/tree/f8db63096c8282cb27354314d896feba5ba6ff8a)
and [2mv Turbo weights](https://huggingface.co/tencent/Hunyuan3D-2mv/tree/3a761b539b29fe4ff64714813aa9560fd66f5de0).
Its local loader maps checkpoint tensors and offloads individual model
components. The shape-only 192-resolution configuration ran on the 4 GB
laptop GPU. The weights and runtime are cached under `models/hunyuan3d_2mv/`.
The pinned runtime adds Diffusers 0.32.2, Transformers 4.49.0, Accelerate
1.4.0, einops 0.8.1, safetensors 0.5.3 and PyMeshLab 2023.12.post3 to the
`image2cad-validation:phase0` image.

The module's `prepare`, `generate` and `evaluate` stages store inputs,
provenance, OBJs, renders and scores under
`dataset/phase_runs/v1/stl1_hunyuan_pilot_v1/`. Use
`generate --objects ring_001 ring_005 ring_004 --steps 8 --resolution 192`
to reproduce the pilot settings with the pinned source on `PYTHONPATH`.
Hunyuan uses front, left and right. The hull also uses top. The unused
angled view and paired OBJ are opened during evaluation. The aligned gray
renders, opening coverage and per-region silhouette scores help separate
visible relief from shape and connectivity errors. The [Tencent model
license](https://huggingface.co/tencent/Hunyuan3D-2mv/raw/main/LICENSE) applies.
The public checkout carries the benchmark code. Hunyuan outputs, transferred
relief meshes and comparison sheets containing either remain local.

### How Hunyuan uses the input views

The pinned preprocessor crops each image to its alpha foreground, rescales it
independently, and sorts views by their assigned camera slots. The slots are
front, left, back and right. The DINOv2 conditioner adds a positional embedding
for each slot to the corresponding image features. The diffusion transformer
generates the shape latent from those features. The VAE decodes a scalar field,
and marching cubes extracts its surface. This generation path receives the
view slots instead of measured camera intrinsics or poses.

The view ablation uses the same front image, checkpoint, seed, step count and
mesh resolution across both variants. It adds a trace of the actual
conditioning and diffusion tensor sizes to the generation record. Reproduce
the front-only runs with `generate --variant front-only --objects ring_001
ring_005 ring_004 --steps 8 --resolution 192`, then `evaluate` with the same
variant and ring IDs. Run `python -m pipeline.report_stl1_hunyuan_view_ablation`
to compare them with the original three-view runs.

### TripoSR shape and structure pilot

[The TripoSR adapter](../../pipeline/pilot_stl1_triposr.py) uses the same
prepared front view on Rings 001, 005 and 004. Its trace records 1025 image
tokens and three learned feature planes. The shape decoder queries density
in chunks before CPU marching cubes. The local runtime uses the published
checkpoint and threshold, with scikit-image replacing the compiled mesh
extractor. Use the module's `generate` and `evaluate` stages inside the
validation image with the pinned TripoSR source on `PYTHONPATH`.

[The source-image structure screen](../../pipeline/screen_stl1_generated_rings.py)
checks the projected top outline and the main enclosed opening in a common
hull frame, alongside mesh connectivity, winding and watertightness. It
keeps the unused angled comparison available separately. The thresholds
are provisional for the selected sculptural ring pilot.

### InstantMesh with real ring views

[The InstantNeRF pilot](../../pipeline/pilot_stl1_instantmesh_real_views.py)
uses the published InstantMesh reconstruction stage with front, top, left and
right STL-1 photos. The official single-photo path generates a six-view image
grid first. This experiment supplies real views directly and conditions the
encoder with approximate cameras in the hull frame. The camera parameters
are hypotheses, and the input distribution differs from the published
single-photo pipeline.

The pinned NeRF-base checkpoint ran on the laptop GPU and produced three
meshes. All three missed parts of the shank. None passed the structure gate.
This is evidence about the real-view adapter and its approximate cameras.
The InstantMesh single-photo pipeline remains a separate comparison.

[The landmark visibility review](../../data/stl1_relief_landmark_visibility_v1/review.json)
records which front details could be recognized in the prepared images of
Rings 5 and 4. The side views provide more support for the outer ornament than
for the face and crown. The one angled view useful for the central detail
remains available for independent evaluation.

## Ring reconstruction from learned 3D geometry

Meshy exposes separate mesh generation, texturing and remeshing steps. Tripo
documents an image-to-multiview stage, multi-view reconstruction and an
optional 3D segmentation step that takes an existing mesh. These public
interfaces show the product workflow. Open implementations can explain and
test the underlying mechanisms. [Meshy workflow](https://docs.meshy.ai/en/api/multi-image-to-3d) ·
[Tripo generation](https://developers.tripo3d.ai/en/docs/generation-multiview-to-model/p) ·
[Tripo segmentation](https://developers.tripo3d.ai/en/docs/mesh-segment)

- **One image or text.** InstantMesh's official workflow synthesizes a
  consistent set of views and reconstructs a mesh from that set. TRELLIS
  documents native text conditioning and a text-to-image-to-3D route. Treat
  generated views as hypotheses when the task starts with a real ring.
  [InstantMesh](https://github.com/TencentARC/InstantMesh) ·
  [TRELLIS](https://github.com/microsoft/TRELLIS)
- **Multiple real images.** Pixal3D's multi-view code projects DINOv3 image
  features into a shared 3D grid using the supplied poses. It then generates
  sparse structure, detailed shape and texture at progressively finer
  resolution. This is the main experiment because it can use image
  structure inside the silhouettes. [Pinned Pixal3D code](https://github.com/TencentARC/Pixal3D/tree/f7cf38429b0bd264f1995f0f8743a88b1c728b94) ·
  [Pinned model snapshot](https://huggingface.co/TencentARC/Pixal3D/tree/b0cb2e1b794cab9aa0ac38a95d794a4d9337437f)
- **Editable parts.** PartField groups an existing mesh using learned 3D
  features. PartCrafter generates disjoint part meshes from the image.
  Treat groups as proposals and verify each stone, prong or seat against the
  source views before assigning a persistent CAD component. [PartField](https://github.com/nv-tlabs/PartField) ·
  [PartCrafter](https://github.com/wgsxm/PartCrafter)

The [Pixal3D adapter](../../pipeline/benchmark_stl1_pixal3d.py) prepares
four 1024px RGBA images and a Blender camera-to-world manifest for each of
Rings 4, 12 and 20. It uses common axis framing and the reference rig's
20-degree field of view as camera hypotheses. The angled images and paired
OBJs remain outside the generation package. The three test objects are
excluded.

Run the following on a GPU configured for the pinned release. Use the
four-view `pipeline_mv.json` and its weights from the local model snapshot.
Set `views` to an exported ring's views directory and `candidate_dir` to the
GLB output folder. Repeat the inference command for each ring.

```sh
python -m pipeline.benchmark_stl1_pixal3d

# From the pinned Pixal3D checkout, with the four variables set to local paths or IDs.
ATTN_BACKEND=sdpa python inference_mv.py --views_dir "$views" \
  --model_path "$model_snapshot" --config_file pipeline_mv.json \
  --seed 42 --resolution 1024 --low_vram --output "$candidate_dir/$object_id.glb"

# From the Image2CAD checkout, with the candidate directory in scope.
python -m pipeline.benchmark_stl1_pixal3d --candidate-dir "$candidate_dir"
```

The import grades the untextured geometry from the frozen angled camera,
positions candidates using only the four-view hull and requires at least
0.85 angled IoU on **each** validation ring. Each mesh must also pass the
top-opening and structure checks and preserve any confirmed side aperture.
Keep the export, root image hashes, model and code revisions, seed and
reconstruction settings with the results. A passing visual cohort supports
the next CAD experiment. Scale and manufacturing checks remain a separate
milestone.

## Standard experiment contract

An external model writes its output to a versioned directory:

```text
runs/benchmarks/2d_to_3d/<asset>/<model>/<run_id>/
├── input/
├── raw_output/
├── mesh.obj|glb|ply|stl
├── renders/
├── previews/
├── inspection.json
├── manifest.json
└── validation.json
```

The manifest passed to the independent validator uses this structure:

```json
{
  "model_id": "triposr",
  "input_mode": "single_image",
  "mesh_path": "mesh.obj",
  "source_images": {
    "front": "input/front.png"
  },
  "preview_review": {
    "status": "approved",
    "preview_path": "previews/six_view.png",
    "reviewed_by": "human",
    "notes": "The surface render is complete enough to continue."
  },
  "target_height_mm": 431.8,
  "metric_calibrated": true,
  "ground_truth_kind": "human_reviewed",
  "target_masks": {
    "front": "targets/front.png"
  },
  "rendered_masks": {
    "front": "renders/front.png"
  }
}
```

Accepted `ground_truth_kind` values should identify the real evidence source, for example `human_reviewed`, `machine_pseudo_mask` or `none`. Only `human_reviewed` targets can validate visible-view accuracy.

## Preview gate

Every generated OBJ or GLB must be rendered independently from at least six fixed views before numerical validation. The preview must be a depth-buffered surface render of the actual exported file, not a sparse point sample and not the generator website's screenshot.

The reviewer records `approved` or `rejected` in `preview_review`. A rejected model stops here and is retained as failed research evidence. The command-line validator rejects missing, pending or rejected preview reviews by default. `--allow-unreviewed-preview` exists only for explicitly labelled legacy diagnostics.

The preview gate checks for catastrophic failures that metrics should never legitimise: duplicated or stretched limbs, torn surfaces, collapsed depth, severe holes, texture projection errors, missing primary components and obvious cross-view fusion.

## Common validation

Every imported mesh is checked for:

- readable triangle geometry;
- finite vertices;
- vertex and face count;
- connected body count;
- degenerate faces;
- consistent winding;
- watertightness;
- bounds, extents and volume where meaningful;
- file hash and byte size;
- scale factor required to reach the requested physical height.

When comparable target and rendered masks are available, the validator reports per-view:

- silhouette IoU;
- external-boundary F1 at two pixels;
- mean IoU;
- lowest-view IoU;
- mean boundary F1.

The numerical visual gate is the current Phase 3 minimum: mean IoU at least `0.80`, every supplied view at least `0.70`, and mean boundary F1 at least `0.75`. Passing those numbers against pseudo-masks does not validate accuracy.

No imported generative mesh is labelled manufacturing accurate. Hidden surfaces are inferred, physical scale may contain only one known dimension, and OBJ/GLB mesh topology is not equivalent to editable exact CAD.

## Commands

Create a hardware-aware plan:

```bash
PYTHONPATH=pipeline python pipeline/benchmark_2d_to_3d.py plan \
  --output runs/benchmarks/2d_to_3d/plan.json
```

Validate one imported model output:

```bash
PYTHONPATH=pipeline python pipeline/benchmark_2d_to_3d.py validate \
  --manifest runs/benchmarks/2d_to_3d/elephant/triposr/run-001/manifest.json \
  --output runs/benchmarks/2d_to_3d/elephant/triposr/run-001/validation.json
```

Rank comparable reports:

```bash
PYTHONPATH=pipeline python pipeline/benchmark_2d_to_3d.py rank \
  runs/benchmarks/2d_to_3d/elephant/*/*/validation.json \
  --output runs/benchmarks/2d_to_3d/elephant/ranking.json \
  --csv runs/benchmarks/2d_to_3d/elephant/ranking.csv
```

Only runs using the same source images, reviewed masks, camera-registration method and scoring version belong in one ranking.

## Execution order

1. Save the elephant reference as original full-resolution files rather than a screenshot embedded in chat.
2. Split and review the six views; record that the source views contain inconsistent ornament details.
3. Create human-reviewed silhouettes for visible-view scoring.
4. Run the existing visual hull as the deterministic multi-view baseline.
5. Run Shap-E as an older open baseline, initially on CPU only if a bounded smoke test is practical.
6. Run TripoSR, Stable Fast 3D and SPAR3D on a remote GPU.
7. Run CRM, Wonder3D, Unique3D and InstantMesh in separate pinned environments.
8. Run LGM, DreamGaussian, TRELLIS, TRELLIS.2 and Hunyuan variants remotely.
9. Run PartCrafter to evaluate whether generated part separation helps component recovery.
10. Independently render the actual exported model and record the preview decision.
11. Validate and rank only outputs whose preview review is approved.
12. Use the strongest mesh only as Phase 3 evidence; continue with reviewed components, exact scale and CAD reconstruction.

## Decision rule

A new model is useful only if it provides a measurable improvement over the current baseline without introducing unacceptable topology, licensing, runtime or memory costs. Several model outputs may be fused if their evidence is complementary, but scores must also be reported separately so a weak model cannot hide inside an ensemble.
