"""Package the visually identified shells from the uploaded Ring01 STL."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


SOURCE = Path("dataset/Parametric Modeling/base.stl")
OUTPUT = Path("studio/static/parametric/ring01")
SOURCE_SHA256 = "492c17e1de1c183e56f3a5d0c845a4f6ff22e8081c510c122ce61806df54b40e"
PARTS = (
    ("band", "Band", 188454),
    ("diamond", "Diamond", 92978),
    ("prong-1", "Prong 1", 40578),
    ("prong-2", "Prong 2", 39354),
    ("prong-3", "Prong 3", 39330),
    ("prong-4", "Prong 4", 37322),
    ("seat", "Stone seat", 32206),
    ("support-1", "Support 1", 14888),
    ("support-2", "Support 2", 14888),
)


def main():
    with SOURCE.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("The uploaded STL changed. Review its shells before applying the Ring01 part labels.")
    mesh = trimesh.load_mesh(SOURCE, process=True)
    components = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces))
    )
    components = sorted(
        components, key=lambda faces: (-len(faces), mesh.vertices[mesh.faces[faces], 1].mean())
    )
    detached = components.pop()
    if len(detached) != 2 or [len(faces) for faces in components] != [part[2] for part in PARTS]:
        raise ValueError("The uploaded STL does not match the inspected shell layout.")
    center = mesh.bounds.mean(axis=0)
    scale = 24.0 / mesh.extents.max()
    mesh.vertices = (mesh.vertices - center)[:, [1, 0, 2]] * [scale, -scale, scale]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for (part_id, label, count), faces in zip(PARTS, components):
        part = mesh.submesh([faces], append=True, repair=False)
        if len(part.faces) != count:
            raise ValueError(f"Unexpected face count for {label}.")
        path = OUTPUT / f"{part_id}.stl"
        part.export(path)
        records.append({"id": part_id, "label": label, "file": path.name, "triangles": count})
    (OUTPUT / "parts.json").write_text(
        json.dumps({
            "source_sha256": digest,
            "omitted_detached_triangles": len(detached),
            "display_scale": scale,
            "parts": records,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {len(records)} movable parts from the uploaded Ring01.")


if __name__ == "__main__":
    main()
