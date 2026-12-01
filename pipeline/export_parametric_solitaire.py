"""Export the authored solitaire assemblies used by the Studio parts viewer."""

from dataclasses import replace
import math
from pathlib import Path

import cadquery as cq
import trimesh

from pipeline.exact_cad_v2 import build_ring, default_family_specs


OUTPUT = Path("studio/static/parametric")
DIAMETERS = (5.2, 5.8, 6.4)


def _diamond(diameter, depth, bottom_z):
    def loop(radius, z):
        return [
            cq.Vector(radius * math.cos(i * math.tau / 16), radius * math.sin(i * math.tau / 16), z)
            for i in range(16)
        ]

    def face(*points):
        return cq.Face.makeFromWires(cq.Wire.makePolygon(list(points), close=True))

    tip = cq.Vector(0, 0, bottom_z)
    girdle = loop(diameter / 2, bottom_z + depth * 0.67)
    table = loop(diameter * 0.30, bottom_z + depth)
    faces = [face(*table)]
    for i in range(16):
        j = (i + 1) % 16
        faces.extend((
            face(tip, girdle[j], girdle[i]),
            face(girdle[i], girdle[j], table[j], table[i]),
        ))
    return cq.Solid.makeSolid(cq.Shell.makeShell(faces))


def _prong(source, diameter, depth, bottom_z):
    center = source.Center()
    radius = math.hypot(center.x, center.y)
    tip_radius = diameter * 0.46
    root = cq.Vector(center.x, center.y, source.BoundingBox().zmin)
    tip = cq.Vector(
        center.x * tip_radius / radius,
        center.y * tip_radius / radius,
        bottom_z + depth * 0.67 + 0.18,
    )
    stem = tip - root
    shaft = cq.Solid.makeCone(0.29, 0.23, stem.Length, root, stem.normalized())
    cap = cq.Solid.makeSphere(0.25, tip, angleDegrees1=-90, angleDegrees2=90)
    return shaft.fuse(cap).clean()


def _write_obj(path, parts):
    with path.open("w", encoding="utf-8") as stream:
        offset = 1
        normal_offset = 1
        for name, shape in parts.items():
            vertices, faces = shape.tessellate(0.035, 0.14)
            mesh = trimesh.Trimesh(vertices=[p.toTuple() for p in vertices], faces=faces, process=True)
            stream.write(f"o {name}\n")
            for x, y, z in mesh.vertices:
                stream.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
            if name == "Diamond":
                for a, b, c in mesh.faces + offset:
                    stream.write(f"f {a} {b} {c}\n")
            else:
                for x, y, z in mesh.vertex_normals:
                    stream.write(f"vn {x:.7f} {y:.7f} {z:.7f}\n")
                for triangle in mesh.faces:
                    indices = " ".join(f"{i + offset}//{i + normal_offset}" for i in triangle)
                    stream.write(f"f {indices}\n")
                normal_offset += len(mesh.vertices)
            offset += len(mesh.vertices)


def main():
    template = default_family_specs()[0]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for diameter in DIAMETERS:
        depth = template.stones[0].depth_mm * diameter / template.stones[0].length_mm
        stone = replace(template.stones[0], length_mm=diameter, width_mm=diameter, depth_mm=depth)
        build = build_ring(cq, replace(template, stones=(stone,)))
        components = build["components"]
        bottom_z = build["head_z"] + 0.58
        parts = {
            "Band": components["shank_001"],
            "Diamond": _diamond(diameter, depth, bottom_z),
            "Seat": components["seat_001"],
            "Bridge": components["head_base_001"].cut(components["cavity_001"].copy()).clean(),
            **{
                f"Prong_{i}": _prong(components[f"prong_stone_001_{i:02}"], diameter, depth, bottom_z)
                for i in range(1, 5)
            },
        }
        assembly = cq.Assembly(name="Solitaire")
        for name, shape in parts.items():
            if not shape.isValid() or shape.Volume() <= 0:
                raise ValueError(f"Invalid {name} at {diameter} mm")
            color = cq.Color(0.72, 0.86, 0.98) if name == "Diamond" else cq.Color(0.84, 0.64, 0.27)
            assembly.add(shape, name=name, color=color)
        stem = OUTPUT / f"solitaire_{round(diameter * 10)}"
        assembly.save(str(stem.with_suffix(".step")))
        _write_obj(stem.with_suffix(".obj"), parts)
        print(f"Exported {diameter:g} mm with {len(parts)} named parts")


if __name__ == "__main__":
    main()
