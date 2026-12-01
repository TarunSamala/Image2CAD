"""Export browser meshes from the validated Ring01 assembly parameters."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq

from pipeline.build_phase3_3_1 import build_solitaire
from pipeline.export_parametric_solitaire import _write_obj
from pipeline.fit_ring01_editable import OUTPUT
from pipeline.run_saraswati_blind_benchmark import _sha256


def main():
    fit = json.loads((OUTPUT / "parameters.json").read_text(encoding="utf-8"))["fitted"]
    resized = json.loads((OUTPUT / "resized" / "parameters.json").read_text(encoding="utf-8"))
    validation = json.loads((OUTPUT / "report.json").read_text(encoding="utf-8"))
    for variant, parameters in (("fitted", fit), ("resized", resized)):
        if not all(validation[variant]["checks"].values()):
            raise ValueError(f"Ring01 {variant} did not pass its recorded assembly checks")
        parts = build_solitaire(cq, parameters)["components"]
        with TemporaryDirectory() as workspace:
            for name, shape in parts.items():
                file = Path(workspace) / f"{name}.brep"
                shape.exportBrep(str(file))
                if _sha256(file) != validation[variant]["component_hashes"][name]:
                    raise ValueError(f"Ring01 {variant} component differs from its validated B-rep: {name}")
        destination = OUTPUT / variant / "ring01_parts.obj"
        _write_obj(destination, {"Diamond" if name == "stone" else name: shape for name, shape in parts.items()})
        print(f"Exported {variant}: {len(parts)} verified components", flush=True)


if __name__ == "__main__":
    main()
