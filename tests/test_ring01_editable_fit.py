"""Regression coverage for the Ring01 image fit and exact resize."""

import unittest

from pipeline.build_phase3_3_1 import build_solitaire
from pipeline.benchmark_ring01_setting_landmarks import CHANGES, _pixels, recover
from pipeline.fit_ring01_editable import FIT_VIEWS, RESIZE_FACTOR, _targets, fit
from pipeline.prong_geometry import PRONG_IDS
from pipeline.prong_geometry import default_claw_parameters
from pipeline.refine_phase3_3 import defaults


class Ring01EditableFitTest(unittest.TestCase):
    def test_angled_reference_cannot_be_used_for_geometry_fit(self):
        with self.assertRaisesRegex(ValueError, "only the front and side views"):
            fit(dict.fromkeys((*FIT_VIEWS, "angled")))

    def test_labelled_setting_fit_refuses_missing_side_landmarks(self):
        initial = {**defaults(), **default_claw_parameters()}
        truth = {**initial, **{key: initial[key] + change for key, change in CHANGES.items()}}
        observations = _pixels(truth)
        result, full = recover(initial, observations)
        self.assertEqual(full["rank"], len(CHANGES))
        for key in CHANGES:
            self.assertAlmostEqual(result[key], truth[key], places=6)
        rejected, incomplete = recover(initial, {**observations, "side": {}})
        self.assertIsNone(rejected)
        self.assertEqual(incomplete["rank"], 2)

    def test_fitted_and_resized_solids_preserve_the_band(self):
        import cadquery as cq

        _, fitted, scores = fit(_targets(FIT_VIEWS))
        self.assertGreater(scores["fitted_objective"], scores["initial_objective"])
        original = build_solitaire(cq, fitted)
        resized = build_solitaire(cq, {**fitted, "stone_radius": fitted["stone_radius"] * RESIZE_FACTOR})
        for model in (original, resized):
            metal, stone = model["metal"].val(), model["stone"].val()
            parts = model["components"]
            self.assertTrue(parts["band"].isValid())
            self.assertTrue(metal.isValid())
            self.assertEqual(len(metal.Solids()), 1)
            self.assertLessEqual(metal.BoundingBox().zmin, parts["band"].BoundingBox().zmin + 1e-6)
            self.assertGreater(metal.Volume(), parts["band"].Volume())
            self.assertLess(metal.copy().intersect(stone.copy()).Volume(), 1e-6)
            self.assertLess(metal.copy().intersect(model["seat_cavity"].copy()).Volume(), 1e-6)
        self.assertAlmostEqual(original["components"]["band"].Volume(), resized["components"]["band"].Volume(), places=7)
        self.assertGreater(resized["seat_cavity"].Volume(), original["seat_cavity"].Volume())
        for name in PRONG_IDS.values():
            self.assertNotAlmostEqual(original["components"][name].Center().x, resized["components"][name].Center().x)


if __name__ == "__main__":
    unittest.main()
