"""Check aperture camera recovery on a known projected circle."""

import unittest

import cv2
import numpy as np

from pipeline.audit_ring01_aperture_pose import fit_aperture_pose, gallery_edges
from pipeline.refine_phase3_3 import _camera_with_azimuth


class Ring01AperturePoseTest(unittest.TestCase):
    def test_circle_and_head_recover_scale_and_known_viewing_axis(self):
        known = _camera_with_azimuth(52, 21, -37)
        axes = np.array([known.right, -np.asarray(known.up)])
        center = np.array([133.1, 94.7])
        radius, scale, height = 9.0, 7.3, 14.1
        angle = np.linspace(0.0, 2 * np.pi, 120, endpoint=False)
        hoop = radius * np.column_stack([np.cos(angle), np.zeros_like(angle), np.sin(angle)])
        pixels = center + scale * (hoop @ axes.T)
        ellipse = cv2.fitEllipse(pixels.astype(np.float32))
        cameras, transform, evidence = fit_aperture_pose(ellipse, center + scale * height * axes[:, 2], radius)
        self.assertEqual(len(cameras), 2)
        for camera in cameras:
            np.testing.assert_allclose(np.abs(camera.direction), np.abs(known.direction), atol=1e-5)
            np.testing.assert_allclose(np.column_stack([camera.right, camera.up, camera.direction]).T
                                       @ np.column_stack([camera.right, camera.up, camera.direction]), np.eye(3), atol=1e-7)
        self.assertAlmostEqual(transform[0], scale, places=5)
        self.assertAlmostEqual(evidence["apparent_head_height_nominal_units"], height, places=5)

    def test_near_circular_and_edge_on_openings_are_rejected(self):
        for axes in ((99, 100), (4, 100)):
            with self.subTest(axes=axes), self.assertRaisesRegex(ValueError, 'too edge-on or too circular'):
                fit_aperture_pose(((50, 50), axes, 90), (50, 20), 9.0)

    def test_gallery_detector_reports_bands_only_when_present(self):
        gray = np.full((70, 90), 220, dtype=np.uint8)
        mask = np.zeros_like(gray, dtype=bool)
        mask[10:50, 20:70] = True
        self.assertEqual(gallery_edges(gray, mask)["candidate_dark_rows_y_px"], [])
        gray[29, 30:60] = 60
        gray[41, 30:60] = 95
        self.assertEqual(gallery_edges(gray, mask)["candidate_dark_rows_y_px"], [29, 41])


if __name__ == "__main__":
    unittest.main()
