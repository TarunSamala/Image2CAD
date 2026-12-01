"""Validate the planar cap pose solver and symmetry enumeration."""

import unittest

import cv2
import numpy as np

from pipeline.audit_ring01_cap_pose import _camera_matrix, _cyclic_assignments, _project_points, cap_cameras


class Ring01CapPoseTest(unittest.TestCase):
    def test_known_cap_plane_recovers_camera_above_the_crown(self):
        points = np.array([[-2, 2.4, 14], [2, 2.4, 14], [2, -2.4, 14], [-2, -2.4, 14]])
        position = np.array([21.0, -33.0, 57.0])
        forward = -position / np.linalg.norm(position)
        right = np.cross(forward, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        matrix = np.vstack([right, np.cross(forward, right), forward])
        rotation, _ = cv2.Rodrigues(matrix)
        translation = -(matrix @ position)[:, None]
        shape, f = (256, 300), 430.0
        observed = _project_points(points, _camera_matrix(shape, f), rotation, translation)
        poses = list(cap_cameras(points, observed, shape, [f], assignments=(np.arange(4),)))
        best = min(poses, key=lambda row: row[0]["cap_rmse_px"])[0]
        self.assertLess(best["cap_rmse_px"], 1e-5)
        np.testing.assert_allclose(best["camera_center"], position, atol=1e-5)

    def test_symmetry_permutations_preserve_neighbour_order(self):
        orders = {tuple(order) for order in _cyclic_assignments()}
        self.assertEqual(len(orders), 8)
        for order in orders:
            self.assertTrue(all((b - a) % 4 in (1, 3) for a, b in zip(order, (*order[1:], order[0]))))


if __name__ == "__main__":
    unittest.main()
