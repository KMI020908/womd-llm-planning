"""Offline checks for path_samples parsing; no TensorFlow or WOMD download."""
import math
import unittest

from src.data.route_paths import parse_route_paths
from src.data.womd_dataset import EgoFrame


def example_raw() -> dict:
    """Two paths of three points each, second path marked on_route."""
    return {
        "path_samples/on_route": [0, 1],
        "path_samples/valid": [1, 1, 1, 1, 1, 0],
        "path_samples/xyz": [10, 20, 3, 20, 20, 3, 30, 20, 3,   # path 0 global
                             10, 22, 3, 10, 24, 3, -1, -1, -1],  # path 1, 3rd invalid
        "path_samples/id": [101, 101, 102, 55, 55, -1],
        "path_samples/arc_length": [0.0, 10.0, 20.0, 0.0, 2.0, 4.0],
    }


class RoutePathsTests(unittest.TestCase):
    def test_shapes_selection_and_ego_transform(self):
        frame = EgoFrame((10.0, 20.0, 3.0), math.pi / 2)
        result = parse_route_paths(example_raw(), frame)
        self.assertEqual(len(result.paths), 2)
        self.assertEqual(result.on_route_index, 1)
        first = result.paths[0]
        self.assertEqual(len(first.xyz), 3)
        # global (10, 20, 3) -> local (0, 0, 0); global (20, 20, 3) -> local (0, -10, 0)
        self.assertEqual(first.xyz[0], (0.0, 0.0, 0.0))
        self.assertAlmostEqual(first.xyz[1][0], 0.0)
        self.assertAlmostEqual(first.xyz[1][1], -10.0)
        self.assertEqual(first.lane_id[:2], (101, 101))
        self.assertEqual(first.arc_length[1], 10.0)
        # invalid third point of path 1 is zero-filled, id -1
        second = result.paths[1]
        self.assertFalse(second.valid[2])
        self.assertEqual(second.xyz[2], (0.0, 0.0, 0.0))
        self.assertEqual(second.lane_id[2], -1)

    def test_no_on_route_leaks_into_geometry(self):
        frame = EgoFrame((10.0, 20.0, 3.0), math.pi / 2)
        for path in parse_route_paths(example_raw(), frame).paths:
            self.assertFalse(hasattr(path, "on_route"))

    def test_malformed_lengths_fail(self):
        raw = example_raw()
        raw["path_samples/valid"] = [1, 1, 1]
        with self.assertRaises(ValueError):
            parse_route_paths(raw, EgoFrame((0.0, 0.0, 0.0), 0.0))


if __name__ == "__main__":
    unittest.main()
