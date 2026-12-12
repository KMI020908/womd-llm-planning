"""Run offline checks with python3 -m unittest discover -s tests -v."""
import ast
import importlib.util
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "src/data/womd_eda.py"
spec = importlib.util.spec_from_file_location("womd_eda", HELPER)
eda = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eda)


class ShapeTests(unittest.TestCase):
    def test_state_axes(self):
        self.assertEqual(eda.feature_shape("state/past/x", 1280, 128), (128, 10))
        self.assertEqual(eda.feature_shape("state/future/valid", 10240, 128), (128, 80))
        self.assertEqual(eda.feature_shape("state/id", 128, 128), (128,))

    def test_lights_have_time_first(self):
        self.assertEqual(eda.feature_shape("traffic_light_state/past/state", 160, 128), (10, 16))
        self.assertEqual(eda.feature_shape("traffic_light_state/past/timestamp_micros", 10, 128), (10,))

    def test_roadgraph_axes(self):
        self.assertEqual(eda.feature_shape("roadgraph_samples/xyz", 90000, 128), (30000, 3))
        self.assertEqual(eda.feature_shape("roadgraph_samples/valid", 30000, 128), (30000, 1))

    def test_malformed_shapes_fail(self):
        for key, count in [("state/future/x", 128), ("roadgraph_samples/xyz", 5),
                           ("traffic_light_state/past/state", 13)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                eda.feature_shape(key, count, 128)

    def test_unknown_fields_remain_flat(self):
        self.assertEqual(eda.feature_shape("path_samples/xyz", 108000, 128), (108000,))


class CoordinateTests(unittest.TestCase):
    def test_forward_and_left_at_ninety_degrees(self):
        local = eda.global_to_local([(10, 22), (7, 20)], (10, 20), math.pi / 2)
        for actual, expected in zip(local, [(2, 0), (0, 3)]):
            for a, b in zip(actual, expected):
                self.assertAlmostEqual(a, b)

    def test_current_pose_maps_to_zero(self):
        self.assertEqual(eda.global_to_local([(12, -3)], (12, -3), 1.7), [(0, 0)])

    def test_roundtrip_arbitrary_heading(self):
        points = [(2.5, -1.8), (-100, 10), (0, 0)]
        result = eda.local_to_global(eda.global_to_local(points, (17, -8), -0.61), (17, -8), -0.61)
        for actual, expected in zip(result, points):
            for a, b in zip(actual, expected):
                self.assertAlmostEqual(a, b)


class BoundaryTests(unittest.TestCase):
    def test_future_mutations_cannot_change_observation(self):
        features = {"state/past/x": [[1]], "state/current/x": [[2]],
                    "state/future/x": [[3]], "traffic_light_state/future/state": [[6]],
                    "roadgraph_samples/xyz": [[0, 0, 0]], "path_samples/xyz": [[9]],
                    "state/tracks_to_predict": [1], "state/objects_of_interest": [1],
                    "state/is_sdc": [1], "state/type": [1], "state/id": [42]}
        observation, target = eda.split_observation_target(features)
        self.assertEqual(set(observation), {"state/past/x", "state/current/x", "roadgraph_samples/xyz", "state/is_sdc", "state/type"})
        self.assertEqual(target, {"state/future/x": [[3]]})
        features["state/future/x"][0][0] = 999
        self.assertEqual(observation, eda.split_observation_target(features)[0])
        self.assertEqual(target["state/future/x"], [[3]])

    def test_split_does_not_alias_source(self):
        features = {"state/current/x": [[1]]}
        observation, _ = eda.split_observation_target(features)
        observation["state/current/x"][0][0] = 5
        self.assertEqual(features["state/current/x"], [[1]])


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = json.loads((ROOT / "notebooks/00_womd_access_eda.ipynb").read_text())

    def test_all_python_cells_compile(self):
        for cell in self.nb["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                # IPython handles %pip; validate every ordinary Python line.
                source = "\n".join(line for line in source.splitlines() if not line.startswith("%pip "))
                with self.subTest(cell=cell["id"]):
                    ast.parse(source)

    def test_notebook_is_standalone_and_helpers_match(self):
        sources = ["".join(c["source"]) for c in self.nb["cells"] if c["cell_type"] == "code"]
        self.assertIn(HELPER.read_text().strip() + "\n", sources)
        ids = [c["id"] for c in self.nb["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in self.nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
