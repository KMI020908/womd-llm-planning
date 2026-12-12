"""Offline contract checks; no TensorFlow or WOMD download required."""
import ast
from copy import deepcopy
from dataclasses import FrozenInstanceError
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src/data/womd_dataset.py"
spec = importlib.util.spec_from_file_location("womd_dataset", MODULE)
api = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = api
spec.loader.exec_module(api)


def example_features(identity: bytes = b"synthetic-a") -> dict:
    """Construct a tiny flat TFExample-like scene with known geometry."""
    raw = {"scenario/id": [identity], "state/is_sdc": [1, 0], "state/type": [1.0, 2.0]}
    for part, steps, start in (("past", 10, -10), ("current", 1, 0), ("future", 80, 1)):
        raw[f"state/{part}/valid"] = [1] * (2 * steps)
        raw[f"state/{part}/timestamp_micros"] = [10_000_000 + (start + t) * 100_000
                                                for _ in range(2) for t in range(steps)]
        for f, vals in {"x": (10, 7), "y": (20, 20), "z": (3, 3),
                        "velocity_x": (0, 0), "velocity_y": (2, 1),
                        "bbox_yaw": (math.pi / 2, math.pi / 2),
                        "vel_yaw": (math.pi / 2, math.pi / 2),
                        "length": (4, 0.5), "width": (2, 0.5), "height": (1.5, 1.8)}.items():
            raw[f"state/{part}/{f}"] = [value for value in vals for _ in range(steps)]
        for f, values in {"valid": [1, 0], "x": [10, -1], "y": [22, -1],
                          "z": [3, -1], "id": [101, -1], "state": [6, -1]}.items():
            raw[f"traffic_light_state/{part}/{f}"] = values * steps
    raw.update({"roadgraph_samples/xyz": [10, 22, 3, -1, -1, -1],
                "roadgraph_samples/dir": [0, 1, 0, -1, -1, -1],
                "roadgraph_samples/id": [101, -1], "roadgraph_samples/type": [2, -1],
                "roadgraph_samples/valid": [1, 0]})
    return raw


class ObservationTests(unittest.TestCase):
    def test_axes_and_known_rotations(self):
        obs, frame = api.build_observation(example_features())
        self.assertEqual((len(obs.agents.xyz), len(obs.agents.xyz[0]), len(obs.agents.xyz[0][0])), (2, 11, 3))
        self.assertEqual(obs.agents.xyz[0][-1], (0, 0, 0))
        self.assertAlmostEqual(obs.agents.xyz[1][-1][1], 3)
        self.assertAlmostEqual(obs.agents.velocity_xy[0][-1][0], 2)
        self.assertAlmostEqual(obs.roadgraph.xyz[0][0], 2)
        self.assertAlmostEqual(obs.roadgraph.direction[0][0], 1)
        self.assertEqual((len(obs.lights.xyz), len(obs.lights.xyz[0])), (11, 2))
        self.assertEqual(obs.lights.lane_id[0], (101, -1))
        self.assertAlmostEqual(obs.lights.xyz[0][0][0], 2)
        self.assertAlmostEqual(obs.agents.bbox_yaw[0][-1], 0)
        self.assertEqual(frame.to_global((0, 0)), (10, 20))

    def test_future_and_unverified_metadata_are_unnecessary(self):
        raw = example_features()
        expected, _ = api.build_observation(raw)
        for key in list(raw):
            if "/future/" in key or key == "scenario/id":
                del raw[key]
        raw.update({"state/id": [999, 888], "state/tracks_to_predict": [1, 1],
                    "state/objects_of_interest": [1, 1], "path_samples/xyz": [999]})
        self.assertEqual(api.build_observation(raw)[0], expected)
        raw["state/future/x"] = [float("nan")]
        raw["traffic_light_state/future/state"] = [999]
        self.assertEqual(api.build_observation(raw)[0], expected)

    def test_invalid_values_are_sanitized_without_future_selection(self):
        raw = example_features()
        raw["state/past/valid"][10:] = [0] * 10
        for f in ("x", "y", "z", "velocity_x", "velocity_y", "bbox_yaw", "vel_yaw", "length", "width", "height"):
            raw[f"state/past/{f}"][10:] = [float("nan")] * 10
        obs, _ = api.build_observation(raw)
        self.assertEqual(obs.agents.xyz[1][0], (0, 0, 0))
        self.assertEqual(obs.agents.velocity_xy[1][0], (0, 0))
        self.assertFalse(obs.agents.valid[1][0])
        self.assertTrue(obs.agents.valid[1][-1])

    def test_sdc_masks_and_shapes_fail_fast(self):
        cases = [("state/is_sdc", [0, 0]), ("state/is_sdc", [1, 1]),
                 ("state/current/valid", [0, 1]), ("state/current/valid", [2, 1]),
                 ("state/current/x", [10]), ("state/current/x", [float("nan"), 7])]
        for key, value in cases:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                raw = example_features(); raw[key] = value
                api.build_observation(raw)

    def test_current_frame_and_time_grid_ignore_future(self):
        raw = example_features()
        _, frame = api.build_observation(raw)
        raw["state/future/x"] = [1e9] * 160
        self.assertEqual(api.build_observation(raw)[1], frame)
        # Raw timestamps are advisory; the fixed nominal grid is part of the contract.
        raw["state/past/timestamp_micros"][0] += 100_000
        self.assertEqual(api.build_observation(raw)[1], frame)

    def test_non_ego_history_timestamp_is_not_used(self):
        raw = example_features()
        raw["state/past/timestamp_micros"][10:] = [0] * 10
        self.assertEqual(api.build_observation(raw)[0], api.build_observation(example_features())[0])

    def test_samples_do_not_alias_raw_values(self):
        raw = example_features()
        obs, _ = api.build_observation(raw)
        saved = deepcopy(obs)
        raw["state/current/x"][0] = 777
        self.assertEqual(obs, saved)
        with self.assertRaises(FrozenInstanceError):
            obs.ego_index = 1
        with self.assertRaises(TypeError):
            obs.agents.xyz[0][0][0] = 3


class TargetAndLoaderTests(unittest.TestCase):
    def test_target_horizon_masks_and_no_current_point(self):
        raw = example_features()
        raw["state/future/y"][:80] = [20 + 0.2 * i for i in range(1, 81)]
        raw["state/future/valid"][1] = 0
        raw["state/future/x"][1] = float("nan")
        sample = next(api.iter_samples([raw], "training"))
        self.assertEqual(len(sample.target.waypoints), 50)
        self.assertEqual((sample.target.times_s[0], sample.target.times_s[-1]), (0.1, 5))
        self.assertAlmostEqual(sample.target.waypoints[0][0], 0.2)
        self.assertEqual(sample.target.waypoints[1], (0, 0))
        self.assertFalse(sample.target.valid[1])

    def test_reproducible_lazy_loader_and_split_checks(self):
        records = [example_features(b"a"), example_features(b"b")]
        a = list(api.iter_samples(records, "training"))
        self.assertEqual(a, list(api.iter_samples(records, "training")))
        self.assertEqual([s.context.record_index for s in a], [0, 1])
        with self.assertRaises(ValueError):
            list(api.iter_samples([records[0], records[0]], "training"))
        with self.assertRaises(ValueError):
            api.assert_disjoint_splits([a[0].context.scenario_key], [a[0].context.scenario_key])
        api.assert_disjoint_splits([a[0].context.scenario_key], [a[1].context.scenario_key])
        with self.assertRaises(ValueError):
            list(api.iter_samples(records, "test"))

    def test_contract_rejects_bad_predictions_and_horizons(self):
        good = api.Prediction(((0.0, 0.0),), (True,), (0.1,))
        self.assertEqual(good.status, "ok")
        api.Prediction(((0.0, 0.0),), (False,), (0.1,), "invalid_output")
        for args in [(((float("nan"), 0),), (True,), (0.1,)),
                     (((0, 0),), (True,), (0.0,)), (((0, 0),), (False,), (0.1,)),
                     (((0, 0),), (True,), (1.0,)), ([(0, 0)], (True,), (0.1,)),
                     (((0, 0),), (True,), (0.1,), "invalid_output")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                api.Prediction(*args)
        for horizon in (0, 81, 1.5, True):
            with self.assertRaises(ValueError):
                api.ProtocolConfig(horizon)

    def test_raw_target_timestamp_does_not_change_fixed_grid(self):
        raw = example_features()
        raw["state/future/timestamp_micros"][0] += 100_000
        sample = next(api.iter_samples([raw], "training"))
        self.assertEqual(sample.target.times_s, api.ProtocolConfig().target_times_s)


class DatasetNotebookTests(unittest.TestCase):
    def test_standalone_notebook_and_syntax(self):
        notebook = ROOT / "notebooks/01_dataset_api.ipynb"
        self.assertTrue(notebook.exists())
        nb = json.loads(notebook.read_text())
        sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertIn(MODULE.read_text(), sources)
        for source in sources:
            ast.parse("\n".join(line for line in source.splitlines() if not line.startswith("%pip ")))


if __name__ == "__main__":
    unittest.main()
