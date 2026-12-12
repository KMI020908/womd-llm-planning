"""Offline controller, causal adapter and rollout-denominator checks."""
import ast
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from src.data.womd_dataset import EgoFrame, Prediction, ProtocolConfig
from src.data.waymax_observation import observation_from_simulation
from src.evaluation.controller import ControllerConfig, EgoMotion, commit_plan, control_waypoints, scheduled_replan
from src.evaluation.closed_loop_metrics import summarize_episode, summarize_closed_loop
from src.evaluation.waymax_rollout import RolloutConfig
from test_womd_dataset import example_features

ROOT = Path(__file__).resolve().parents[1]


class FakeTensor:
    """Small list-backed tensor for testing array slicing without NumPy/JAX."""

    def __init__(self, values):
        self.values = deepcopy(values)
        self.shape = (len(values), len(values[0])) if values and isinstance(values[0], list) else (len(values),)

    def __getitem__(self, item):
        rows, cols = item
        return FakeTensor([row[cols] for row in self.values[rows]])

    def tolist(self):
        return deepcopy(self.values)


def fake_simulator(timestep: int = 10):
    """Expose only allowed fields; log trajectory/path/selection flags are absent."""
    raw = example_features()
    trajectory = {}
    for target, source in {"x": "x", "y": "y", "z": "z", "vel_x": "velocity_x", "vel_y": "velocity_y",
                           "yaw": "bbox_yaw", "length": "length", "width": "width", "height": "height", "valid": "valid"}.items():
        rows = [[], []]
        for part, steps in (("past", 10), ("current", 1), ("future", 80)):
            values = raw[f"state/{part}/{source}"]
            for i in range(2):
                rows[i].extend(values[i * steps:(i + 1) * steps])
        trajectory[target] = FakeTensor(rows)
    lights = {}
    for target, source in {"x": "x", "y": "y", "z": "z", "lane_ids": "id", "state": "state", "valid": "valid"}.items():
        rows = [[], []]
        for part, steps in (("past", 10), ("current", 1), ("future", 80)):
            values = raw[f"traffic_light_state/{part}/{source}"]
            for i in range(2):
                rows[i].extend(values[t * 2 + i] for t in range(steps))
        lights[target] = FakeTensor(rows)
    road = {}
    for target, source in {"xyz": "xyz", "dir_xyz": "dir", "ids": "id", "types": "type", "valid": "valid"}.items():
        values = raw[f"roadgraph_samples/{source}"]
        road[target] = FakeTensor([values[i:i + 3] for i in range(0, len(values), 3)]
                                  if source in {"xyz", "dir"} else values)
    return SimpleNamespace(timestep=timestep, sim_trajectory=SimpleNamespace(**trajectory),
        log_traffic_light=SimpleNamespace(**lights), roadgraph_points=SimpleNamespace(**road),
        object_metadata=SimpleNamespace(is_sdc=FakeTensor([True, False]), object_types=FakeTensor([1, 2])))


class ControllerTests(unittest.TestCase):
    def test_straight_and_global_frame_tracking(self):
        times = ProtocolConfig().target_times_s
        pred = Prediction(tuple((2 * t, 0.0) for t in times), (True,) * 50, times)
        frame = EgoFrame((10, 20, 3), math.pi / 2)
        plan = commit_plan(pred, frame, 10)
        for step in range(10, 15):
            motion = EgoMotion(10, 20 + (step - 10) * 0.2, math.pi / 2, 0, 2)
            command = control_waypoints(motion, plan, step)
            self.assertAlmostEqual(command.acceleration, 0)
            self.assertAlmostEqual(command.curvature, 0)

    def test_circle_curvature_and_sign(self):
        times = ProtocolConfig().target_times_s
        for sign in (1, -1):
            points = tuple((10 * math.sin(0.2 * t), sign * 10 * (1 - math.cos(0.2 * t))) for t in times)
            plan = commit_plan(Prediction(points, (True,) * 50, times), EgoFrame((0, 0, 0), 0), 10)
            command = control_waypoints(EgoMotion(0, 0, 0, 2, 0), plan, 10)
            self.assertAlmostEqual(command.curvature, sign / 10)

    def test_limits_stop_and_braking_cannot_reverse(self):
        times = ProtocolConfig().target_times_s
        sharp = commit_plan(Prediction(((0.0, 1.0),) * 50, (True,) * 50, times), EgoFrame((0, 0, 0), 0), 10)
        command = control_waypoints(EgoMotion(0, 0, 0, 0, 0), sharp, 10)
        self.assertEqual(command.acceleration, 2)
        self.assertEqual(command.curvature, 0.2)
        self.assertTrue(command.acceleration_clipped and command.curvature_clipped)
        stopped = commit_plan(Prediction(((0.0, 0.0),) * 50, (True,) * 50, times), EgoFrame((0, 0, 0), 0), 10)
        zero = control_waypoints(EgoMotion(0, 0, 0, 0, 0), stopped, 10)
        self.assertEqual((zero.acceleration, zero.curvature), (0, 0))
        fast = control_waypoints(EgoMotion(0, 0, 0, 10, 0), stopped, 10)
        self.assertEqual(fast.acceleration, -4)
        slow = control_waypoints(EgoMotion(0, 0, 0, 0.01, 0), stopped, 10, ControllerConfig(speed_gain=100))
        self.assertAlmostEqual(0.01 + slow.acceleration * 0.1, 0)

    def test_reverse_and_invalid_predictions_are_explicit_failures(self):
        times = ProtocolConfig().target_times_s
        bad = Prediction(((0.0, 0.0),) * 50, (False,) * 50, times, "invalid_output")
        with self.assertRaises(ValueError):
            commit_plan(bad, EgoFrame((0, 0, 0), 0), 10)
        good = replace(bad, status="ok", valid=(True,) * 50)
        plan = commit_plan(good, EgoFrame((0, 0, 0), 0), 10)
        with self.assertRaisesRegex(ValueError, "Reverse"):
            control_waypoints(EgoMotion(0, 0, 0, -1, 0), plan, 10)
        with self.assertRaises(ValueError):
            control_waypoints(EgoMotion(0, 0, 0, 1, 0), plan, 60)

    def test_replan_schedule_and_config(self):
        self.assertEqual([i for i in range(50) if scheduled_replan(i)], list(range(0, 50, 5)))
        for kwargs in ({"dt": 0.2}, {"max_curvature": -1}, {"speed_gain": float("nan")}):
            with self.assertRaises(ValueError):
                ControllerConfig(**kwargs)
        for kwargs in ({"num_steps": 81}, {"replan_steps": 0}, {"num_steps": True}):
            with self.assertRaises(ValueError):
                RolloutConfig(**kwargs)


class CausalObservationTests(unittest.TestCase):
    def test_reset_axes_without_log_trajectory_or_route(self):
        state = fake_simulator()
        obs, frame = observation_from_simulation(state)
        self.assertEqual(frame.origin_xyz, (10, 20, 3))
        self.assertEqual((len(obs.agents.xyz), len(obs.agents.xyz[0])), (2, 11))
        self.assertEqual(obs.agents.xyz[0][-1], (0, 0, 0))
        self.assertAlmostEqual(obs.lights.xyz[0][0][0], 2)
        self.assertEqual(obs.lights.lane_id[-1], (101, -1))

    def test_future_tail_changes_cannot_affect_current_input(self):
        for t in (10, 21):
            with self.subTest(t=t):
                state = fake_simulator(t)
                before = observation_from_simulation(state)
                for tensor in vars(state.sim_trajectory).values():
                    for row in tensor.values:
                        row[t + 1:] = [float("nan")] * (len(row) - t - 1)
                for tensor in vars(state.log_traffic_light).values():
                    for row in tensor.values:
                        row[t + 1:] = [999999] * (len(row) - t - 1)
                self.assertEqual(observation_from_simulation(state), before)

    def test_simulated_history_not_original_ego_log_is_used(self):
        state = fake_simulator(21)
        state.sim_trajectory.x.values[0][21] = 100
        state.sim_trajectory.yaw.values[0][21] = 0
        state.sim_trajectory.x.values[0][20] = 99
        obs, frame = observation_from_simulation(state)
        self.assertEqual(frame.origin_xyz[0], 100)
        self.assertEqual(obs.agents.xyz[0][-2][0], -1)
        self.assertEqual(obs.agents.bbox_yaw[0][-1], 0)

    def test_invalid_and_unseen_slots_stay_masked(self):
        state = fake_simulator()
        for row in state.sim_trajectory.valid.values[1:]:
            row[:11] = [False] * 11
        state.object_metadata.object_types.values[1] = 999
        obs, _ = observation_from_simulation(state)
        self.assertEqual(obs.agents.object_type[1], 0)
        self.assertEqual(obs.agents.xyz[1][-1], (0, 0, 0))
        with self.assertRaises(ValueError):
            observation_from_simulation(fake_simulator(9))


class ClosedLoopMetricTests(unittest.TestCase):
    def test_missing_coverage_and_partial_rollouts_are_not_full_successes(self):
        row = {"overlap": 0, "offroad": None, "kinematic_infeasibility": 0,
               "log_divergence": 2, "tracking_error_m": 0.1}
        result = summarize_episode([row] * 2, {}, 2, None)
        self.assertTrue(result["completed"])
        self.assertIsNone(result["offroad_any"])
        self.assertFalse(result["completed_without_flagged_events"])
        result = summarize_episode([row], {}, 2, "synthetic failure")
        self.assertFalse(result["completed"])
        self.assertIsNone(result["final_log_divergence_m"])

    def test_failures_and_events_have_explicit_denominators(self):
        step = {"overlap": 0, "offroad": 0, "kinematic_infeasibility": 0,
                "log_divergence": 2, "tracking_error_m": 0.1}
        complete = summarize_episode([step] * 2, {"overlap": 1}, 2, None)
        event = summarize_episode([{**step, "overlap": 1}], {}, 2, "synthetic failure")
        empty = summarize_episode([], {}, 2, "no steps")
        rows = [{"split": "validation", "model_id": "cv", "scenario_key": str(i), **r}
                for i, r in enumerate((complete, event, empty))]
        result = summarize_closed_loop(rows)[0]
        self.assertEqual(result["attempted_scenarios"], 3)
        self.assertEqual(result["completed_scenarios"], 1)
        self.assertEqual(result["overlap_observed_any_count"], 1)
        self.assertEqual(result["overlap_observed_any_n"], 2)
        self.assertEqual(result["overlap_full_horizon_n"], 1)
        self.assertEqual(result["overlap_full_horizon_rate"], 0)
        self.assertEqual(result["mean_log_divergence_m_n"], 1)
        with self.assertRaises(ValueError):
            summarize_closed_loop(rows + rows[:1])


class ClosedLoopNotebookTests(unittest.TestCase):
    def test_standalone_modules_and_syntax(self):
        path = ROOT / "notebooks/03_waymax_closed_loop.ipynb"
        self.assertTrue(path.exists())
        nb = json.loads(path.read_text())
        sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for name in ("src/data/womd_dataset.py", "src/models/kinematic.py", "src/data/waymax_observation.py",
                     "src/evaluation/controller.py", "src/evaluation/closed_loop_metrics.py", "src/evaluation/waymax_rollout.py"):
            source = "\n".join(line for line in (ROOT / name).read_text().splitlines() if not line.startswith("from src.")) + "\n"
            self.assertIn(source, sources)
        for source in sources:
            ast.parse("\n".join(line for line in source.splitlines() if not line.startswith("%pip ")))


if __name__ == "__main__":
    unittest.main()
