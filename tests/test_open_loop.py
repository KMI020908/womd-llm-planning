"""Analytic kinematic trajectories and hand-calculated mask-aware metric checks."""
import ast
from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from src.data.womd_dataset import build_observation, iter_samples, Prediction, ProtocolConfig, Target
from src.models.kinematic import estimate_turn_rate, predict_cv, predict_ctrv
from src.evaluation.open_loop import evaluate_sample, paired_ade_rows, score_prediction, summarize_rows
from test_womd_dataset import example_features

ROOT = Path(__file__).resolve().parents[1]


def motion_observation(omega: float = 0.0, velocity: tuple = (4.0, 0.0)):
    """Create an ego observation with analytic wrapped body headings and current velocity."""
    obs, _ = build_observation(example_features())
    angles = tuple(math.atan2(math.sin(omega * t), math.cos(omega * t)) for t in obs.history_times_s)
    agent = replace(obs.agents, bbox_yaw=(angles, obs.agents.bbox_yaw[1]),
                    velocity_xy=((velocity,) * 11, obs.agents.velocity_xy[1]))
    return replace(obs, agents=agent)


class KinematicTests(unittest.TestCase):
    def test_cv_linear_and_reverse_with_lateral_velocity(self):
        obs = motion_observation(velocity=(-3.0, 1.5))
        pred = predict_cv(obs)
        self.assertEqual(pred.waypoints[0], (-0.30000000000000004, 0.15000000000000002))
        self.assertEqual(pred.waypoints[-1], (-15.0, 7.5))
        self.assertEqual(pred.times_s, ProtocolConfig().target_times_s)

    def test_ctrv_circle_positive_and_negative_turn(self):
        for omega in (0.2, -0.2):
            with self.subTest(omega=omega):
                obs = motion_observation(omega)
                self.assertAlmostEqual(estimate_turn_rate(obs).radians_per_second, omega)
                pred = predict_ctrv(obs)
                for t, (x, y) in zip(pred.times_s, pred.waypoints):
                    self.assertAlmostEqual(x, 4 / omega * math.sin(omega * t))
                    self.assertAlmostEqual(y, 4 / omega * (1 - math.cos(omega * t)))

    def test_zero_tiny_turn_and_stationary(self):
        obs = motion_observation(0.0, (3, -2))
        self.assertEqual(predict_ctrv(obs), predict_cv(obs))
        tiny = predict_ctrv(motion_observation(1e-12, (3, -2)))
        for p, q in zip(tiny.waypoints, predict_cv(obs).waypoints):
            for a, b in zip(p, q):
                self.assertAlmostEqual(a, b, places=9)
        self.assertTrue(all(xy == (0, 0) for xy in predict_ctrv(motion_observation(0.3, (0, 0))).waypoints))

    def test_wrap_and_missing_history(self):
        obs = motion_observation(3.5)
        self.assertAlmostEqual(estimate_turn_rate(obs).radians_per_second, 3.5)
        angles = (float("nan"),) * 10 + (0.0,)
        agent = replace(obs.agents, valid=((False,) * 10 + (True,), obs.agents.valid[1]),
                        bbox_yaw=(angles, obs.agents.bbox_yaw[1]))
        sparse = replace(obs, agents=agent)
        self.assertTrue(estimate_turn_rate(sparse).fallback_to_cv)
        self.assertEqual(predict_ctrv(sparse), predict_cv(sparse))
        agent = replace(agent, valid=((True,) + (False,) * 9 + (True,), obs.agents.valid[1]),
                        bbox_yaw=((-0.2,) + (float("nan"),) * 9 + (0.0,), obs.agents.bbox_yaw[1]))
        self.assertAlmostEqual(estimate_turn_rate(replace(obs, agents=agent)).radians_per_second, 0.2)

    def test_future_cannot_change_either_prediction(self):
        raw = example_features()
        obs, _ = build_observation(raw)
        before = (predict_cv(obs), predict_ctrv(obs))
        for key in list(raw):
            if "/future/" in key:
                raw[key] = [999] * len(raw[key])
        raw["path_samples/xyz"] = [1e9]
        after_obs, _ = build_observation(raw)
        self.assertEqual(before, (predict_cv(after_obs), predict_ctrv(after_obs)))


class MetricTests(unittest.TestCase):
    def test_three_four_five_error_and_masked_fixed_endpoint(self):
        times = ProtocolConfig().target_times_s
        target = Target(((0.0, 0.0),) * 50, (True,) * 50, times)
        prediction = Prediction(((3.0, 4.0),) * 50, (True,) * 50, times)
        metrics = score_prediction(prediction, target)
        for name in ("ade_m", "fde_5s_m", "l2_1s_m", "l2_3s_m", "l2_5s_m"):
            self.assertEqual(metrics[name], 5)
        target = replace(target, valid=(True,) * 49 + (False,))
        metrics = score_prediction(prediction, target)
        self.assertEqual(metrics["ade_m"], 5)
        self.assertIsNone(metrics["fde_5s_m"])
        self.assertIsNone(metrics["l2_5s_m"])
        self.assertEqual(metrics["l2_3s_m"], 5)

    def test_invalid_and_empty_target_are_not_zero_error(self):
        times = ProtocolConfig().target_times_s
        target = Target(((0.0, 0.0),) * 50, (True,) * 50, times)
        bad = Prediction(((0.0, 0.0),) * 50, (False,) * 50, times, "invalid_output")
        self.assertIsNone(score_prediction(bad, target)["ade_m"])
        ok = Prediction(((0.0, 0.0),) * 50, (True,) * 50, times)
        empty = replace(target, valid=(False,) * 50)
        metrics = score_prediction(ok, empty)
        self.assertIsNone(metrics["ade_m"])
        self.assertEqual(metrics["target_valid_points"], 0)
        with self.assertRaises(ValueError):
            score_prediction(Prediction(((0.0, 0.0),), (True,), (0.1,)), target)

    def test_scenario_weighting_and_failure_denominators(self):
        times = ProtocolConfig().target_times_s
        prediction = Prediction(((1.0, 0.0),) * 50, (True,) * 50, times)
        short = Target(((0.0, 0.0),) * 50, (True,) + (False,) * 49, times)
        long = Target(((10.0, 0.0),) * 50, (True,) * 50, times)
        rows = []
        for key, target in (("short", short), ("long", long)):
            rows.append({"split": "validation", "model_id": "cv", "scenario_key": key,
                         **score_prediction(prediction, target), "latency_ms": 1.0})
        invalid = Prediction(((0.0, 0.0),) * 50, (False,) * 50, times, "invalid_output")
        rows.append({"split": "validation", "model_id": "cv", "scenario_key": "failed",
                     **score_prediction(invalid, long), "latency_ms": None})
        summary = summarize_rows(rows)[0]
        self.assertEqual(summary["ade_m"], 5)  # (1 + 9)/2, not weighted by 1 vs 50 target points
        self.assertEqual(summary["ade_m_n"], 2)
        self.assertEqual(summary["fde_5s_m_n"], 1)
        self.assertAlmostEqual(summary["invalid_output_rate"], 1 / 3)
        with self.assertRaises(ValueError):
            summarize_rows(rows + rows[:1])

    def test_pairing_requires_identical_attempts(self):
        base = {"split": "validation", "scenario_key": "a", "target_valid_points": 50, "target_mask_sha256": "same"}
        rows = [{**base, "model_id": "cv", "ade_m": 3}, {**base, "model_id": "ctrv", "ade_m": 1}]
        self.assertEqual(paired_ade_rows(rows)[0]["ade_cv_minus_ctrv_m"], 2)
        with self.assertRaises(ValueError):
            paired_ade_rows(rows[:1])
        rows[1]["target_mask_sha256"] = "different"
        with self.assertRaises(ValueError):
            paired_ade_rows(rows)

    def test_evaluator_retains_contract_failure_and_surfaces_programming_errors(self):
        sample = next(iter_samples([example_features()], "validation"))

        def numeric_failure(observation, config):
            raise ValueError("synthetic numeric failure")

        row, pred = evaluate_sample(sample, "cv", numeric_failure)
        self.assertEqual(row["prediction_status"], "invalid_output")
        self.assertIsNone(row["ade_m"])
        self.assertIsNone(row["latency_ms"])
        self.assertEqual(pred.status, "invalid_output")

        def programming_error(observation, config):
            raise RuntimeError("unexpected defect")

        with self.assertRaises(RuntimeError):
            evaluate_sample(sample, "cv", programming_error)
        with self.assertRaises(ValueError):
            evaluate_sample(sample, "cv", predict_cv, timing_repeats=0)


class BaselineNotebookTests(unittest.TestCase):
    def test_notebook_code_matches_modules_and_compiles(self):
        path = ROOT / "notebooks/02_open_loop_baselines.ipynb"
        self.assertTrue(path.exists())
        nb = json.loads(path.read_text())
        sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for module in ("src/data/womd_dataset.py", "src/models/kinematic.py", "src/evaluation/open_loop.py"):
            text = (ROOT / module).read_text()
            embedded = "\n".join(line for line in text.splitlines() if not line.startswith("from src.")) + "\n"
            self.assertIn(embedded, sources)
        for source in sources:
            ast.parse("\n".join(line for line in source.splitlines() if not line.startswith("%pip ")))


if __name__ == "__main__":
    unittest.main()
