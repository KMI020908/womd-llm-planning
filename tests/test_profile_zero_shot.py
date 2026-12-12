"""Offline checks for the five-pair kinematic profile and its piecewise-CTRV decoder."""
import json
import math
import re
import unittest

from src.data.womd_dataset import ProtocolConfig
from src.evaluation.axis_diagnostic import AXIS_CASES, make_axis_observation, score_axis_points
from src.evaluation.hybrid_axis_diagnostic import hybrid_axis_messages
from src.evaluation.named_input_diagnostic import named_input_axis_messages
from src.evaluation.profile_axis_diagnostic import profile_axis_messages, score_profile_points
from src.models.hybrid_zero_shot import predict_speed_curvature
from src.models.profile_zero_shot import (
    PROFILE_STEPS, PROFILE_TIMES_S, NONDEGENERATE_CURVATURE_1PM,
    NONDEGENERATE_SPEED_MPS, ProfileTextPlanner, integrate_profile,
    parse_profile, profile_diagnostics, profile_output_model, profile_output_pattern,
    with_profile_output)
from src.models.zero_shot import SceneTextConfig


class ProfileAxisTests(unittest.TestCase):
    def test_constant_profile_matches_constant_hybrid_output(self):
        for _, vx, vy in AXIS_CASES:
            observation = make_axis_observation(vx, vy)
            speed, curvature = math.hypot(vx, vy), 0.0
            profile = integrate_profile(observation, (speed,) * PROFILE_STEPS,
                                        (curvature,) * PROFILE_STEPS)
            constant = predict_speed_curvature(observation, speed, curvature)
            for first, second in zip(profile.waypoints, constant.waypoints):
                for a, b in zip(first, second):
                    self.assertAlmostEqual(a, b)
            scores = score_axis_points([list(point) for point in profile.waypoints], vx, vy)
            self.assertAlmostEqual(scores['ade_m'], 0.0)

    def test_varying_profile_is_not_constant_and_stays_finite(self):
        observation = make_axis_observation(8.0, 0.0)
        speeds = (8.0, 6.0, 4.0, 2.0, 0.0)
        curvatures = (-0.02, -0.02, 0.0, 0.0, 0.0)
        prediction = integrate_profile(observation, speeds, curvatures)
        self.assertEqual(len(prediction.waypoints), 50)
        self.assertTrue(all(math.isfinite(v) for point in prediction.waypoints for v in point))
        distance = math.dist(prediction.waypoints[0], prediction.waypoints[-1])
        self.assertGreater(distance, 1.0)
        constant = predict_speed_curvature(observation, 8.0, 0.0)
        self.assertGreater(math.dist(prediction.waypoints[-1], constant.waypoints[-1]), 0.1)

    def test_profile_grid_and_config_match_code(self):
        if '__file__' in globals():
            from pathlib import Path as _Path
            config = json.loads((_Path(__file__).resolve().parents[1] /
                                 'configs/axis_profile14b_v1.json').read_text())
        else:
            config = globals()['EXPERIMENT']
        self.assertEqual(list(PROFILE_TIMES_S), config['profile']['times_s'])
        self.assertEqual(PROFILE_STEPS, len(config['profile']['times_s']))
        self.assertEqual(config['profile']['order'], 'v1..v5,k1..k5')
        self.assertEqual(config['profile']['nondegenerate_speed_range_mps'],
                         NONDEGENERATE_SPEED_MPS)
        self.assertEqual(config['profile']['nondegenerate_curvature_range_1pm'],
                         NONDEGENERATE_CURVATURE_1PM)
        if 'cases' in config:
            self.assertEqual(len(config['cases']), 6)
            varying = sum(1 for c in config['cases']
                          if max(c[3]) != min(c[3]) or max(c[4]) != min(c[4]))
            self.assertEqual(varying, 4)

    def test_prompt_replaces_only_output_wording(self):
        observation = make_axis_observation(3, 4)
        previous, _ = named_input_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        hybrid, _ = hybrid_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        current, diagnostics = profile_axis_messages(
            observation, SceneTextConfig(), 'motion_v3')
        self.assertEqual(previous[1], current[1])
        self.assertEqual(hybrid[1]['content'], current[1]['content'])
        self.assertIn('"profile"', current[0]['content'])
        self.assertIn('fixed times 1,2,3,4,5 seconds', current[0]['content'])
        self.assertNotIn('"speed_mps"', current[0]['content'])
        self.assertNotIn('"curvature_1pm"', current[0]['content'])
        self.assertEqual(diagnostics['output_representation'], 'speed_curvature_profile_v1')

    def test_varying_case_replaces_constant_calibration(self):
        observation = make_axis_observation(8.0, 0.0)
        speeds, curvatures = (8.0, 6.0, 4.0, 2.0, 0.0), (0.0,) * 5
        varying, _ = profile_axis_messages(
            observation, SceneTextConfig(), 'motion_v3', 'brake_to_stop')
        content = varying[0]['content']
        self.assertIn('stopped vehicle blocks your lane', content)
        self.assertIn('Choose the five speeds and five curvatures yourself', content)
        self.assertNotIn('continues unchanged', content)
        self.assertNotIn('Follow the prescribed motion exactly', content)
        self.assertNotIn('speeds 8, 6, 4, 2, 0', content)
        constant, _ = profile_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        self.assertIn('continues unchanged', constant[0]['content'])

    def test_regex_requires_exact_ten_numbers(self):
        good = '{"profile":[8.0,6.0,4.0,2.0,0.0,0.0,0.0,-0.001,0.0,0.0]}'
        self.assertIsNotNone(re.fullmatch(profile_output_pattern(), good))
        for bad in ('{"profile":[1,2,3]}', '{"profile":' + ','.join(['1'] * 11) + '}',
                    '{"v":[1,2,3,4,5,0,0,0,0,0]}', good + ' extra'):
            self.assertIsNone(re.fullmatch(profile_output_pattern(), bad))

    def test_partial_or_invalid_profile_is_never_repaired(self):
        try:
            profile_output_model()
        except ImportError:
            self.skipTest('Pydantic is an optional runtime dependency')
        planner = object.__new__(ProfileTextPlanner)
        planner._motion_observation = make_axis_observation(3, 4)
        planner.last_metadata = {}
        good = '{"profile":[5,5,5,5,5,0,0,0,0,0]}'
        prediction, reason = planner.parse_output(good, ProtocolConfig())
        self.assertEqual(prediction.status, 'ok', reason)
        self.assertAlmostEqual(prediction.waypoints[-1][0], 15.0)
        self.assertAlmostEqual(prediction.waypoints[-1][1], 20.0)
        for bad in (good[:-3], '{"profile":[-1,5,5,5,5,0,0,0,0,0]}',
                    '{"profile":[1,2,3,4,5,0,0,0,0,0],"x":1}', good + ' extra'):
            prediction, reason = planner.parse_output(bad, ProtocolConfig())
            self.assertEqual(prediction.status, 'invalid_output')
            self.assertFalse(any(prediction.valid))
            self.assertEqual(reason, 'schema_validation_failed')

    def test_pydantic_rejects_invalid_numbers(self):
        try:
            model = profile_output_model()
        except ImportError:
            self.skipTest('Pydantic is an optional runtime dependency')
        for values in ([True] + [0] * 9, ['5'] + [0] * 9,
                       [float('nan')] + [0] * 9, [1] * 9 + [float('inf')],
                       [-0.01] + [0] * 9, [1] * 11):
            with self.subTest(values=values), self.assertRaises(ValueError):
                model.model_validate_json(json.dumps({'profile': values}))

    def test_non_degeneracy_detects_five_copies(self):
        self.assertFalse(profile_diagnostics((5.0,) * 5, (0.0,) * 5)['profile_non_degenerate'])
        self.assertTrue(profile_diagnostics((8.0, 6.0, 4.0, 2.0, 0.0),
                                            (0.0,) * 5)['profile_non_degenerate'])
        self.assertTrue(profile_diagnostics((5.0,) * 5,
                                            (-0.01, 0, 0, 0, 0))['profile_non_degenerate'])

    def test_reference_scorer_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            score_profile_points([(0.0, 0.0)] * 49, tuple((0.0, 0.0) for _ in range(50)))
        scores = score_profile_points([(0.0, 0.0)] * 50, tuple((0.0, 0.0) for _ in range(50)))
        self.assertTrue(scores['within_tolerance'])
        self.assertAlmostEqual(scores['ade_m'], 0.0)
