"""Offline checks for compact support-point generation and deterministic decoding."""
from copy import deepcopy
import json
import math
import re
import unittest

from tests.test_womd_dataset import example_features
from src.data.womd_dataset import Prediction, ProtocolConfig, build_observation
from src.evaluation.axis_diagnostic import AXIS_CASES, make_axis_observation, score_axis_points
from src.evaluation.coarse_axis_diagnostic import coarse_axis_messages, run_coarse_axis_case
from src.evaluation.named_input_diagnostic import named_input_axis_messages
from src.models.coarse_zero_shot import (
    SUPPORT_POINTS, CoarseTextPlanner, coarse_output_model, coarse_output_pattern,
    interpolate_support_points, with_coarse_output)
from src.models.hf_zero_shot import GenerationConfig
from src.models.named_zero_shot import NamedTextPlanner
from src.models.zero_shot import SceneTextConfig


def support_coordinates(vx: float, vy: float, support_points: int = SUPPORT_POINTS) -> list[float]:
    """Exact constant-velocity support coordinates; test-only, never planner input."""
    return [value for index in range(1, support_points + 1)
            for value in (vx * index * 5 / support_points, vy * index * 5 / support_points)]


class CoarseAxisTests(unittest.TestCase):
    def test_constant_velocity_is_exact_for_every_axis_case(self):
        for _, vx, vy in AXIS_CASES:
            points = interpolate_support_points(support_coordinates(vx, vy))
            scores = score_axis_points([list(point) for point in points], vx, vy)
            self.assertAlmostEqual(scores['ade_m'], 0.0)
            self.assertAlmostEqual(scores['fde_5s_m'], 0.0)

    def test_piecewise_linear_decoder_has_fixed_origin_and_midpoints(self):
        coordinates = [10, 0, 10, 10, 0, 10, 0, 0, 10, 0]
        points = interpolate_support_points(coordinates, support_points=5)
        self.assertEqual(len(points), 50)
        self.assertEqual(points[4], (5.0, 0.0))
        self.assertEqual(points[9], (10.0, 0.0))
        self.assertEqual(points[14], (10.0, 5.0))
        self.assertEqual(points[-1], (10.0, 0.0))
        with self.assertRaises(ValueError):
            interpolate_support_points(coordinates, support_points=3)
        with self.assertRaises(ValueError):
            interpolate_support_points(coordinates[:-1], support_points=5)
        with self.assertRaises(ValueError):
            interpolate_support_points([True] * 10, support_points=5)

    def test_axis_prompt_changes_only_output_not_input_or_calibration(self):
        observation = make_axis_observation(3, 4)
        previous, _ = named_input_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        current, _ = coarse_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        self.assertEqual(previous[1], current[1])
        self.assertEqual(current[0], with_coarse_output(previous)[0])
        self.assertIn('velocity vector continues unchanged', current[0]['content'])
        self.assertIn('exactly 20 numbers', current[0]['content'])
        self.assertIn('0.5,1.0,1.5,...,5.0', current[0]['content'])
        self.assertNotIn('first output point is the position 0.1 seconds', current[0]['content'])
        self.assertNotIn('Fifty [0,0] positions', current[0]['content'])

    def test_regex_requires_twenty_numbers_and_no_timestamps(self):
        encode = lambda values: json.dumps({'points': values}, separators=(',', ':'))
        good = support_coordinates(1.23, -0.45)
        self.assertIsNotNone(re.fullmatch(coarse_output_pattern(), encode(good)))
        for count in (18, 22):
            self.assertIsNone(re.fullmatch(coarse_output_pattern(), encode((good * 2)[:count])))
        self.assertIsNone(re.fullmatch(coarse_output_pattern(), encode(['0'] * 20)))
        named = json.dumps({'points': [{'t': 0.5, 'x': 0, 'y': 0}] * 10}, separators=(',', ':'))
        self.assertIsNone(re.fullmatch(coarse_output_pattern(), named))

    def test_complete_output_is_interpolated_but_partial_output_is_not_repaired(self):
        try:
            coarse_output_model()
        except ImportError:
            self.skipTest('Pydantic is an optional runtime dependency')
        planner = object.__new__(CoarseTextPlanner)
        good = json.dumps({'points': support_coordinates(3, 4)})
        prediction, reason = planner.parse_output(good, ProtocolConfig())
        self.assertEqual(prediction.status, 'ok', reason)
        first = prediction.waypoints[0]
        self.assertAlmostEqual(first[0], 0.3)
        self.assertAlmostEqual(first[1], 0.4)
        self.assertEqual(prediction.waypoints[-1], (15.0, 20.0))
        for bad in (good[:-3], json.dumps({'points': [0] * 18}),
                    json.dumps({'points': [0] * 22}), good + ' extra'):
            prediction, reason = planner.parse_output(bad, ProtocolConfig())
            self.assertEqual(prediction.status, 'invalid_output')
            self.assertFalse(any(prediction.valid))
            self.assertEqual(reason, 'schema_validation_failed')

    def test_pydantic_rejects_nonfinite_and_coerced_values(self):
        try:
            model = coarse_output_model()
        except ImportError:
            self.skipTest('Pydantic is an optional runtime dependency')
        for value in (True, '0', float('nan'), float('inf')):
            coordinates = [0.0] * 20
            coordinates[0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                model.model_validate_json(json.dumps({'points': coordinates}))
        with self.assertRaises(ValueError):
            model.model_validate_json(json.dumps({'points': [0.0] * 20, 'extra': 1}))

    def test_token_cap_without_eos_is_invalid_even_if_parser_could_finish(self):
        from types import SimpleNamespace
        import hashlib

        class Inputs(dict):
            def __init__(self):
                super().__init__()
                self.input_ids = SimpleNamespace(shape=(1, 1))
            def to(self, _device):
                return self

        class Tokenizer:
            eos_token_id = 0
            def apply_chat_template(self, messages, **kwargs):
                return json.dumps(messages)
            def __call__(self, _rendered, **kwargs):
                return Inputs()
            def decode(self, _tokens, **kwargs):
                return json.dumps({'points': [0.0] * 20})

        class Output:
            def __getitem__(self, _key):
                return [1]

        class InferenceMode:
            def __enter__(self):
                return None
            def __exit__(self, *args):
                return False

        planner = object.__new__(CoarseTextPlanner)
        planner.generation = GenerationConfig(max_new_tokens=1, prompt_revision='motion_v3')
        planner.scene = SceneTextConfig()
        planner.tokenizer = Tokenizer()
        planner.model = SimpleNamespace(generate=lambda **kwargs: Output())
        planner.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None),
                                        inference_mode=lambda: InferenceMode())
        def constraint():
            planner.last_metadata['output_pattern_sha256'] = hashlib.sha256(
                coarse_output_pattern().encode()).hexdigest()
            return {}
        planner.output_constraint = constraint
        valid = Prediction(((0.0, 0.0),) * 50, (True,) * 50, ProtocolConfig().target_times_s)
        planner.parse_output = lambda _raw, _config: (valid, None)
        record = run_coarse_axis_case(planner, 'stationary', 0.0, 0.0)
        self.assertEqual(record['status'], 'invalid_output')
        self.assertEqual(record['failure_reason'], 'output_token_limit')
        self.assertNotIn('points', record)


class CoarseWomdTests(unittest.TestCase):
    def test_real_request_preserves_v4_input_and_excludes_calibration(self):
        observation = build_observation(example_features())[0]
        previous = object.__new__(NamedTextPlanner)
        previous.generation = GenerationConfig(prompt_revision='motion_v3')
        previous.scene = SceneTextConfig()
        planner = object.__new__(CoarseTextPlanner)
        planner.generation = GenerationConfig(prompt_revision='motion_v3')
        planner.scene = SceneTextConfig()
        old_messages, _ = previous.build_messages(observation)
        messages, diagnostics = planner.build_messages(observation)
        self.assertEqual(messages[1], old_messages[1])
        self.assertEqual(messages[0], with_coarse_output(old_messages)[0])
        self.assertNotIn('synthetic coordinate-calibration task', messages[0]['content'])
        self.assertEqual(diagnostics['input_representation'], 'womd_text_named_ego_v1')
        self.assertEqual(diagnostics['output_representation'], 'flat_support_xy_v1')
        self.assertEqual(diagnostics['support_points'], 10)

    def test_future_mutation_cannot_change_coarse_real_request(self):
        raw = example_features()
        changed = deepcopy(raw)
        for key in changed:
            if key.startswith('state/future/'):
                changed[key] = [99999] * len(changed[key])
        planner = object.__new__(CoarseTextPlanner)
        planner.generation = GenerationConfig(prompt_revision='motion_v3')
        planner.scene = SceneTextConfig()
        self.assertEqual(planner.build_messages(build_observation(raw)[0]),
                         planner.build_messages(build_observation(changed)[0]))
