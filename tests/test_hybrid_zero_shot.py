"""Offline checks for hybrid speed/curvature output and deterministic generation."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import unittest

from tests.test_womd_dataset import example_features
from src.data.womd_dataset import Prediction, ProtocolConfig, build_observation
from src.evaluation.axis_diagnostic import AXIS_CASES, make_axis_observation, score_axis_points
from src.evaluation.hybrid_axis_diagnostic import hybrid_axis_messages, run_hybrid_axis_case
from src.evaluation.named_input_diagnostic import named_input_axis_messages
from src.models.hf_zero_shot import GenerationConfig
from src.models.hybrid_zero_shot import (
    INPUT_TRIM_LADDER, BudgetedHybridTextPlanner, HybridTextPlanner,
    hybrid_output_model, hybrid_output_pattern, predict_speed_curvature,
    with_hybrid_output)
from src.models.kinematic import estimate_turn_rate, predict_ctrv
from src.models.named_zero_shot import NamedTextPlanner
from src.models.zero_shot import SceneTextConfig


class HybridAxisTests(unittest.TestCase):
    def test_constant_velocity_is_exact_for_every_axis_case(self):
        for _, vx, vy in AXIS_CASES:
            observation = make_axis_observation(vx, vy)
            prediction = predict_speed_curvature(observation, math.hypot(vx, vy), 0.0)
            scores = score_axis_points([list(point) for point in prediction.waypoints], vx, vy)
            self.assertAlmostEqual(scores['ade_m'], 0.0)
            self.assertAlmostEqual(scores['fde_5s_m'], 0.0)

    def test_generator_matches_ctrv_and_handles_stationary_curvature(self):
        from dataclasses import replace
        observation = make_axis_observation(3.0, 4.0)
        agents = replace(observation.agents, bbox_yaw=(tuple(0.1 * t for t in observation.history_times_s),))
        observation = replace(observation, agents=agents)
        speed = math.hypot(3.0, 4.0)
        omega = estimate_turn_rate(observation).radians_per_second
        hybrid = predict_speed_curvature(observation, speed, omega / speed)
        ctrv = predict_ctrv(observation)
        for first, second in zip(hybrid.waypoints, ctrv.waypoints):
            for a, b in zip(first, second):
                self.assertAlmostEqual(a, b)
        stopped = predict_speed_curvature(make_axis_observation(0.0, 0.0), 0.0, 0.2)
        self.assertEqual(set(stopped.waypoints), {(0.0, 0.0)})

    def test_axis_prompt_changes_only_output_and_calibration_wording(self):
        observation = make_axis_observation(3, 4)
        previous, _ = named_input_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        current, _ = hybrid_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        self.assertEqual(previous[1], current[1])
        self.assertIn('velocity vector continues unchanged', current[0]['content'])
        self.assertIn('zero path curvature', current[0]['content'])
        self.assertIn('"speed_mps"', current[0]['content'])
        self.assertIn('"curvature_1pm"', current[0]['content'])
        self.assertNotIn('Return the required future positions', current[0]['content'])
        self.assertNotIn('Fifty [0,0] positions', current[0]['content'])

    def test_regex_requires_exact_two_field_motion_json(self):
        good = '{"speed_mps":5.00,"curvature_1pm":-0.0123}'
        self.assertIsNotNone(re.fullmatch(hybrid_output_pattern(), good))
        for bad in ('{"speed_mps":5.00}', '{"curvature_1pm":0.0,"speed_mps":5.0}',
                    '{"speed_mps":5.00,"curvature_1pm":0.0,"x":1}',
                    '{"points":[15,20]}', good + ' extra'):
            self.assertIsNone(re.fullmatch(hybrid_output_pattern(), bad))

    def test_complete_motion_is_integrated_but_partial_output_is_not_repaired(self):
        try:
            hybrid_output_model()
        except ImportError:
            self.skipTest('Pydantic is an optional runtime dependency')
        planner = object.__new__(HybridTextPlanner)
        planner._motion_observation = make_axis_observation(3, 4)
        good = '{"speed_mps":5.00,"curvature_1pm":0.0000}'
        prediction, reason = planner.parse_output(good, ProtocolConfig())
        self.assertEqual(prediction.status, 'ok', reason)
        self.assertEqual(prediction.waypoints[-1], (15.0, 20.0))
        for bad in (good[:-3], '{"speed_mps":-1,"curvature_1pm":0}',
                    '{"speed_mps":5,"curvature_1pm":0,"extra":1}', good + ' extra'):
            prediction, reason = planner.parse_output(bad, ProtocolConfig())
            self.assertEqual(prediction.status, 'invalid_output')
            self.assertFalse(any(prediction.valid))
            self.assertEqual(reason, 'schema_validation_failed')

    def test_pydantic_rejects_nonfinite_coerced_and_negative_values(self):
        try:
            model = hybrid_output_model()
        except ImportError:
            self.skipTest('Pydantic is an optional runtime dependency')
        for speed, curvature in ((True, 0), ('5', 0), (float('nan'), 0),
                                 (float('inf'), 0), (-0.01, 0), (5, float('inf'))):
            with self.subTest(speed=speed, curvature=curvature), self.assertRaises(ValueError):
                model.model_validate_json(json.dumps({'speed_mps': speed, 'curvature_1pm': curvature}))
        with self.assertRaises(ValueError):
            model.model_validate_json('{"speed_mps":5,"curvature_1pm":0,"extra":1}')

    def test_generator_rejects_invalid_numbers_without_clipping(self):
        observation = make_axis_observation(1, 0)
        for speed, curvature in ((-1, 0), (float('nan'), 0), (1, float('inf')), (True, 0)):
            with self.subTest(speed=speed, curvature=curvature), self.assertRaises(ValueError):
                predict_speed_curvature(observation, speed, curvature)

    def test_token_cap_without_eos_is_invalid_even_if_parser_could_finish(self):
        from types import SimpleNamespace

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
                return '{"speed_mps":0.0,"curvature_1pm":0.0}'

        class Output:
            def __getitem__(self, _key):
                return [1]

        class InferenceMode:
            def __enter__(self):
                return None
            def __exit__(self, *args):
                return False

        planner = object.__new__(HybridTextPlanner)
        planner.generation = GenerationConfig(max_new_tokens=1, prompt_revision='motion_v3')
        planner.scene = SceneTextConfig()
        planner.tokenizer = Tokenizer()
        planner.model = SimpleNamespace(generate=lambda **kwargs: Output())
        planner.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None),
                                        inference_mode=lambda: InferenceMode())
        def constraint():
            planner.last_metadata['output_pattern_sha256'] = hashlib.sha256(
                hybrid_output_pattern().encode()).hexdigest()
            return {}
        planner.output_constraint = constraint
        valid = Prediction(((0.0, 0.0),) * 50, (True,) * 50, ProtocolConfig().target_times_s)
        planner.parse_output = lambda _raw, _config: (valid, None)
        record = run_hybrid_axis_case(planner, 'stationary', 0.0, 0.0)
        self.assertEqual(record['status'], 'invalid_output')
        self.assertEqual(record['failure_reason'], 'output_token_limit')
        self.assertNotIn('points', record)


class HybridBudgetTests(unittest.TestCase):
    def test_config_matches_code_ladder(self):
        import json
        # In the embedded notebook EXPERIMENT is a global; locally fall back to the file.
        config = globals().get('EXPERIMENT')
        if config is None:
            config = json.loads((Path(__file__).resolve().parents[1] /
                                 'configs/zero_shot_v7.json').read_text())
        ladder = [(stage, field, list(values))
                  for stage, field, values in INPUT_TRIM_LADDER]
        self.assertEqual([[entry['field'], entry['values']]
                          for entry in config['input_budget']['ladder']],
                         [[field, [float(v) if field == 'radius_m' else v for v in values]]
                          for _, field, values in ladder])
        self.assertEqual(config['model']['max_input_tokens'], 8192)

    def test_farthest_map_points_are_dropped_until_prompt_fits(self):
        planner = object.__new__(BudgetedHybridTextPlanner)
        planner.scene = SceneTextConfig()
        planner.generation = GenerationConfig(max_input_tokens=70, prompt_revision='motion_v3')
        planner._motion_observation = make_axis_observation(1, 0)

        def messages_for(_observation, scene):
            kept = scene.max_map_points
            return ([{'role': 'system', 'content': 'x' * kept},
                     {'role': 'user', 'content': 'u'}],
                    {'map_points_kept': kept, 'neighbors_kept': 16,
                     'light_slots_kept': 8})
        planner._messages_for = messages_for
        planner._prompt_tokens = lambda messages: len(messages[0]['content'])
        _messages, diagnostics = planner.build_messages(make_axis_observation(1, 0))
        self.assertEqual(diagnostics['input_budget_stage'], 'map_points')
        self.assertEqual(diagnostics['input_budget_value'], 64)
        self.assertEqual(diagnostics['dropped_scene_entries']['map_points'], 32)

    def test_minimum_scene_still_over_budget_is_prompt_overflow(self):
        planner = object.__new__(BudgetedHybridTextPlanner)
        planner.scene = SceneTextConfig()
        planner.generation = GenerationConfig(max_input_tokens=1, prompt_revision='motion_v3')
        planner._motion_observation = make_axis_observation(1, 0)

        def messages_for(_observation, scene):
            kept = scene.max_map_points
            return ([{'role': 'system', 'content': 'x' * kept},
                     {'role': 'user', 'content': 'u'}],
                    {'map_points_kept': kept, 'neighbors_kept': 16,
                     'light_slots_kept': 8})
        planner._messages_for = messages_for
        planner._prompt_tokens = lambda messages: len(messages[0]['content'])
        with self.assertRaisesRegex(ValueError, 'prompt_overflow'):
            planner.build_messages(make_axis_observation(1, 0))


class HybridWomdTests(unittest.TestCase):
    def test_real_request_preserves_named_input_and_excludes_calibration(self):
        observation = build_observation(example_features())[0]
        previous = object.__new__(NamedTextPlanner)
        previous.generation = GenerationConfig(prompt_revision='motion_v3')
        previous.scene = SceneTextConfig()
        planner = object.__new__(HybridTextPlanner)
        planner.generation = GenerationConfig(prompt_revision='motion_v3')
        planner.scene = SceneTextConfig()
        old_messages, _ = previous.build_messages(observation)
        messages, diagnostics = planner.build_messages(observation)
        self.assertEqual(messages[1], old_messages[1])
        self.assertEqual(messages[0], with_hybrid_output(old_messages)[0])
        self.assertNotIn('synthetic coordinate-calibration task', messages[0]['content'])
        self.assertEqual(diagnostics['input_representation'], 'womd_text_named_ego_v1')
        self.assertEqual(diagnostics['output_representation'], 'speed_curvature_v1')

    def test_future_mutation_cannot_change_hybrid_real_request(self):
        raw = example_features()
        changed = deepcopy(raw)
        for key in changed:
            if key.startswith('state/future/'):
                changed[key] = [99999] * len(changed[key])
        planner = object.__new__(HybridTextPlanner)
        planner.generation = GenerationConfig(prompt_revision='motion_v3')
        planner.scene = SceneTextConfig()
        self.assertEqual(planner.build_messages(build_observation(raw)[0]),
                         planner.build_messages(build_observation(changed)[0]))
