"""Verify that synthetic task hints cannot leak into real scene requests."""
import json
import unittest

from src.data.womd_dataset import ProtocolConfig, build_observation
from src.models.hf_zero_shot import GenerationConfig
from src.models.named_zero_shot import NamedTextPlanner
from src.models.zero_shot import SceneTextConfig, planning_messages, scene_text
from src.evaluation.axis_diagnostic import CALIBRATION_INSTRUCTION
from src.evaluation.named_input_diagnostic import named_ego_scene_text
from tests.test_womd_dataset import example_features


class NamedWomdTests(unittest.TestCase):
    def test_real_request_preserves_context_without_calibration(self):
        observation, _ = build_observation(example_features())
        planner = object.__new__(NamedTextPlanner)
        planner.generation = GenerationConfig(prompt_revision='motion_v3')
        planner.scene = SceneTextConfig()
        messages, diagnostics = planner.build_messages(observation)
        original, _ = planning_messages(observation, flat_waypoints=True, prompt_revision='motion_v3')
        named = named_ego_scene_text(observation, planner.scene)[0]
        self.assertEqual(messages[1]['content'], original[1]['content'].replace(scene_text(observation)[0], named))
        self.assertNotIn(CALIBRATION_INSTRUCTION, messages[0]['content'])
        self.assertNotIn('velocity vector continues unchanged', messages[0]['content'])
        self.assertIn('road geometry', messages[0]['content'])
        self.assertIn('single key "points"', messages[0]['content'])
        self.assertEqual(diagnostics['input_representation'], 'womd_text_named_ego_v1')

    def test_future_mutation_cannot_change_named_request(self):
        from copy import deepcopy
        raw = example_features()
        changed = deepcopy(raw)
        for key in changed:
            if key.startswith('state/future/'):
                changed[key] = [99999] * len(changed[key])
        planner = object.__new__(NamedTextPlanner)
        planner.generation, planner.scene = GenerationConfig(prompt_revision='motion_v3'), SceneTextConfig()
        self.assertEqual(planner.build_messages(build_observation(raw)[0]),
                         planner.build_messages(build_observation(changed)[0]))

    def test_complete_output_is_required_without_repair(self):
        try:
            import pydantic
        except ImportError:
            self.skipTest('Pydantic is an optional runtime dependency')
        planner = object.__new__(NamedTextPlanner)
        text = json.dumps({'points': [{'t': i / 10, 'x': i / 2, 'y': -i / 4} for i in range(1, 51)]})
        prediction, reason = planner.parse_output(text, ProtocolConfig())
        self.assertEqual(prediction.status, 'ok')
        self.assertEqual(prediction.waypoints[-1], (25.0, -12.5))
        prediction, reason = planner.parse_output(text[:-3], ProtocolConfig())
        self.assertEqual(prediction.status, 'invalid_output')
