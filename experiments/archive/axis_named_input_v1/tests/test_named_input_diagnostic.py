"""Check that named ego history changes presentation, not information or task."""
import json
import unittest

from src.models.zero_shot import SceneTextConfig, scene_text
from src.evaluation.axis_diagnostic import AXIS_CASES, make_axis_observation
from src.evaluation.named_axis_diagnostic import named_axis_messages
from src.evaluation.named_input_diagnostic import named_ego_scene_text, named_input_axis_messages


class NamedInputTests(unittest.TestCase):
    def test_all_six_histories_roundtrip_to_identical_numbers(self):
        for name, vx, vy in AXIS_CASES:
            observation = make_axis_observation(vx, vy)
            old = json.loads(scene_text(observation)[0])
            new = json.loads(named_ego_scene_text(observation, SceneTextConfig())[0])
            rebuilt = [[point[column] for column in old['agent_columns']] for point in new['ego']]
            with self.subTest(case=name):
                self.assertEqual(rebuilt, old['ego'])
                self.assertEqual([point['t'] for point in new['ego']], old['ego_times_s'])
                for key in old.keys() - {'format', 'ego'}:
                    self.assertEqual(new[key], old[key])

    def test_system_and_current_motion_summary_are_unchanged(self):
        observation = make_axis_observation(3, 4)
        old, _ = named_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        new, _ = named_input_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        self.assertEqual(old[0], new[0])
        old_scene = scene_text(observation)[0]
        new_scene = named_ego_scene_text(observation, SceneTextConfig())[0]
        self.assertEqual(old[1]['content'].replace(old_scene, '<scene>'),
                         new[1]['content'].replace(new_scene, '<scene>'))
        self.assertIn('"vx":3.0', new_scene)
        self.assertIn('"vy":4.0', new_scene)

    def test_only_past_current_observation_is_accepted(self):
        with self.assertRaises(TypeError):
            named_ego_scene_text({'future': [99.0]}, SceneTextConfig())
        payload = json.loads(named_ego_scene_text(make_axis_observation(0, -5), SceneTextConfig())[0])
        self.assertEqual(payload['ego'][-1]['t'], 0.0)
        self.assertTrue(all(row['t'] <= 0 for row in payload['ego']))
        self.assertEqual(payload['ego'][-1]['vy'], -5.0)
