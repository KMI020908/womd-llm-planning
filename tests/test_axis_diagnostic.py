"""Checks for synthetic axis calibration and its independent reference scorer."""
import json
import unittest

from src.models.zero_shot import SceneTextConfig, scene_text
from src.evaluation.axis_diagnostic import AXIS_CASES, make_axis_observation, axis_messages, score_axis_points


class AxisDiagnosticTests(unittest.TestCase):
    def test_history_and_velocity_are_consistent_without_future(self):
        for _, vx, vy in AXIS_CASES:
            obs = make_axis_observation(vx, vy)
            payload = json.loads(scene_text(obs)[0])
            self.assertEqual(payload['ego'][0][:2], [-vx, -vy])
            self.assertEqual(payload['ego'][-1][:2], [0.0, 0.0])
            self.assertEqual(payload['ego'][-1][3:5], [vx, vy])
            self.assertEqual(payload['neighbors'], [])
            self.assertEqual(payload['map_points'], [])
            self.assertEqual(payload['light_histories'], [])

    def test_correct_diagonal_and_y_signs(self):
        for _, vx, vy in AXIS_CASES:
            points = [[vx * (i + 1) / 10, vy * (i + 1) / 10] for i in range(50)]
            scores = score_axis_points(points, vx, vy)
            self.assertEqual(scores['ade_m'], 0)
            self.assertEqual(scores['fde_5s_m'], 0)
            self.assertTrue(scores['within_tolerance'])
            self.assertFalse(scores['axis_confusion_evidence'])

    def test_detects_swap_but_not_time_scale_error(self):
        swapped = [[4 * (i + 1) / 10, 3 * (i + 1) / 10] for i in range(50)]
        scores = score_axis_points(swapped, 3, 4)
        self.assertEqual(scores['best_transforms'], ['swap_xy'])
        self.assertTrue(scores['axis_confusion_evidence'])
        scaled = [[0.3 * (i + 1) / 10, 0.4 * (i + 1) / 10] for i in range(50)]
        self.assertFalse(score_axis_points(scaled, 3, 4)['axis_confusion_evidence'])

    def test_stationary_output_is_not_misclassified_as_axis_swap(self):
        scores = score_axis_points([[0.0, 0.0]] * 50, 15, 0)
        self.assertFalse(scores['within_tolerance'])
        self.assertFalse(scores['axis_confusion_evidence'])

    def test_calibration_prompt_has_no_reference_trajectory(self):
        messages, _ = axis_messages(make_axis_observation(3, 4), SceneTextConfig(), 'motion_v3')
        self.assertIn('synthetic coordinate-calibration task', messages[0]['content'])
        self.assertIn('velocity vector continues unchanged', messages[0]['content'])
        self.assertNotIn('expected_first', str(messages))
        self.assertNotIn('expected_last', str(messages))
