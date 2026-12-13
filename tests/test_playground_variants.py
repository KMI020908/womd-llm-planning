"""Offline checks for playground input variants; no TensorFlow or WOMD download."""
import json
import math
import unittest

from src.data.womd_dataset import build_observation
from src.models.hybrid_zero_shot import HYBRID_OUTPUT_INSTRUCTION, hybrid_output_model
from src.models.playground_variants import (ROLE_SENTENCE, derived_motion_summary,
                                            ego_lane_light_note, extract_reasoned_json,
                                            with_reasoning_output, with_role_prompt)


def example_features() -> dict:
    """Same known-geometry scene as tests/test_womd_dataset.py."""
    raw = {"scenario/id": [b"synthetic-a"], "state/is_sdc": [1, 0], "state/type": [1.0, 2.0]}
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


class DerivedMotionTests(unittest.TestCase):
    def test_constant_motion_is_zero(self):
        obs, _ = build_observation(example_features())
        summary = derived_motion_summary(obs)
        self.assertEqual(summary, {'accel_mps2': 0.0, 'yaw_rate_degps': 0.0, 'lane_offset_m': 0.0})

    def test_accel_and_yaw_rate_from_history(self):
        raw = example_features()
        raw["state/past/velocity_y"][:10] = [0.2 * i for i in range(10)]  # slot 0 speed 0 -> 1.8
        raw["state/past/bbox_yaw"][:10] = [math.pi / 2 - 0.05 * (9 - i) for i in range(10)]
        obs, _ = build_observation(raw)
        summary = derived_motion_summary(obs)
        self.assertEqual(summary['accel_mps2'], 2.0)       # (2 - 0) / 1 s
        self.assertEqual(summary['yaw_rate_degps'], round(math.degrees(0.45), 2))

    def test_lane_offset_sign(self):
        raw = example_features()
        raw["roadgraph_samples/xyz"] = [10, 23, 3, -1, -1, -1]  # local (3, 0)
        raw["roadgraph_samples/dir"] = [1, 0, 0, -1, -1, -1]     # local (0, -1)
        obs, _ = build_observation(raw)
        self.assertEqual(derived_motion_summary(obs)['lane_offset_m'], 3.0)


class PromptVariantTests(unittest.TestCase):
    def messages(self) -> list[dict]:
        return [{'role': 'system', 'content': 'BASE\n' + HYBRID_OUTPUT_INSTRUCTION},
                {'role': 'user', 'content': 'u'}]

    def test_role_prompt_prepends_once(self):
        result = with_role_prompt(self.messages())
        self.assertTrue(result[0]['content'].startswith(ROLE_SENTENCE))
        self.assertEqual(result[0]['content'].count('BASE'), 1)

    def test_reasoning_replaces_output_and_extracts(self):
        result = with_reasoning_output(self.messages())
        self.assertNotIn(HYBRID_OUTPUT_INSTRUCTION, result[0]['content'])
        self.assertIn('2-3 short sentences', result[0]['content'])

    def test_decoded_labels(self):
        from src.models.playground_variants import with_decoded_labels
        messages = [{'role': 'system', 'content':
                     'Header.\nMap types: 1 freeway lane,\n17 stop sign, 18 crosswalk.\n'
                     'Agent types: 1 vehicle.\nTraffic lights: 4 stop,\n5 caution, 6 go.\nTail.'},
                    {'role': 'user', 'content': 'Predict the next 5 seconds from this observed scene:\n'
                     + json.dumps({
                        'neighbors': [{'type': 1, 'history': []}, {'type': 9, 'history': []}],
                        'map_points': [['feature_1', 2, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
                        'light_histories': [[['feature_2', 6, 0.0, 0.0, 0.0], None]]})}]
        result = with_decoded_labels(messages)
        payload = json.loads(result[1]['content'][result[1]['content'].index('{'):])
        self.assertEqual([n['type'] for n in payload['neighbors']], ['vehicle', 9])
        self.assertEqual(payload['map_points'][0][1], 'lane')
        self.assertEqual(payload['light_histories'][0][0][1], 'go')
        self.assertEqual(result[0]['content'], 'Header.\nTail.')

    def test_entities_replace_sparse_samples(self):
        from src.models.playground_variants import with_entities
        system = ('Header. All map feature and controlled-lane IDs are categorical labels.\n'
                  'Map points are sparse samples; their order does not establish connectivity.\n'
                  'Tail.')
        messages = [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': 'Predict the next 5 seconds from this observed scene:\n'
                     + json.dumps({
                        'map_columns': ['id', 'type', 'x', 'y', 'z', 'dx', 'dy', 'dz'],
                        'map_points': [
                            ['feature_1', 2, 0.0, 4.0, 0.0, 0.0, 1.0, 0.0],   # shuffled order
                            ['feature_1', 2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                            ['feature_1', 2, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0],
                            ['feature_1', 2, 0.0, 10.0, 0.0, 0.0, 1.0, 0.0],  # 8 m gap: new segment
                            ['feature_2', 17, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0],
                            ['feature_2', 17, 11.0, 5.0, 0.0, 0.0, 0.0, 0.0]],
                        'light_columns': ['lane_id', 'state', 'x', 'y', 'z'],
                        'light_histories': [[['feature_1', 6, 0.5, 4.0, 0.0], None]]})}]
        result = with_entities(messages)
        payload = json.loads(result[1]['content'][result[1]['content'].index('{'):])
        self.assertNotIn('map_points', payload)
        self.assertNotIn('light_histories', payload)
        entities = payload['map_entities']
        lane = next(e for e in entities if e['entity'] == 'lane' and len(e['points']) == 3)
        self.assertEqual(lane['points'], [[0.0, 0.0], [0.0, 2.0], [0.0, 4.0]])
        self.assertEqual(lane['length_m'], 4.0)
        self.assertTrue(lane['yours'])
        second = next(e for e in entities if e['entity'] == 'lane' and len(e['points']) == 1)
        self.assertEqual(second['name'], 'lane2')
        stop = next(e for e in entities if e['entity'] == 'stop_sign')
        self.assertEqual(stop['at'], [10.5, 5.0])
        light = next(e for e in entities if e['entity'] == 'traffic_light')
        self.assertEqual((light['state'], light['controls']), ('go', 'lane1'))
        self.assertNotIn('categorical labels', result[0]['content'])
        self.assertNotIn('sparse samples', result[0]['content'])
        self.assertIn('ordered polylines', result[0]['content'])

    def test_compact_system(self):
        from src.models.playground_variants import COMPACT_SYSTEM, with_compact_system
        result = with_compact_system(self.messages())
        self.assertEqual(result[0]['content'], COMPACT_SYSTEM)
        for section in ('SCENE FORMAT', 'TASK', 'RULES',
                        '{"speed_mps":NUMBER,"curvature_1pm":NUMBER}'):
            self.assertIn(section, result[0]['content'])
        self.assertNotIn('Map types:', result[0]['content'])
        self.assertEqual(result[1], self.messages()[1])

    def test_extract_reasoned_json(self):
        text = ('The lead car brakes, so I slow down. Turn is near.\n'
                '{"speed_mps":8.1,"curvature_1pm":0.01}')
        found = extract_reasoned_json(text)
        self.assertIsNotNone(found)
        parsed = hybrid_output_model().model_validate_json(found)
        self.assertEqual((parsed.speed_mps, parsed.curvature_1pm), (8.1, 0.01))
        self.assertIsNone(extract_reasoned_json('no json here'))
        self.assertIsNone(extract_reasoned_json('{"speed_mps":-1.0,"curvature_1pm":0.0}'))


class LightLaneNoteTests(unittest.TestCase):
    def test_light_controls_ego_lane(self):
        obs, _ = build_observation(example_features())
        self.assertEqual(ego_lane_light_note(obs),
                         'The traffic light controlling your current lane (id 101) '
                         'shows "go" at (2.00, 0.00) m.')

    def test_no_light_on_lane(self):
        raw = example_features()
        for part in ("past", "current", "future"):
            raw[f"traffic_light_state/{part}/id"] = [202 if v == 101 else v
                                                     for v in raw[f"traffic_light_state/{part}/id"]]
        obs, _ = build_observation(raw)
        self.assertEqual(ego_lane_light_note(obs),
                         'No traffic light controls your current lane (id 101).')


if __name__ == "__main__":
    unittest.main()
