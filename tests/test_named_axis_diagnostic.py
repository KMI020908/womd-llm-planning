"""Contract and fixed-time enforcement for the named-output ablation."""
import json
import re
import unittest

from src.models.zero_shot import SceneTextConfig
from src.evaluation.axis_diagnostic import axis_messages, make_axis_observation
from src.evaluation.named_axis_diagnostic import named_axis_messages, named_output_model, named_output_pattern


class NamedAxisTests(unittest.TestCase):
    def test_named_prompt_preserves_observation_and_calibration(self):
        observation = make_axis_observation(3, 4)
        previous, _ = axis_messages(observation, SceneTextConfig(), 'motion_v3')
        current, _ = named_axis_messages(observation, SceneTextConfig(), 'motion_v3')
        self.assertEqual(previous[1], current[1])
        self.assertIn('single key "points"', current[0]['content'])
        self.assertNotIn('exactly 100 numbers', current[0]['content'])
        self.assertIn('velocity vector continues unchanged', current[0]['content'])

    def test_standard_regex_requires_exact_ordered_timestamps_and_fifty_points(self):
        payload = {'points': [{'t': i / 10, 'x': 1.23, 'y': -0.5} for i in range(1, 51)]}
        encode = lambda p: json.dumps(p, separators=(',', ':'))
        pattern = named_output_pattern()
        self.assertIsNotNone(re.fullmatch(pattern, encode(payload)))
        for count in (49, 51):
            bad = {'points': (payload['points'] * 2)[:count]}
            self.assertIsNone(re.fullmatch(pattern, encode(bad)))
        bad = json.loads(encode(payload)); bad['points'][1]['t'] = 0.1
        self.assertIsNone(re.fullmatch(pattern, encode(bad)))

    def test_pydantic_rejects_time_order_types_and_extra_fields(self):
        try:
            model = named_output_model()
        except ImportError:
            self.skipTest('Pydantic is an optional runtime dependency')
        good = {'points': [{'t': i / 10, 'x': 1.23, 'y': -0.5} for i in range(1, 51)]}
        self.assertEqual(len(model.model_validate_json(json.dumps(good)).points), 50)
        for key, value in [('t', 0.0), ('x', True), ('y', '0'), ('x', float('inf')), ('extra', 1)]:
            bad = json.loads(json.dumps(good));bad['points'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                model.model_validate_json(json.dumps(bad))

    def test_lmfe_parser_accepts_signed_numbers_but_not_wrong_time(self):
        try:
            from lmformatenforcer import RegexParser
        except ImportError:
            self.skipTest('LMFE is an optional runtime dependency')

        def accepts(text):
            parser = RegexParser(named_output_pattern())
            for char in text:
                if char not in parser.get_allowed_characters():
                    return False
                parser = parser.add_character(char)
            return parser.can_end()

        good = json.dumps({'points': [{'t': i / 10, 'x': -1.23, 'y': 1e-5}
                                     for i in range(1, 51)]}, separators=(',', ':'))
        self.assertTrue(accepts(good))
        self.assertFalse(accepts(good.replace('"t":0.2', '"t":0.1', 1)))
        self.assertFalse(accepts(good.replace('"x":-1.23', '"x":"word"', 1)))
