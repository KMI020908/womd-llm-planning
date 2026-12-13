"""Offline causal prompt, parsing and common-scenario integration checks."""
import ast
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import unittest

from test_womd_dataset import example_features
from src.data.womd_dataset import build_observation, iter_samples
from src.data.split_protocol import ScenarioRecord, manifest_sha256
from src.data.evaluation_manifest import read_evaluation_manifest, samples_from_selected_records
from src.models.zero_shot import SceneTextConfig, invalid_prediction, parse_trajectory, planning_messages, scene_text
from src.models.kinematic import predict_cv, predict_ctrv
from src.models.hf_zero_shot import FrozenTextPlanner, GenerationConfig
from src.models.trajectory_output import trajectory_output_model
from src.models.zero_shot_audit import audit_ego_input
from src.evaluation.zero_shot import evaluate_once, assert_common_attempts, paired_method_rows
from src.evaluation.open_loop import summarize_rows

ROOT = Path(__file__).resolve().parents[1]


class ZeroShotTests(unittest.TestCase):
    def test_motion_prompt_uses_observation_without_future_or_baseline(self):
        raw = example_features()
        observation = build_observation(raw)[0]
        original = planning_messages(observation, flat_waypoints=True, prompt_revision='motion_v3')
        self.assertIn('not a statement that the vehicle is stationary', original[0][0]['content'])
        self.assertIn('current_speed_mps', original[0][1]['content'])
        for key in raw:
            if '/future/' in key:
                raw[key] = [float('nan')] * len(raw[key])
        self.assertEqual(original, planning_messages(build_observation(raw)[0], flat_waypoints=True,
                                                    prompt_revision='motion_v3'))

    def test_ego_audit_detects_wrong_velocity_and_ignores_future(self):
        raw = example_features()
        observation = build_observation(raw)[0]
        report = audit_ego_input(raw, observation)
        self.assertTrue(report['checks_passed'])
        self.assertEqual(report['ego_history_states_checked'], 11)
        for key in raw:
            if '/future/' in key:
                raw[key] = [float('nan')] * len(raw[key])
        self.assertEqual(report, audit_ego_input(raw, observation))
        raw['state/current/velocity_x'][observation.ego_index] += 1
        with self.assertRaises(AssertionError):
            audit_ego_input(raw, observation)

    def test_future_identity_and_route_do_not_change_prompt(self):
        raw = example_features()
        original = planning_messages(build_observation(raw)[0])
        for key in list(raw):
            if '/future/' in key:
                raw[key] = [float('nan')] * len(raw[key])
        raw['scenario/id'] = [b'changed']
        raw['state/id'] = [999, 888]
        raw['path_samples/xyz'] = [1e9]
        self.assertEqual(planning_messages(build_observation(raw)[0]), original)
        sample = next(iter_samples([example_features()], 'training'))
        with self.assertRaises(TypeError):
            scene_text(sample)

    def test_invalid_states_are_null_and_prompt_is_deterministic(self):
        raw = example_features()
        raw['state/past/valid'][10:] = [0] * 10
        obs = build_observation(raw)[0]
        text, metadata = scene_text(obs)
        obj = json.loads(text)
        self.assertIsNone(obj['neighbors'][0]['history'][0])
        self.assertIsNone(obj['neighbors'][0]['history'][1])
        self.assertIsNotNone(obj['neighbors'][0]['history'][2])
        self.assertEqual(scene_text(obs), scene_text(obs))
        self.assertEqual(len(obj['ego']), 11)
        self.assertEqual(obj['route_intent'], 'unavailable')
        self.assertNotIn('scenario_key', text)

    def test_structured_output_prompt_uses_flat_alternating_coordinates(self):
        observation = build_observation(example_features())[0]
        standard, _ = planning_messages(observation)
        structured, _ = planning_messages(observation, flat_waypoints=True)
        self.assertIn('50 [x,y] pairs', standard[0]['content'])
        self.assertIn('100 numbers', structured[0]['content'])
        self.assertIn('[x1,y1,x2,y2,...,x50,y50]', structured[0]['content'])
        self.assertEqual(standard[1]['content'], structured[1]['content'])

    def test_prompt_crops_are_explicit_and_never_require_future(self):
        obs = build_observation(example_features())[0]
        text, metadata = scene_text(obs, SceneTextConfig(max_neighbors=0, max_map_points=0, max_lights=0))
        obj = json.loads(text)
        self.assertEqual(obj['neighbors'], [])
        self.assertEqual(obj['map_points'], [])
        self.assertEqual(obj['light_histories'], [])
        self.assertEqual(metadata['neighbors_in_radius'], 1)
        self.assertEqual(metadata['neighbors_kept'], 0)
        self.assertEqual(len(obj['ego']), 11)

    def test_neighbor_radius_leaves_map_radius_untouched(self):
        raw = example_features()
        for part in ("past", "current", "future"):
            raw[f"state/{part}/x"] = [70 if i % 2 else v
                                      for i, v in enumerate(raw[f"state/{part}/x"])]  # neighbor 60 m away
            raw[f"traffic_light_state/{part}/y"] = [82 if v == 22 else v
                                                    for v in raw[f"traffic_light_state/{part}/y"]]  # 62 m
        raw["roadgraph_samples/xyz"] += [85, 20, 3]  # map point 75 m away
        raw["roadgraph_samples/dir"] += [1, 0, 0]
        raw["roadgraph_samples/id"] += [102]
        raw["roadgraph_samples/type"] += [2]
        raw["roadgraph_samples/valid"] += [1]
        obs = build_observation(raw)[0]
        wide, _ = scene_text(obs)
        self.assertEqual(len(json.loads(wide)['neighbors']), 1)
        self.assertEqual(len(json.loads(wide)['light_histories']), 1)
        tight, metadata = scene_text(obs, replace(SceneTextConfig(), neighbor_radius_m=50.0))
        obj = json.loads(tight)
        self.assertEqual(obj['neighbors'], [])
        self.assertEqual(obj['light_histories'], [])
        self.assertEqual(len(obj['map_points']), 2)  # 2 m and 75 m points both kept
        self.assertEqual(metadata['neighbors_kept'], 0)

    def test_valid_trajectory_roundtrip_no_current_point(self):
        points = [[i / 10, -i / 20] for i in range(1, 51)]
        prediction, error = parse_trajectory(json.dumps({'waypoints': points}))
        self.assertIsNone(error)
        self.assertEqual(prediction.waypoints[0], (0.1, -0.05))
        self.assertEqual(prediction.waypoints[-1], (5, -2.5))
        self.assertEqual(prediction.times_s[0], 0.1)
        self.assertTrue(all(prediction.valid))

    def test_bad_output_never_repaired_or_replaced_by_cv(self):
        good = json.dumps({'waypoints': [[0, 0]] * 50})
        cases = ['', '```json\n' + good + '\n```', good[:-1], good + ' extra',
                 json.dumps({'waypoints': [[0, 0]] * 49}),
                 json.dumps({'waypoints': [[True, 0]] * 50}),
                 json.dumps({'waypoints': [[float('nan'), 0]] * 50}),
                 json.dumps({'waypoints': [['0', 0]] * 50}),
                 json.dumps({'waypoints': [[0, 0, 0]] * 50}),
                 '{"waypoints":[],"waypoints":' + json.dumps([[0, 0]] * 50) + '}',
                 json.dumps({'waypoints': [[0, 0]] * 50, 'reason': 'extra'})]
        for text in cases:
            with self.subTest(text=text[:30]):
                prediction, error = parse_trajectory(text)
                self.assertEqual(prediction.status, 'invalid_output')
                self.assertTrue(error)
                self.assertFalse(any(prediction.valid))

    def test_same_scenarios_and_masks_even_when_lm_fails(self):
        rows = []
        for identity in (b'first', b'second'):
            sample = next(iter_samples([example_features(identity)], 'validation'))
            for method, planner in [('cv', predict_cv), ('ctrv', predict_ctrv),
                                    ('emma_inspired_zero_shot', lambda obs, cfg: invalid_prediction(cfg))]:
                row, _ = evaluate_once(sample, method, planner)
                rows.append(row)
        keys = [r['scenario_key'] for r in rows if r['model_id'] == 'cv']
        methods = ['cv', 'ctrv', 'emma_inspired_zero_shot']
        assert_common_attempts(rows, keys, methods)
        summary = {r['model_id']: r for r in summarize_rows(rows)}
        self.assertEqual(summary['emma_inspired_zero_shot']['attempted_scenarios'], 2)
        self.assertEqual(summary['emma_inspired_zero_shot']['invalid_output_rate'], 1)
        self.assertIsNone(summary['emma_inspired_zero_shot']['ade_m'])
        self.assertEqual(paired_method_rows(rows, keys, methods)[1]['valid_pairs'], 0)
        with self.assertRaises(ValueError):
            assert_common_attempts(rows[:-1], keys, methods)
        reordered = [rows[3], *rows[:3], *rows[4:]]
        with self.assertRaises(ValueError):
            assert_common_attempts(reordered, keys, methods)
        changed = deepcopy(rows); changed[-1]['target_mask_sha256'] = 'different'
        with self.assertRaises(ValueError):
            assert_common_attempts(changed, keys, methods)

    def test_each_planner_called_once_and_programming_errors_surface(self):
        sample = next(iter_samples([example_features()], 'validation'))
        seen = []
        def planner(obs, cfg):
            seen.append(obs)
            return predict_cv(obs, cfg)
        evaluate_once(sample, 'count', planner)
        self.assertEqual(len(seen), 1)
        def broken(obs, cfg):
            raise RuntimeError('implementation defect')
        with self.assertRaises(RuntimeError):
            evaluate_once(sample, 'broken', broken)

    def test_prompt_overflow_is_failure_without_truncation_or_generation(self):
        from types import SimpleNamespace
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return json.dumps(messages)
            def __call__(self, rendered, **kwargs):
                if kwargs.get('truncation') is not False:
                    raise AssertionError('Silent truncation is forbidden')
                return SimpleNamespace(input_ids=SimpleNamespace(shape=(1, 2)))
        planner = object.__new__(FrozenTextPlanner)
        planner.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
        planner.generation = GenerationConfig(max_input_tokens=1)
        planner.scene = SceneTextConfig()
        planner.tokenizer = Tokenizer()
        # No model is installed: any accidental model call fails this test.
        prediction = planner(build_observation(example_features())[0])
        self.assertEqual(prediction.status, 'invalid_output')
        self.assertEqual(planner.last_metadata['failure_reason'], 'prompt_overflow')
        self.assertEqual(planner.last_metadata['generated_tokens'], 0)

    def test_manifest_and_selected_record_identity_are_verified(self):
        raw = [example_features(b'first'), example_features(b'second')]
        name = 'uncompressed/tf_example/validation/validation_tfexample.tfrecord-00001-of-00150'
        record = ScenarioRecord(hashlib.sha256(b'second').hexdigest(), 'validation', name, '123', 1)
        payload = (json.dumps(asdict(record)) + '\n').encode()
        spec = {'file_sha256': hashlib.sha256(payload).hexdigest(), 'sample_count': 1,
                'ordered_locator_sha256': manifest_sha256([record])}
        selected = read_evaluation_manifest(payload, spec)
        samples = list(samples_from_selected_records(raw, selected, name, '123', 'dev'))
        self.assertEqual(samples[0].context.record_index, 1)
        self.assertEqual(samples[0].context.split, 'dev')
        with self.assertRaises(ValueError):
            read_evaluation_manifest(payload + b'\n', spec)
        with self.assertRaises(ValueError):
            list(samples_from_selected_records(raw[:1], selected, name, '123', 'dev'))
        with self.assertRaises(ValueError):
            list(samples_from_selected_records(raw[::-1], selected, name, '123', 'dev'))
        with self.assertRaises(ValueError):
            list(samples_from_selected_records(raw, selected, name, '124', 'dev'))


class StructuredOutputTests(unittest.TestCase):
    def test_pydantic_contract_rejects_old_wrong_horizons_and_coercion(self):
        try:
            model = trajectory_output_model()
        except ImportError:
            self.skipTest('Pydantic is a Kaggle runtime dependency')
        self.assertEqual(len(model.model_validate_json(json.dumps({'waypoints': [0.0, 1.0] * 50})).waypoints), 100)
        cases = [{'waypoints': [0, 1] * n} for n in (22, 49, 51, 62, 64)]
        cases += [{'waypoints': [0, 1] * 50, 'extra': 1},
                  {'waypoints': [True, 0] * 50}, {'waypoints': ['0', 0] * 50},
                  {'waypoints': [float('inf'), 0] * 50}]
        for value in cases:
            with self.subTest(value=str(value)[:40]), self.assertRaises(ValueError):
                model.model_validate_json(json.dumps(value))

    def test_ready_schema_enforcer_accepts_only_complete_flat_fifty_point_output(self):
        try:
            from lmformatenforcer import JsonSchemaParser
            schema = trajectory_output_model().model_json_schema()
        except ImportError:
            self.skipTest('Schema enforcer is a Kaggle runtime dependency')
        def accepts(text):
            parser = JsonSchemaParser(schema)
            for char in text:
                if char not in parser.get_allowed_characters():
                    return False
                parser = parser.add_character(char)
            return parser.can_end()
        good = json.dumps({'waypoints': [0.0, 1.0] * 50})
        self.assertTrue(accepts(good))
        bad = [json.dumps({'waypoints': [0.0, 1.0] * n}) for n in (22, 49, 51, 62, 64)]
        bad += ['```json\n' + good + '\n```', good[:-1],
                json.dumps({'waypoints': [0, 0, 0] * 50}),
                json.dumps({'waypoints': [True, 0] * 50}),
                json.dumps({'waypoints': [0, 1] * 50, 'extra': 1})]
        for text in bad:
            with self.subTest(text=text[:40]):
                self.assertFalse(accepts(text))


class ZeroShotNotebookTests(unittest.TestCase):
    def test_network_and_install_errors_stop_bootstrap(self):
        import subprocess
        from unittest.mock import patch
        nb = json.loads((ROOT / 'notebooks/04_emma_zero_shot.ipynb').read_text())
        source = ''.join(nb['cells'][1]['source'])
        with patch('subprocess.run', return_value=subprocess.CompletedProcess([], 1)) as run:
            with self.assertRaisesRegex(RuntimeError, 'DNS/Internet is unavailable'):
                exec(source, {})
            self.assertEqual(run.call_count, 1)
        with patch('subprocess.run', side_effect=[subprocess.CompletedProcess([], 0),
                                                  subprocess.CalledProcessError(1, ['pip'])]) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                exec(source, {})
            self.assertEqual(run.call_count, 2)

    def test_standalone_sources_syntax_dev_only_and_empty_outputs(self):
        nb = json.loads((ROOT / 'notebooks/04_emma_zero_shot.ipynb').read_text())
        cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        paths = ['src/models/zero_shot.py', 'src/models/hf_zero_shot.py', 'src/models/trajectory_output.py',
                 'src/models/coarse_zero_shot.py', 'src/evaluation/coarse_axis_diagnostic.py',
                 'src/data/evaluation_manifest.py', 'src/evaluation/zero_shot.py']
        for path in paths:
            expected = '\n'.join(line for line in (ROOT / path).read_text().splitlines()
                                 if not line.startswith('from src.')).strip()
            self.assertIn(expected, [c.strip() for c in cells])
        for source in cells:
            ast.parse('\n'.join(line for line in source.splitlines() if not line.startswith('%pip')))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                self.assertIsNone(cell['execution_count'])
                self.assertFalse(cell['outputs'])
        config = json.loads((ROOT / 'configs/zero_shot_v5.json').read_text())
        self.assertEqual(config['evaluation_role'], 'dev')
        self.assertEqual(config['smoke_scenarios'], 30)
        self.assertFalse(config['training_performed'])
        self.assertTrue(config['model']['revision'])
        holdout_first = json.loads((ROOT / 'results/data_protocol_v4/holdout_manifest.jsonl').read_text().splitlines()[0])
        self.assertNotIn(holdout_first['scenario_key'], json.dumps(nb))
