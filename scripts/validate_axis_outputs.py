"""Verify synthetic axis outputs, exact requests, reference scores and provenance."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.axis_diagnostic import AXIS_CASES, make_axis_observation, axis_messages, score_axis_points
from src.models.zero_shot import SceneTextConfig, scene_text
from src.evaluation.named_axis_diagnostic import named_axis_messages, named_output_pattern
from src.evaluation.named_input_diagnostic import named_input_axis_messages, named_ego_scene_text
from src.evaluation.coarse_axis_diagnostic import coarse_axis_messages
from src.evaluation.hybrid_axis_diagnostic import hybrid_axis_messages
from src.models.coarse_zero_shot import coarse_output_pattern, interpolate_support_points
from src.models.hybrid_zero_shot import hybrid_output_pattern, predict_speed_curvature
from scripts.validate_zero_shot_outputs import _parse_raw_response


def compare(expected: object, actual: object) -> None:
    """Compare JSON-compatible scores without treating bool as an arbitrary number."""
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            compare(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual)
        for first, second in zip(expected, actual):
            compare(first, second)
    elif isinstance(expected, float):
        assert math.isfinite(actual) and math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-9)
    else:
        assert expected == actual


def validate(directory: Path) -> dict:
    """Reproduce scores and ensure no synthetic reference was supplied in the prompt."""
    config = json.loads((directory / 'experiment_config.json').read_text())
    compact = config['experiment_id'] == 'axis_compact14b_v1'
    hybrid = config['experiment_id'] == 'axis_hybrid14b_v1'
    named_input = compact or hybrid or config['experiment_id'] in {'axis_named_input_v1', 'axis_qwen14b_v1'}
    named = config['experiment_id'] in {'axis_named_v1', 'axis_named_input_v1', 'axis_qwen14b_v1'}
    filename = config['experiment_id'] + '.json'
    assert config == json.loads((ROOT / 'configs' / filename).read_text())
    manifest = json.loads((directory / 'run_manifest.json').read_text())
    assert manifest['config_sha256'] == hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    assert manifest['experiment_id'] == config['experiment_id']
    assert manifest['synthetic_tests'] == {'run': config.get('synthetic_tests', 5), 'passed': True}
    assert len(manifest['gpu_devices']) == 2 and all('T4' in name for name in manifest['gpu_devices'])
    assert all(manifest[key] is False for key in ('training_performed', 'womd_accessed', 'holdout_accessed'))
    for filename, digest in manifest['code_sha256'].items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            snapshot = ROOT / 'experiments/archive' / config['experiment_id'] / filename
            assert snapshot.is_file() and hashlib.sha256(snapshot.read_bytes()).hexdigest() == digest, filename
    records = [json.loads(line) for line in (directory / 'responses.jsonl').read_text().splitlines()]
    assert len(records) == 6 and [r['case'] for r in records] == [c[0] for c in AXIS_CASES]
    for record, (name, vx, vy) in zip(records, AXIS_CASES):
        assert (record['vx_mps'], record['vy_mps']) == (vx, vy)
        observation = make_axis_observation(vx, vy)
        message_builder = (hybrid_axis_messages if hybrid else coarse_axis_messages if compact
                           else named_input_axis_messages if named_input
                           else named_axis_messages if named else axis_messages)
        messages, _ = message_builder(observation, SceneTextConfig(**config['scene']), config['model']['prompt_revision'])
        assert record['input_messages'] == messages, name
        assert record['scene_sha256'] == hashlib.sha256(scene_text(observation)[0].encode()).hexdigest()
        if named_input:
            encoded = named_ego_scene_text(observation, SceneTextConfig(**config['scene']))[0]
            assert record['input_scene_sha256'] == hashlib.sha256(encoded.encode()).hexdigest()
            assert record['input_representation'] == 'womd_text_named_ego_v1'
        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError('Duplicate JSON key')
                obj[key] = value
            return obj
        if hybrid:
            try:
                payload = json.loads(record['raw_response'], object_pairs_hook=unique_object)
                assert type(payload) is dict and set(payload) == {'speed_mps', 'curvature_1pm'}
                speed, curvature = payload['speed_mps'], payload['curvature_1pm']
                assert all(type(value) in (int, float) and math.isfinite(value)
                           for value in (speed, curvature)) and speed >= 0
                prediction = predict_speed_curvature(observation, speed, curvature)
                parsed = prediction.waypoints
                error = None
            except (ValueError, AssertionError):
                error = 'invalid_hybrid_response'
                parsed = None
        elif compact:
            try:
                payload = json.loads(record['raw_response'], object_pairs_hook=unique_object)
                assert type(payload) is dict and set(payload) == {'points'}
                coordinates = payload['points']
                assert type(coordinates) is list and len(coordinates) == 20
                assert all(type(value) in (int, float) and math.isfinite(value) for value in coordinates)
                parsed = interpolate_support_points(coordinates)
                error = None
            except (ValueError, AssertionError):
                error = 'invalid_compact_response'
                parsed = None
        elif named:
            try:
                payload = json.loads(record['raw_response'], object_pairs_hook=unique_object)
                assert type(payload) is dict and set(payload) == {'points'}
                assert type(payload['points']) is list and len(payload['points']) == 50
                parsed = []
                for i, point in enumerate(payload['points']):
                    assert type(point) is dict and set(point) == {'t', 'x', 'y'}
                    assert all(type(point[key]) in (int, float) and math.isfinite(point[key]) for key in point)
                    assert point['t'] == (i + 1) / 10
                    parsed.append([point['x'], point['y']])
                error = None
            except (ValueError, AssertionError):
                error = 'invalid_named_response'
                parsed = None
        else:
            prediction, error = _parse_raw_response(record['raw_response'], True)
            parsed = prediction.waypoints
        if record['status'] == 'ok':
            assert error is None
            compare(parsed, record['points'])
            compare(score_axis_points(record['points'], vx, vy, config['tolerance_m']), record['scores'])
            # Direct independent calculation over all nominal future times.
            distances = [math.hypot(point[0] - vx * t / 10, point[1] - vy * t / 10)
                         for t, point in enumerate(record['points'], 1)]
            compare(sum(distances) / 50, record['scores']['ade_m'])
            compare(distances[-1], record['scores']['fde_5s_m'])
        else:
            assert record['status'] == 'invalid_output' and record['failure_reason']
        assert record['prompt_tokens'] <= config['model']['max_input_tokens']
        assert record['generated_tokens'] <= config['model']['max_new_tokens']
    if hybrid:
        replay = json.loads((directory / 'hybrid_replay.json').read_text())
        assert replay['passed'] is True and set(replay['output_token_counts']) == {'zero', 'signed'}
        assert replay['pattern_sha256'] == hashlib.sha256(hybrid_output_pattern().encode()).hexdigest()
        assert max(replay['output_token_counts'].values()) < config['model']['max_new_tokens']
        for record in records:
            assert record['output_pattern_sha256'] == replay['pattern_sha256']
            assert record['output_representation'] == 'speed_curvature_v1'
            assert record['waypoint_decoder'] == 'constant_speed_curvature_ctrv_0.1s'
            if record['status'] == 'ok':
                import re
                assert re.fullmatch(hybrid_output_pattern(), record['raw_response']) is not None
    if compact:
        replay = json.loads((directory / 'coarse_replay.json').read_text())
        assert replay['passed'] is True and set(replay['output_token_counts']) == {'zero', 'signed'}
        assert replay['pattern_sha256'] == hashlib.sha256(coarse_output_pattern().encode()).hexdigest()
        assert max(replay['output_token_counts'].values()) < config['model']['max_new_tokens']
        for record in records:
            assert record['output_pattern_sha256'] == replay['pattern_sha256']
            assert record['output_representation'] == 'flat_support_xy_v1' and record['support_points'] == 10
            if record['status'] == 'ok':
                import re
                assert re.fullmatch(coarse_output_pattern(), record['raw_response']) is not None
    if named:
        replay = json.loads((directory / 'named_replay.json').read_text())
        assert replay['passed'] is True and set(replay['output_token_counts']) == {'zero', 'signed'}
        assert replay['pattern_sha256'] == hashlib.sha256(named_output_pattern().encode()).hexdigest()
        assert max(replay['output_token_counts'].values()) < config['model']['max_new_tokens']
    if config['experiment_id'] in {'axis_qwen14b_v1', 'axis_compact14b_v1', 'axis_hybrid14b_v1'}:
        resources = json.loads((directory / 'resources.json').read_text())
        assert resources == manifest['resource_inventory']
        assert resources['disk_free_bytes'] >= config['resource_preflight']['minimum_free_disk_bytes']
        assert manifest['peak_allocated_bytes'] <= resources['gpu0_total_bytes']
    moving = [r for r in records if r['status'] == 'ok' and (r['vx_mps'] or r['vy_mps'])]
    transforms = ({name: sum(r['scores']['transform_ade_m'][name] for r in moving) / len(moving)
                   for name in moving[0]['scores']['transform_ade_m']} if moving else {})
    summary = {'attempts': len(records), 'valid': sum(r['status'] == 'ok' for r in records),
               'within_tolerance': sum(r.get('scores', {}).get('within_tolerance', False) for r in records),
               'moving_valid': len(moving), 'moving_transform_mean_ade_m': transforms,
               'axis_confusion_cases': [r['case'] for r in records if r.get('scores', {}).get('axis_confusion_evidence')]}
    compare(summary, json.loads((directory / 'summary.json').read_text()))
    return {'summary': summary, 'cases': [{k: r.get(k) for k in
              ('case', 'status', 'scores', 'prompt_tokens', 'generated_tokens', 'generation_elapsed_s')}
              for r in records], 'gpu_devices': manifest['gpu_devices'],
            'files': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                      for p in sorted(directory.iterdir()) if p.is_file()},
            'scope': 'Synthetic constant-velocity calibration only; exact requests, raw parsing and reference scores checked.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.directory), indent=2))
