"""Independently verify downloaded smoke IDs, outputs, failures and CSV aggregates."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.evaluation_manifest import read_evaluation_manifest
from src.evaluation.open_loop import METRIC_NAMES, summarize_rows
from src.evaluation.zero_shot import assert_common_attempts, paired_method_rows
from src.models.zero_shot import parse_trajectory
from src.models.coarse_zero_shot import coarse_output_pattern, interpolate_support_points
from src.models.hybrid_zero_shot import hybrid_output_pattern, predict_speed_curvature
from src.models.profile_zero_shot import profile_output_pattern, integrate_profile
from src.evaluation.axis_diagnostic import make_axis_observation


def _parse_raw_response(text: str, structured_v2: bool, named: bool = False, compact: bool = False):
    """Parse a raw model answer using its declared wire format."""
    if not structured_v2:
        return parse_trajectory(text)

    def unique_object(pairs: list) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate_json_key')
            result[key] = value
        return result

    try:
        obj = json.loads(text, object_pairs_hook=unique_object)
        if compact:
            if type(obj) is not dict or set(obj) != {'points'}:
                raise ValueError('expected_compact_points')
            coordinates = obj['points']
            if (type(coordinates) is not list or len(coordinates) != 20
                    or any(type(value) not in (int, float) or not math.isfinite(value)
                           for value in coordinates)):
                raise ValueError('invalid_compact_trajectory')
            points = interpolate_support_points(coordinates)
            return parse_trajectory(json.dumps({'waypoints': points}, allow_nan=False))
        if named:
            if type(obj) is not dict or set(obj) != {'points'}:
                raise ValueError('expected_named_points')
            points = obj['points']
            if type(points) is not list or len(points) != 50:
                raise ValueError('wrong_named_horizon')
            for index, point in enumerate(points):
                if (type(point) is not dict or set(point) != {'t', 'x', 'y'}
                        or any(type(point[key]) not in (int, float) or not math.isfinite(point[key])
                               for key in ('t', 'x', 'y'))
                        or point['t'] != (index + 1) / 10):
                    raise ValueError('invalid_named_point')
            return parse_trajectory(json.dumps({'waypoints': [[p['x'], p['y']] for p in points]}))
        if type(obj) is not dict or set(obj) != {'waypoints'}:
            raise ValueError('expected_waypoints_object')
        coordinates = obj['waypoints']
        if (type(coordinates) is not list or len(coordinates) != 100
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in coordinates)):
            raise ValueError('invalid_flat_trajectory')
        pairs = [coordinates[index:index + 2] for index in range(0, 100, 2)]
        return parse_trajectory(json.dumps({'waypoints': pairs}, allow_nan=False))
    except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        from src.models.zero_shot import invalid_prediction
        return invalid_prediction(), reason[:160]


def _parse_hybrid_response(text: str, messages: list) -> tuple[object, str | None]:
    """Replay a response using only the current motion recorded in the saved request."""
    def unique_object(pairs: list) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate_json_key')
            result[key] = value
        return result
    try:
        scene = messages[1]['content'].split('from this observed scene:\n', 1)[1]
        scene = scene.split('\nCurrent ego motion', 1)[0]
        current = json.loads(scene)['ego'][-1]
        observation = make_axis_observation(float(current['vx']), float(current['vy']))
        payload = json.loads(text, object_pairs_hook=unique_object)
        assert type(payload) is dict and set(payload) == {'speed_mps', 'curvature_1pm'}
        speed, curvature = payload['speed_mps'], payload['curvature_1pm']
        assert all(type(value) in (int, float) and math.isfinite(value)
                   for value in (speed, curvature)) and speed >= 0
        return predict_speed_curvature(observation, speed, curvature), None
    except (ValueError, AssertionError, KeyError, IndexError, TypeError, OverflowError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        from src.models.zero_shot import invalid_prediction
        return invalid_prediction(), reason[:160]


def _parse_profile_response(text: str, messages: list) -> tuple[object, str | None]:
    """Replay a ten-number profile using only the current motion in the saved request."""
    def unique_object(pairs: list) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate_json_key')
            result[key] = value
        return result
    try:
        scene = messages[1]['content'].split('from this observed scene:\n', 1)[1]
        scene = scene.split('\nCurrent ego motion', 1)[0]
        current = json.loads(scene)['ego'][-1]
        observation = make_axis_observation(float(current['vx']), float(current['vy']))
        payload = json.loads(text, object_pairs_hook=unique_object)
        assert type(payload) is dict and set(payload) == {'profile'}
        values = payload['profile']
        assert type(values) is list and len(values) == 10
        assert all(type(value) in (int, float) and math.isfinite(value) for value in values)
        speeds, curvatures = tuple(values[:5]), tuple(values[5:])
        assert all(value >= 0 for value in speeds)
        return integrate_profile(observation, speeds, curvatures), None
    except (ValueError, AssertionError, KeyError, IndexError, TypeError, OverflowError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        from src.models.zero_shot import invalid_prediction
        return invalid_prediction(), reason[:160]


def _same(expected: object, actual: object, label: str) -> None:
    if isinstance(expected, float):
        if actual is None or not math.isclose(expected, float(actual), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f'Numeric mismatch: {label}')
    elif expected is None:
        if actual not in (None, ''):
            raise ValueError(f'Expected missing value: {label}')
    elif str(expected) != str(actual):
        raise ValueError(f'Mismatch: {label}')


def validate_outputs(directory: Path) -> dict:
    """Check evidence available without exporting raw WOMD/Target into this machine."""
    experiment = json.loads((directory / 'experiment_config.json').read_text())
    versions = {'emma_inspired_zero_shot_v1': 'zero_shot_v1.json',
                'emma_inspired_zero_shot_v2': 'zero_shot_v2.json',
                'emma_inspired_zero_shot_v3': 'zero_shot_v3.json',
                'emma_inspired_zero_shot_v4': 'zero_shot_v4.json',
                'emma_inspired_zero_shot_v5': 'zero_shot_v5.json',
                'emma_inspired_zero_shot_v6': 'zero_shot_v6.json',
                'emma_inspired_zero_shot_v7': 'zero_shot_v7.json',
                'emma_inspired_zero_shot_v8': 'zero_shot_v8.json'}
    expected = json.loads((ROOT / 'configs' / versions[experiment['experiment_id']]).read_text())
    if experiment != expected:
        raise ValueError('Executed experiment differs from local config')
    evaluation = json.loads((directory / 'evaluation_protocol.json').read_text())
    protocol_paths = {
        'shared_evaluation_v1': ('evaluation_v1.json', 'data_protocol_v3'),
        'shared_evaluation_v2': ('evaluation_v2.json', 'data_protocol_v4'),
    }
    if experiment['evaluation_protocol'] not in protocol_paths:
        raise ValueError('Unknown shared evaluation protocol')
    evaluation_name, data_protocol_name = protocol_paths[experiment['evaluation_protocol']]
    if evaluation != json.loads((ROOT / 'configs' / evaluation_name).read_text()):
        raise ValueError('Shared evaluation protocol changed')
    manifest = json.loads((directory / 'run_manifest.json').read_text())
    if any(manifest[k] is not False for k in ('training_performed', 'holdout_accessed', 'closed_loop_performed')):
        raise ValueError('This smoke must not train, read holdout or run closed-loop')
    named = experiment['experiment_id'] == 'emma_inspired_zero_shot_v4'
    compact = experiment['experiment_id'] == 'emma_inspired_zero_shot_v5'
    hybrid = experiment['experiment_id'] in {'emma_inspired_zero_shot_v6',
                                            'emma_inspired_zero_shot_v7',
                                            'emma_inspired_zero_shot_v8'}
    mode = 'bounded_dev_open_loop' if named or compact or hybrid else 'three_dev_scenario_smoke'
    if manifest['model'] != experiment['model'] or manifest['mode'] != mode:
        raise ValueError('Model or mode mismatch')
    digest = hashlib.sha256(json.dumps(experiment, sort_keys=True).encode()).hexdigest()
    if manifest['config_sha256'] != digest:
        raise ValueError('Executed config digest mismatch')
    if manifest['synthetic_tests'] != {'run': experiment.get('expected_synthetic_tests', 9), 'passed': True}:
        raise ValueError('Embedded checks failed')
    for filename, digest in manifest['code_sha256'].items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            archive_name = {'emma_inspired_zero_shot_v1': 'zero_shot_v1',
                            'emma_inspired_zero_shot_v2': 'zero_shot_v2',
                            'emma_inspired_zero_shot_v3': 'zero_shot_v3',
                            'emma_inspired_zero_shot_v4': 'zero_shot_v4'}.get(experiment['experiment_id'])
            snapshot = ROOT / 'experiments/archive' / (archive_name or 'unavailable') / filename
            if (archive_name is None
                    or not snapshot.is_file()
                    or hashlib.sha256(snapshot.read_bytes()).hexdigest() != digest):
                raise ValueError(f'Executed source differs: {filename}')
    records = read_evaluation_manifest((directory / 'dev_manifest.jsonl').read_bytes(), evaluation['roles']['dev'])
    count = experiment['smoke_scenarios']
    keys = [r.scenario_key for r in records[:count]]
    if manifest['ordered_scenario_keys'] != keys or manifest['attempted_scenarios_per_method'] != count:
        raise ValueError('Wrong smoke scenario IDs/count/order')
    pinned_sources = json.loads((ROOT / 'results' / data_protocol_name / 'run_manifest.json').read_text())['sources']
    if manifest['sources'] != [s for s in pinned_sources if s['role'] == 'dev']:
        raise ValueError('Pinned source inventory changed')
    with (directory / 'scenario_metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count * len(experiment['methods']):
        raise ValueError('Wrong number of common attempts')
    for row in rows:
        for field in (*METRIC_NAMES, 'latency_ms'):
            row[field] = float(row[field]) if row[field] else None
        for field in ('target_valid_points', 'record_index', 'timed_calls'):
            row[field] = int(row[field])
        if row['split'] != 'dev' or row['timed_calls'] != 1 or row['latency_ms'] is None or row['latency_ms'] < 0:
            raise ValueError('Wrong role or timing scope')
        if not 0 <= row['target_valid_points'] <= 50:
            raise ValueError('Target validity count is out of range')
        record = next(r for r in records if r.scenario_key == row['scenario_key'])
        if row['record_index'] != record.record_index:
            raise ValueError('Source record locator differs')
        if row['prediction_status'] not in {'ok', 'invalid_output'}:
            raise ValueError('Unexpected prediction status')
        if row['prediction_status'] != 'ok' and any(row[k] is not None for k in METRIC_NAMES):
            raise ValueError('Invalid output received geometric scores')
        _same(row['l2_5s_m'], row['fde_5s_m'], 'FDE@5s')
    methods = experiment['methods']
    assert_common_attempts(rows, keys, methods)
    with (directory / 'aggregate_metrics.csv').open() as stream:
        aggregate = list(csv.DictReader(stream))
    expected_aggregate = summarize_rows(rows)
    if len(aggregate) != len(expected_aggregate):
        raise ValueError('Aggregate count mismatch')
    for expected_row, actual in zip(expected_aggregate, aggregate):
        for field, value in expected_row.items():
            _same(value, actual[field], field)
    with (directory / 'paired_metrics.csv').open() as stream:
        paired = list(csv.DictReader(stream))
    expected_paired = paired_method_rows(rows, keys, methods)
    if len(paired) != len(expected_paired):
        raise ValueError('Paired summary count mismatch')
    for expected_row, actual in zip(expected_paired, paired):
        for field, value in expected_row.items():
            _same(value, actual[field], field)
    predictions = [json.loads(line) for line in (directory / 'predictions.jsonl').read_text().splitlines()]
    if [(p['scenario_key'], p['model_id']) for p in predictions] != [(r['scenario_key'], r['model_id']) for r in rows]:
        raise ValueError('Predictions and metrics attempts differ')
    prediction_lookup = {(p['scenario_key'], p['model_id']): p for p in predictions}
    for prediction, row in zip(predictions, rows):
        points = prediction['waypoints']
        if (prediction['status'] != row['prediction_status'] or len(points) != 50
                or any(len(xy) != 2 or any(not math.isfinite(v) for v in xy) for xy in points)):
            raise ValueError('Prediction output contract differs from metrics')
    responses = [json.loads(line) for line in (directory / 'responses.jsonl').read_text().splitlines()]
    if [r['scenario_key'] for r in responses] != keys:
        raise ValueError('Wrong response IDs/order')
    for response in responses:
        if experiment['experiment_id'] == 'emma_inspired_zero_shot_v8':
            prediction, error = _parse_profile_response(response['raw_response'], response['input_messages'])
        elif hybrid:
            prediction, error = _parse_hybrid_response(response['raw_response'], response['input_messages'])
        else:
            prediction, error = _parse_raw_response(
                response['raw_response'], experiment['model'].get('enforce_output_schema', False),
                named=named, compact=compact)
        saved = prediction_lookup[response['scenario_key'], 'emma_inspired_zero_shot']
        if response['failure_reason'] == 'output_token_limit':
            if saved['status'] != 'invalid_output':
                raise ValueError('Exhausted token budget must be a failure')
        elif prediction.status != saved['status']:
            raise ValueError('Response parse result disagrees with saved status')
        if saved['status'] == 'ok':
            # Replay reconstructs direction from scene text rounded to two decimals;
            # at 5 s this can shift a point by a few centimetres.
            for replayed, stored in zip(prediction.waypoints, saved['waypoints']):
                if not all(math.isclose(float(a), float(b), rel_tol=0, abs_tol=0.05)
                           for a, b in zip(replayed, stored)):
                    raise ValueError('Raw response and saved trajectory differ')
    if experiment['experiment_id'] in {'emma_inspired_zero_shot_v3', 'emma_inspired_zero_shot_v4',
                                       'emma_inspired_zero_shot_v5', 'emma_inspired_zero_shot_v6',
                                       'emma_inspired_zero_shot_v7',
                                       'emma_inspired_zero_shot_v8'}:
        numeric = json.loads((directory / 'numeric_replay.json').read_text())
        if (set(numeric) != {'positive', 'negative', 'mixed', 'exponents'}
                or any(row['passed'] is not True or row['output_tokens'] <= 0
                       for row in numeric.values())):
            raise ValueError('Numeric tokenizer replay did not pass all cases')
        audit = json.loads((directory / 'input_audit.json').read_text())
        if len(audit) != count or {r['scenario_key'] for r in audit} != set(keys):
            raise ValueError('Input audit scenario set differs')
        for record in audit:
            if record['checks_passed'] is not True or not 1 <= record['ego_history_states_checked'] <= 11:
                raise ValueError('Ego input audit failed')
            if any(not math.isfinite(record[name]) or record[name] < 0 for name in
                   ('current_speed_mps', 'observed_history_duration_s', 'observed_history_displacement_m')):
                raise ValueError('Invalid input audit diagnostics')
    if hybrid:
        import re
        profile = experiment['experiment_id'] == 'emma_inspired_zero_shot_v8'
        replay_name = 'profile_replay.json' if profile else 'hybrid_replay.json'
        replay = json.loads((directory / replay_name).read_text())
        pattern = profile_output_pattern() if profile else hybrid_output_pattern()
        expected_pattern = hashlib.sha256(pattern.encode()).hexdigest()
        expected_cases = {'constant', 'varying'} if profile else {'zero', 'signed'}
        if (replay['passed'] is not True or replay['pattern_sha256'] != expected_pattern
                or set(replay['output_token_counts']) != expected_cases):
            raise ValueError('Hybrid/profile tokenizer replay mismatch')
        if manifest.get('gpu_device_count') != 2 or any('T4' not in n for n in manifest['gpu_devices']):
            raise ValueError('Expected exactly two T4 GPUs')
        for response in responses:
            if response['prompt_tokens'] <= experiment['model']['max_input_tokens']:
                if response.get('output_pattern_sha256') != expected_pattern:
                    raise ValueError('Wrong hybrid constraint')
            system = response['input_messages'][0]['content']
            if profile:
                if ('velocity vector continues unchanged' in system or '"profile"' not in system
                        or '"speed_mps"' in system or '"curvature_1pm"' in system):
                    raise ValueError('Wrong profile real scene task')
                expected_repr, expected_decoder = 'speed_curvature_profile_v1', 'piecewise_ctrv_0.1s'
            else:
                if ('velocity vector continues unchanged' in system
                        or '"speed_mps"' not in system or '"curvature_1pm"' not in system):
                    raise ValueError('Wrong hybrid real scene task')
                expected_repr, expected_decoder = 'speed_curvature_v1', 'constant_speed_curvature_ctrv_0.1s'
            if (response.get('input_representation') != 'womd_text_named_ego_v1'
                    or response.get('output_representation') != expected_repr
                    or response.get('waypoint_decoder') != expected_decoder):
                raise ValueError('Wrong hybrid/profile representation')
            saved = prediction_lookup[response['scenario_key'], 'emma_inspired_zero_shot']
            if saved['status'] == 'ok' and re.fullmatch(pattern, response['raw_response']) is None:
                raise ValueError('Hybrid/profile answer violates executed constraint')
    if named:
        import re
        from src.evaluation.named_axis_diagnostic import named_output_pattern
        replay = json.loads((directory / 'named_replay.json').read_text())
        expected_pattern = hashlib.sha256(named_output_pattern().encode()).hexdigest()
        if replay['passed'] is not True or replay['pattern_sha256'] != expected_pattern:
            raise ValueError('Named tokenizer replay mismatch')
        if manifest.get('gpu_device_count') != 2 or any('T4' not in n for n in manifest['gpu_devices']):
            raise ValueError('Expected exactly two T4 GPUs')
        for response in responses:
            if response['prompt_tokens'] <= experiment['model']['max_input_tokens']:
                if response.get('output_pattern_sha256') != expected_pattern:
                    raise ValueError('Wrong named constraint')
            messages = response['input_messages']
            if ('velocity vector continues unchanged' in messages[0]['content']
                    or 'single key "points"' not in messages[0]['content']):
                raise ValueError('Wrong real scene task')
            if response.get('input_representation') != 'womd_text_named_ego_v1':
                raise ValueError('Wrong input representation')
            saved = prediction_lookup[response['scenario_key'], 'emma_inspired_zero_shot']
            if saved['status'] == 'ok' and re.fullmatch(named_output_pattern(), response['raw_response']) is None:
                raise ValueError('Named answer violates executed constraint')
    if compact:
        import re
        replay = json.loads((directory / 'coarse_replay.json').read_text())
        expected_pattern = hashlib.sha256(coarse_output_pattern().encode()).hexdigest()
        if (replay['passed'] is not True or replay['pattern_sha256'] != expected_pattern
                or set(replay['output_token_counts']) != {'zero', 'signed'}):
            raise ValueError('Compact tokenizer replay mismatch')
        if manifest.get('gpu_device_count') != 2 or any('T4' not in n for n in manifest['gpu_devices']):
            raise ValueError('Expected exactly two T4 GPUs')
        for response in responses:
            if response['prompt_tokens'] <= experiment['model']['max_input_tokens']:
                if response.get('output_pattern_sha256') != expected_pattern:
                    raise ValueError('Wrong compact constraint')
            messages = response['input_messages']
            if ('velocity vector continues unchanged' in messages[0]['content']
                    or 'exactly 20 numbers' not in messages[0]['content']
                    or 'first output point is the position 0.1 seconds' in messages[0]['content']):
                raise ValueError('Wrong compact real scene task')
            if (response.get('input_representation') != 'womd_text_named_ego_v1'
                    or response.get('output_representation') != 'flat_support_xy_v1'
                    or response.get('support_points') != 10):
                raise ValueError('Wrong compact input/output representation')
            saved = prediction_lookup[response['scenario_key'], 'emma_inspired_zero_shot']
            if saved['status'] == 'ok' and re.fullmatch(coarse_output_pattern(), response['raw_response']) is None:
                raise ValueError('Compact answer violates executed constraint')
        representation = json.loads((directory / 'representation_diagnostics.json').read_text())
        if representation['selected_support_points'] != 10 or set(representation['results']) != {'5', '10'}:
            raise ValueError('Representation diagnostic candidates differ')
        for support, result in representation['results'].items():
            if (result['scenario_count'] != count
                    or result['support_dt_s'] != 5.0 / int(support)
                    or any(not math.isfinite(result[name]) or result[name] < 0 for name in
                           ('mean_ade_m', 'mean_fde_5s_m', 'max_ade_m', 'max_fde_5s_m'))):
                raise ValueError('Invalid representation diagnostics')
        gate = experiment['acceptance_gate']
        summary_by_method = {row['model_id']: row for row in expected_aggregate}
        ctrv_summary = summary_by_method['ctrv']
        lm_summary = summary_by_method['emma_inspired_zero_shot']
        ade_ratio = (lm_summary['ade_m'] / ctrv_summary['ade_m']
                     if lm_summary['ade_m'] is not None and ctrv_summary['ade_m'] else None)
        fde_ratio = (lm_summary['fde_5s_m'] / ctrv_summary['fde_5s_m']
                     if lm_summary['fde_5s_m'] is not None and ctrv_summary['fde_5s_m'] else None)
        validity_passed = (lm_summary['invalid_predictions'] == 0
                           and lm_summary['attempted_scenarios'] == gate['required_valid_predictions']
                           and all(response['failure_reason'] is None for response in responses))
        expected_acceptance = {
            'scope': gate['scope'], 'validity_passed': validity_passed,
            'valid_predictions': lm_summary['attempted_scenarios'] - lm_summary['invalid_predictions'],
            'required_valid_predictions': gate['required_valid_predictions'],
            'ade_ratio_to_ctrv': ade_ratio, 'fde_5s_ratio_to_ctrv': fde_ratio,
            'ade_max_ratio': gate['ade_max_ratio_to_ctrv'],
            'fde_5s_max_ratio': gate['fde_5s_max_ratio_to_ctrv'],
            'ade_passed': ade_ratio is not None and ade_ratio <= gate['ade_max_ratio_to_ctrv'],
            'fde_5s_passed': fde_ratio is not None and fde_ratio <= gate['fde_5s_max_ratio_to_ctrv']}
        expected_acceptance['passed'] = (validity_passed and expected_acceptance['ade_passed']
                                         and expected_acceptance['fde_5s_passed'])
        if json.loads((directory / 'acceptance.json').read_text()) != expected_acceptance:
            raise ValueError('Acceptance gate result differs')
    return {'selected_scenarios': len(keys), 'attempts': len(rows), 'summary': expected_aggregate,
            'paired': expected_paired, 'lm_diagnostics': [{k: r.get(k) for k in
                ('scenario_key', 'prompt_tokens', 'generated_tokens', 'failure_reason', 'planner_elapsed_s')}
                for r in responses],
            'files': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                      for p in sorted(directory.iterdir()) if p.is_file()},
            'limitation': 'Aggregates, IDs/masks, code/config and raw-response parsing reproduced; per-scenario distances not recomputed without raw Target.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_outputs(args.directory), ensure_ascii=False, indent=2))
