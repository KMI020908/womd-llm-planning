"""Observation and tokenizer checks before a bounded prompt-development run."""
import json
import math

from src.data.womd_dataset import Observation
from src.models.zero_shot import SceneTextConfig, scene_text
from src.models.trajectory_output import trajectory_output_model


def audit_ego_input(raw: dict, observation: Observation,
                   scene: SceneTextConfig = SceneTextConfig()) -> dict:
    """Check raw past/current ego rotation and serialized values; never read future."""
    ego = observation.ego_index
    text, diagnostics = scene_text(observation, scene)
    payload = json.loads(text)
    origin = [float(raw[f'state/current/{key}'][ego]) for key in ('x', 'y', 'z')]
    heading = float(raw['state/current/bbox_yaw'][ego])
    c, s = math.cos(heading), math.sin(heading)
    checked = 0
    for t in range(11):
        part, index = ('past', ego * 10 + t) if t < 10 else ('current', ego)
        valid = bool(raw[f'state/{part}/valid'][index])
        assert valid == observation.agents.valid[ego][t]
        serialized = payload['ego'][t]
        if not valid:
            assert serialized is None
            continue
        values = [float(raw[f'state/{part}/{key}'][index]) for key in
                  ('x', 'y', 'z', 'velocity_x', 'velocity_y', 'bbox_yaw',
                   'vel_yaw', 'length', 'width', 'height')]
        dx, dy, dz = (values[i] - origin[i] for i in range(3))
        expected = [c * dx + s * dy, -s * dx + c * dy, dz,
                    c * values[3] + s * values[4], -s * values[3] + c * values[4]]
        expected += [math.atan2(math.sin(v - heading), math.cos(v - heading))
                     for v in values[5:7]] + values[7:]
        actual = [*observation.agents.xyz[ego][t], *observation.agents.velocity_xy[ego][t],
                  observation.agents.bbox_yaw[ego][t], observation.agents.velocity_yaw[ego][t],
                  *observation.agents.size_lwh[ego][t]]
        assert all(math.isclose(a, b, abs_tol=1e-8) for a, b in zip(expected, actual))
        assert serialized == [round(v, scene.decimal_places) + 0.0 for v in expected]
        assert math.isclose(math.hypot(*expected[3:5]), math.hypot(*values[3:5]), abs_tol=1e-8)
        checked += 1
    assert payload['ego_times_s'] == list(observation.history_times_s)
    assert payload['ego'][-1][:3] == [0.0, 0.0, 0.0]
    current = payload['ego'][-1]
    valid_indices = [i for i, value in enumerate(payload['ego']) if value is not None]
    first = valid_indices[0]
    displacement = math.hypot(*payload['ego'][first][:2])
    return {'checks_passed': True, 'ego_history_states_checked': checked,
            'current_speed_mps': math.hypot(*current[3:5]),
            'observed_history_duration_s': -payload['ego_times_s'][first],
            'observed_history_displacement_m': displacement, **diagnostics}


def check_numeric_tokenizer(tokenizer: object) -> dict:
    """Replay varied synthetic JSON through the actual production prefix hook."""
    import torch
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn)

    model = trajectory_output_model()
    schema = model.model_json_schema()
    data = build_token_enforcer_tokenizer_data(tokenizer)
    cases = {'positive': [round((i + 1) * 1.23, 2) for i in range(100)],
             'negative': [-round((i + 1) * 1.23, 2) for i in range(100)],
             'mixed': [0.01, -0.01, 10.25, -10.25, 99.99, -99.99, 100.0, -100.0, 0.0, -0.0] * 10,
             'exponents': [1e-5, -1e-5, 1e5, -1e5] * 25}
    result = {}
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': 'Synthetic format check.'}],
                                           tokenize=False, add_generation_prompt=True)
    for name, values in cases.items():
        text = json.dumps({'waypoints': values}, separators=(',', ':'), allow_nan=False)
        assert len(model.model_validate_json(text).waypoints) == 100
        callback = build_transformers_prefix_allowed_tokens_fn(data, JsonSchemaParser(schema))
        sequence = tokenizer(prompt, add_special_tokens=False).input_ids
        tokens = tokenizer(text, add_special_tokens=False).input_ids
        allowed = callback(0, torch.tensor(sequence))
        for index, token in enumerate(tokens):
            assert token in allowed, (name, index, tokenizer.decode([token]))
            sequence.append(token)
            allowed = callback(0, torch.tensor(sequence))
        assert tokenizer.eos_token_id in allowed, name
        result[name] = {'passed': True, 'output_tokens': len(tokens)}
    return result
