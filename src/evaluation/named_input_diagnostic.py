"""Name every ego-history value without changing the synthetic scene information."""
import hashlib
import json

from src.models.zero_shot import scene_text
from src.evaluation.axis_diagnostic import make_axis_observation
from src.evaluation.named_axis_diagnostic import named_axis_messages, run_named_axis_case


def named_ego_scene_text(observation: object, scene: object) -> tuple[str, dict]:
    """Replace ego rows with named past/current records at the original precision."""
    original, diagnostics = scene_text(observation, scene)
    payload = json.loads(original)
    columns = payload['agent_columns']
    payload['ego'] = [({'t': t, **dict(zip(columns, row))} if row is not None
                       else {'t': t, 'valid': False})
                      for t, row in zip(payload['ego_times_s'], payload['ego'])]
    payload['format'] = 'womd_text_named_ego_v1'
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(',', ':')), diagnostics


def named_input_axis_messages(observation: object, scene: object, revision: str) -> tuple[list[dict], dict]:
    """Keep the named-output system instruction and replace only the scene encoding."""
    messages, diagnostics = named_axis_messages(observation, scene, revision)
    old_text, _ = scene_text(observation, scene)
    new_text, _ = named_ego_scene_text(observation, scene)
    assert messages[1]['content'].count(old_text) == 1
    messages[1]['content'] = messages[1]['content'].replace(old_text, new_text, 1)
    return messages, diagnostics


def run_named_input_axis_case(planner: object, name: str, vx: float, vy: float) -> dict:
    """Use the unchanged named-output generation with the alternative input encoding."""
    result = run_named_axis_case(planner, name, vx, vy, message_builder=named_input_axis_messages)
    encoded, _ = named_ego_scene_text(make_axis_observation(vx, vy), planner.scene)
    result['input_scene_sha256'] = hashlib.sha256(encoded.encode()).hexdigest()
    result['input_representation'] = 'womd_text_named_ego_v1'
    return result
