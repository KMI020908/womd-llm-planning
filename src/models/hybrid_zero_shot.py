"""Frozen-LLM speed/curvature output with deterministic CTRV waypoint generation."""
from dataclasses import replace
import hashlib
import math
import re

from src.data.womd_dataset import Observation, Prediction, ProtocolConfig
from src.models.named_zero_shot import NamedTextPlanner
from src.models.zero_shot import invalid_prediction
from src.evaluation.named_axis_diagnostic import NAMED_OUTPUT_INSTRUCTION


def _rotation_integrals(theta: float) -> tuple[float, float]:
    """Stable sin(theta)/theta and (1-cos(theta))/theta; self-contained for Kaggle."""
    if abs(theta) < 1e-4:
        square = theta * theta
        return 1 - square / 6 + square * square / 120, theta * (0.5 - square / 24 + square * square / 720)
    return math.sin(theta) / theta, (1 - math.cos(theta)) / theta


HYBRID_OUTPUT_INSTRUCTION = '''Return ONLY a compact JSON object with exactly two keys in this order:
{"speed_mps":NUMBER,"curvature_1pm":NUMBER}.
speed_mps is the nonnegative scalar speed in meters per second for the entire next five seconds.
curvature_1pm is signed path curvature in 1/meter for the entire next five seconds: positive turns left,
negative turns right, and zero means straight motion. Use two decimals for speed and four for curvature.
The current measured velocity direction is the initial direction; a deterministic constant-speed
constant-curvature generator will compute all future XY positions. Do not output positions or timestamps.
No markdown, explanation, extra keys, or missing values.'''


def hybrid_output_model() -> type:
    """Require one finite nonnegative speed and one finite signed curvature."""
    from typing import Annotated
    from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

    class HybridMotion(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        speed_mps: Annotated[FiniteFloat, Field(ge=0)]
        curvature_1pm: FiniteFloat

    return HybridMotion


def hybrid_output_pattern() -> str:
    """Constrain the complete two-number JSON without constraining its physical values."""
    number = r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
    return (re.escape('{"speed_mps":') + number
            + re.escape(',"curvature_1pm":') + number + re.escape('}'))


def predict_speed_curvature(observation: Observation, speed_mps: float, curvature_1pm: float,
                            config: ProtocolConfig = ProtocolConfig()) -> Prediction:
    """Integrate constant speed/curvature from current observed pose and direction."""
    if (type(speed_mps) not in (int, float) or type(curvature_1pm) not in (int, float)
            or not math.isfinite(speed_mps) or not math.isfinite(curvature_1pm) or speed_mps < 0):
        raise ValueError('Expected finite nonnegative speed and finite curvature')
    ego = observation.ego_index
    if not observation.agents.valid[ego][-1]:
        raise ValueError('Current ego state must be valid')
    x, y = observation.agents.xyz[ego][-1][:2]
    vx, vy = observation.agents.velocity_xy[ego][-1]
    body_yaw = observation.agents.bbox_yaw[ego][-1]
    if not all(math.isfinite(value) for value in (x, y, vx, vy, body_yaw)):
        raise ValueError('Current ego motion contains nonfinite values')
    measured_speed = math.hypot(vx, vy)
    if measured_speed > 0:
        direction_x, direction_y = vx / measured_speed, vy / measured_speed
    else:
        direction_x, direction_y = math.cos(body_yaw), math.sin(body_yaw)
    initial_vx, initial_vy = speed_mps * direction_x, speed_mps * direction_y
    omega = speed_mps * curvature_1pm
    if not math.isfinite(omega):
        raise ValueError('Nonfinite angular rate')
    points = []
    for time_s in config.target_times_s:
        sinc, cosc = _rotation_integrals(omega * time_s)
        point = (x + time_s * (initial_vx * sinc - initial_vy * cosc),
                 y + time_s * (initial_vx * cosc + initial_vy * sinc))
        if not all(math.isfinite(value) for value in point):
            raise ValueError('Generated trajectory contains nonfinite values')
        points.append(point)
    return Prediction(tuple(points), (True,) * len(points), config.target_times_s)


def with_hybrid_output(messages: list[dict]) -> list[dict]:
    """Replace only position-output wording; preserve the observed scene and motion task."""
    result = [dict(message) for message in messages]
    system = result[0]['content']
    assert system.count(NAMED_OUTPUT_INSTRUCTION) == 1
    system = system.replace(NAMED_OUTPUT_INSTRUCTION, HYBRID_OUTPUT_INSTRUCTION)
    replacements = {
        'The first output point is the position 0.1 seconds AFTER the current state, '
        'then one point every 0.1 seconds.':
            'Output one speed and one curvature for the whole five seconds, not per-step positions.',
        'Every point uses the SAME current ego frame; do not reset the origin at each future step.':
            'The generator preserves the initial direction of the CURRENT measured velocity vector.',
        'Fifty [0,0] positions mean remaining at the current location for the entire five seconds.':
            'Zero speed means remaining at the current location; zero curvature means straight motion.',
    }
    for old, new in replacements.items():
        assert system.count(old) == 1, old
        system = system.replace(old, new)
    result[0]['content'] = system
    return result


class HybridTextPlanner(NamedTextPlanner):
    """Let the LLM choose two motion parameters; compute every coordinate deterministically."""

    def build_messages(self, observation: Observation) -> tuple[list[dict], dict]:
        self._motion_observation = observation
        messages, diagnostics = super().build_messages(observation)
        return with_hybrid_output(messages), {
            **diagnostics, 'output_representation': 'speed_curvature_v1',
            'waypoint_decoder': 'constant_speed_curvature_ctrv_0.1s'}

    def output_constraint(self) -> dict:
        """Use the ready LMFE regex integration for the complete motion JSON."""
        from lmformatenforcer import RegexParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        pattern = hybrid_output_pattern()
        self.last_metadata['output_pattern_sha256'] = hashlib.sha256(pattern.encode()).hexdigest()
        return {'prefix_allowed_tokens_fn': build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer_data, RegexParser(pattern))}

    def parse_output(self, text: str, config: ProtocolConfig) -> tuple[Prediction, str | None]:
        """Reject incomplete output; integrate only a complete validated motion plan."""
        if not hasattr(self, '_motion_observation'):
            raise RuntimeError('Observation must be set before parsing hybrid output')
        try:
            parsed = hybrid_output_model().model_validate_json(text)
            return predict_speed_curvature(
                self._motion_observation, parsed.speed_mps, parsed.curvature_1pm, config), None
        except (ValueError, OverflowError, RecursionError):
            return invalid_prediction(config), 'schema_validation_failed'


INPUT_TRIM_LADDER = (
    ('map_points', 'max_map_points', (96, 64, 48, 32, 16)),
    ('neighbors', 'max_neighbors', (16, 12, 8, 4)),
    ('lights', 'max_lights', (8, 4, 0)),
    ('radius', 'radius_m', (100.0, 80.0, 60.0)),
)


class BudgetedHybridTextPlanner(HybridTextPlanner):
    """Fit the unchanged hybrid request by dropping only the farthest scene entries."""

    def _messages_for(self, observation: Observation, scene: object) -> tuple[list[dict], dict]:
        original_scene = self.scene
        self.scene = scene
        try:
            return super().build_messages(observation)
        finally:
            self.scene = original_scene

    def _prompt_tokens(self, messages: list[dict]) -> int:
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                      add_generation_prompt=True)
        return len(self.tokenizer(rendered, add_special_tokens=False).input_ids)

    def build_messages(self, observation: Observation) -> tuple[list[dict], dict]:
        base_messages, base_diagnostics = self._messages_for(observation, self.scene)
        base_tokens = self._prompt_tokens(base_messages)
        if base_tokens <= self.generation.max_input_tokens:
            return base_messages, {**base_diagnostics, 'input_budget_stage': 'full',
                                   'input_budget_prompt_tokens': base_tokens,
                                   'dropped_scene_entries': {}}
        scene = self.scene
        for stage, field, values in INPUT_TRIM_LADDER:
            for value in values:
                if getattr(scene, field) == value:
                    continue
                scene = replace(scene, **{field: value})
                messages, diagnostics = self._messages_for(observation, scene)
                tokens = self._prompt_tokens(messages)
                if tokens <= self.generation.max_input_tokens:
                    dropped = {
                        'map_points': base_diagnostics['map_points_kept'] - diagnostics['map_points_kept'],
                        'neighbors': base_diagnostics['neighbors_kept'] - diagnostics['neighbors_kept'],
                        'lights': base_diagnostics['light_slots_kept'] - diagnostics['light_slots_kept'],
                    }
                    return messages, {**diagnostics, 'input_budget_stage': stage,
                                      'input_budget_value': value,
                                      'input_budget_prompt_tokens': tokens,
                                      'dropped_scene_entries': dropped}
        raise ValueError('prompt_overflow')
