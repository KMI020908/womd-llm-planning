"""Compact frozen-LLM trajectory output with a fixed linear waypoint decoder."""
import hashlib
import json
import math
import re

from src.data.womd_dataset import Prediction, ProtocolConfig
from src.models.named_zero_shot import NamedTextPlanner
from src.models.zero_shot import invalid_prediction, parse_trajectory
from src.evaluation.named_axis_diagnostic import NAMED_OUTPUT_INSTRUCTION


SUPPORT_POINTS = 10
COARSE_OUTPUT_INSTRUCTION = '''Return ONLY a compact JSON object with the single key "points" and exactly 20 numbers
in alternating order [x1,y1,x2,y2,...,x10,y10]. These are ten absolute support positions
in meters within the SAME CURRENT ego frame at times 0.5,1.0,1.5,...,5.0 seconds.
They are not displacements between consecutive steps. Use two decimal places.
A fixed piecewise-linear decoder will interpolate them onto the required 0.1-second grid.
No markdown, explanation, timestamps, extra keys, or missing numbers. No current-time point.'''


def coarse_output_model(support_points: int = SUPPORT_POINTS) -> type:
    """Require exactly two finite strict numeric coordinates per support point."""
    from typing import Annotated
    from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

    class CoarseTrajectory(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        points: Annotated[list[FiniteFloat], Field(min_length=2 * support_points,
                                                   max_length=2 * support_points)]

    return CoarseTrajectory


def coarse_output_pattern(support_points: int = SUPPORT_POINTS) -> str:
    """Constrain a flat JSON array without making the LLM generate timestamps."""
    if type(support_points) is not int or support_points <= 0:
        raise ValueError('support_points must be a positive integer')
    number = r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
    return (re.escape('{"points":[') + re.escape(',').join([number] * (2 * support_points))
            + re.escape(']}'))


def interpolate_support_points(coordinates: list, config: ProtocolConfig = ProtocolConfig(),
                               support_points: int = SUPPORT_POINTS) -> tuple:
    """Interpolate complete support XY from the current origin onto the common grid."""
    if (type(support_points) is not int or support_points <= 0
            or config.future_steps % support_points):
        raise ValueError('support_points must evenly divide the future grid')
    if (type(coordinates) is not list or len(coordinates) != 2 * support_points
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in coordinates)):
        raise ValueError('Expected complete finite support coordinates')
    anchors = [(0.0, 0.0)] + [(float(coordinates[i]), float(coordinates[i + 1]))
                              for i in range(0, len(coordinates), 2)]
    stride = config.future_steps // support_points
    points = []
    for index in range(1, config.future_steps + 1):
        segment = (index - 1) // stride
        alpha = ((index - 1) % stride + 1) / stride
        first, second = anchors[segment], anchors[segment + 1]
        points.append((first[0] + alpha * (second[0] - first[0]),
                       first[1] + alpha * (second[1] - first[1])))
    return tuple(points)


def with_coarse_output(messages: list[dict]) -> list[dict]:
    """Replace only V4's named-output wording and its conflicting time-grid phrases."""
    result = [dict(message) for message in messages]
    system = result[0]['content']
    assert system.count(NAMED_OUTPUT_INSTRUCTION) == 1
    system = system.replace(NAMED_OUTPUT_INSTRUCTION, COARSE_OUTPUT_INSTRUCTION)
    replacements = {
        'The first output point is the position 0.1 seconds AFTER the current state, '
        'then one point every 0.1 seconds.':
            'The first output pair is the position 0.5 seconds AFTER the current state, '
            'then one pair every 0.5 seconds.',
        'Fifty [0,0] positions mean remaining at the current location for the entire five seconds.':
            'Ten [0,0] support positions mean remaining at the current location for the entire five seconds.',
    }
    for old, new in replacements.items():
        assert system.count(old) == 1, old
        system = system.replace(old, new)
    result[0]['content'] = system
    return result


class CoarseTextPlanner(NamedTextPlanner):
    """Keep V4's named scene input, but emit ten XY and decode them deterministically."""

    def build_messages(self, observation: object) -> tuple[list[dict], dict]:
        messages, diagnostics = super().build_messages(observation)
        return with_coarse_output(messages), {
            **diagnostics, 'output_representation': 'flat_support_xy_v1',
            'support_points': SUPPORT_POINTS, 'support_dt_s': 0.5,
            'waypoint_decoder': 'origin_anchored_piecewise_linear_0.1s'}

    def output_constraint(self) -> dict:
        """Use the ready LMFE regex integration for exactly twenty JSON numbers."""
        from lmformatenforcer import RegexParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        pattern = coarse_output_pattern()
        self.last_metadata['output_pattern_sha256'] = hashlib.sha256(pattern.encode()).hexdigest()
        return {'prefix_allowed_tokens_fn': build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer_data, RegexParser(pattern))}

    def parse_output(self, text: str, config: ProtocolConfig) -> tuple[Prediction, str | None]:
        """Reject incomplete output; interpolate only a complete validated support plan."""
        try:
            parsed = coarse_output_model().model_validate_json(text)
            points = interpolate_support_points(parsed.points, config)
            return parse_trajectory(json.dumps({'waypoints': points}, allow_nan=False), config)
        except (ValueError, OverflowError, RecursionError):
            return invalid_prediction(config), 'schema_validation_failed'
