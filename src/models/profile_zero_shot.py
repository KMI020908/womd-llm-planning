"""Five-pair speed/curvature profile with a deterministic piecewise-CTRV decoder."""
import hashlib
import math
import re

from src.data.womd_dataset import Observation, Prediction, ProtocolConfig
from src.models.hybrid_zero_shot import BudgetedHybridTextPlanner, HYBRID_OUTPUT_INSTRUCTION, with_hybrid_output
from src.models.zero_shot import invalid_prediction

PROFILE_TIMES_S = (1.0, 2.0, 3.0, 4.0, 5.0)
PROFILE_STEPS = len(PROFILE_TIMES_S)
NONDEGENERATE_SPEED_MPS = 0.1
NONDEGENERATE_CURVATURE_1PM = 1e-4

PROFILE_OUTPUT_INSTRUCTION = '''Return ONLY a compact JSON object with the single key "profile" and exactly 10 numbers
in this order: [v1,v2,v3,v4,v5,k1,k2,k3,k4,k5].
v1..v5 are nonnegative scalar speeds in meters per second at the fixed times 1,2,3,4,5 seconds.
k1..k5 are signed path curvatures in 1/meter at those same times: positive turns left,
negative turns right, zero means straight. Use two decimals for speeds and four for curvatures.
Between these times each pair stays constant. A deterministic piecewise-constant CTRV generator
computes all future XY positions with continuous heading from the CURRENT measured velocity
direction, or body heading if the measured speed is zero.
Do not output positions or timestamps. No markdown, explanation, extra keys, or missing numbers.'''


def profile_output_model() -> type:
    """Require exactly ten finite numbers with nonnegative speeds in the first five."""
    from typing import Annotated
    from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

    class ProfileMotion(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)

        profile: Annotated[list[FiniteFloat], Field(min_length=2 * PROFILE_STEPS,
                                                     max_length=2 * PROFILE_STEPS)]

        @field_validator('profile')
        @classmethod
        def speeds_nonnegative(cls, values: list) -> list:
            if any(value < 0 for value in values[:PROFILE_STEPS]):
                raise ValueError('Speeds must be nonnegative')
            return values

    return ProfileMotion


def profile_output_pattern() -> str:
    """Constrain one flat ten-number JSON array, as already validated for compact output."""
    number = r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
    return (re.escape('{"profile":[') + re.escape(',').join([number] * (2 * PROFILE_STEPS))
            + re.escape(']}'))


def parse_profile(text: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate the complete profile before any integration; never repair partial output."""
    parsed = profile_output_model().model_validate_json(text).profile
    speeds = tuple(float(value) for value in parsed[:PROFILE_STEPS])
    curvatures = tuple(float(value) for value in parsed[PROFILE_STEPS:])
    return speeds, curvatures


def _advance(state: tuple[float, float, float], speed: float, curvature: float,
             duration_s: float) -> tuple[float, float, float]:
    """Integrate constant speed/curvature analytically; keep heading continuous."""
    x, y, heading = state
    omega = speed * curvature
    if abs(omega) < 1e-8:
        return (x + speed * duration_s * math.cos(heading),
                y + speed * duration_s * math.sin(heading), heading)
    end_heading = heading + omega * duration_s
    scale = speed / omega
    return (x + scale * (math.sin(end_heading) - math.sin(heading)),
            y + scale * (math.cos(heading) - math.cos(end_heading)), end_heading)


def integrate_profile(observation: Observation, speeds: tuple[float, ...],
                      curvatures: tuple[float, ...],
                      config: ProtocolConfig = ProtocolConfig()) -> Prediction:
    """Build the common 50-step grid from five piecewise-constant kinematic pairs."""
    if len(speeds) != PROFILE_STEPS or len(curvatures) != PROFILE_STEPS:
        raise ValueError('Expected five speeds and five curvatures')
    if (not all(type(value) in (int, float) and math.isfinite(value) for value in (*speeds, *curvatures))
            or any(value < 0 for value in speeds)):
        raise ValueError('Expected finite speeds and curvatures with nonnegative speeds')
    ego = observation.ego_index
    if not observation.agents.valid[ego][-1]:
        raise ValueError('Current ego state must be valid')
    x, y = observation.agents.xyz[ego][-1][:2]
    vx, vy = observation.agents.velocity_xy[ego][-1]
    body_yaw = observation.agents.bbox_yaw[ego][-1]
    if not all(math.isfinite(value) for value in (x, y, vx, vy, body_yaw)):
        raise ValueError('Current ego motion contains nonfinite values')
    measured = math.hypot(vx, vy)
    heading = math.atan2(vy, vx) if measured > 0 else body_yaw

    states = [(float(x), float(y), float(heading))]
    for speed, curvature in zip(speeds, curvatures):
        states.append(_advance(states[-1], speed, curvature, 1.0))

    points = []
    for time_s in config.target_times_s:
        index = min(PROFILE_STEPS, max(1, math.ceil(round(float(time_s), 6))))
        point = _advance(states[index - 1], speeds[index - 1], curvatures[index - 1],
                         float(time_s) - (index - 1))
        if not all(math.isfinite(value) for value in point[:2]):
            raise ValueError('Generated trajectory contains nonfinite values')
        points.append(point[:2])
    return Prediction(tuple(points), (True,) * len(points), config.target_times_s)


def profile_diagnostics(speeds: tuple[float, ...], curvatures: tuple[float, ...]) -> dict:
    """Report profile spread; a constant five-copy answer is explicitly degenerate."""
    speed_range = max(speeds) - min(speeds)
    curvature_range = max(curvatures) - min(curvatures)
    return {
        'speed_range_mps': speed_range,
        'curvature_range_1pm': curvature_range,
        'profile_non_degenerate': (speed_range > NONDEGENERATE_SPEED_MPS
                                   or curvature_range > NONDEGENERATE_CURVATURE_1PM),
    }


def with_profile_output(messages: list[dict]) -> list[dict]:
    """Replace only the hybrid output wording; preserve the observed scene and input."""
    result = [dict(message) for message in messages]
    system = result[0]['content']
    assert system.count(HYBRID_OUTPUT_INSTRUCTION) == 1
    system = system.replace(HYBRID_OUTPUT_INSTRUCTION, PROFILE_OUTPUT_INSTRUCTION)
    replacements = {
        'Output one speed and one curvature for the whole five seconds, not per-step positions.':
            'Output five speeds and five curvatures at the fixed times 1..5 s, not per-step positions.',
        'The generator preserves the initial direction of the CURRENT measured velocity vector.':
            'The generator preserves heading continuity across the five piecewise-constant intervals.',
        'Zero speed means remaining at the current location; zero curvature means straight motion.':
            'Zero speeds mean remaining at the current location; zero curvatures mean straight motion.',
    }
    for old, new in replacements.items():
        assert system.count(old) == 1, old
        system = system.replace(old, new)
    result[0]['content'] = system
    return result


class ProfileTextPlanner(BudgetedHybridTextPlanner):
    """Let the LLM output five motion pairs; integrate all coordinates deterministically."""

    def build_messages(self, observation: Observation) -> tuple[list[dict], dict]:
        messages, diagnostics = super().build_messages(observation)
        return with_profile_output(messages), {
            **diagnostics, 'output_representation': 'speed_curvature_profile_v1',
            'waypoint_decoder': 'piecewise_ctrv_0.1s', 'profile_times_s': list(PROFILE_TIMES_S)}

    def output_constraint(self) -> dict:
        from lmformatenforcer import RegexParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        pattern = profile_output_pattern()
        self.last_metadata['output_pattern_sha256'] = hashlib.sha256(pattern.encode()).hexdigest()
        return {'prefix_allowed_tokens_fn': build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer_data, RegexParser(pattern))}

    def parse_output(self, text: str, config: ProtocolConfig) -> tuple[Prediction, str | None]:
        if not hasattr(self, '_motion_observation'):
            raise RuntimeError('Observation must be set before parsing profile output')
        try:
            speeds, curvatures = parse_profile(text)
            prediction = integrate_profile(self._motion_observation, speeds, curvatures, config)
        except (ValueError, OverflowError, RecursionError):
            return invalid_prediction(config), 'schema_validation_failed'
        self.last_metadata.update(profile_diagnostics(speeds, curvatures))
        return prediction, None
