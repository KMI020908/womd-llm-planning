"""Playground input variants: derived motion, role prompt, reasoning, light-lane tag.

Exploratory knobs for notebooks/06_input_playground.ipynb; none of this is a
versioned result until a knob graduates through preregistration.
"""
import math
import re

from src.data.womd_dataset import Observation
from src.models.hybrid_zero_shot import HYBRID_OUTPUT_INSTRUCTION, hybrid_output_model

LANE_TYPES = (1, 2, 3)

ROLE_SENTENCE = ('You are the motion planner of a self-driving car. '
                 '"Ego" is your own vehicle; predict its future motion.')

REASONING_OUTPUT_INSTRUCTION = '''First write 2-3 short sentences explaining the planned motion from the
observed scene and the route intent. Then, on a new line, return ONLY the compact JSON object
{"speed_mps":NUMBER,"curvature_1pm":NUMBER} with the same meaning as before: nonnegative speed
in meters per second and signed curvature in 1/meter for the entire next five seconds.'''


def derived_motion_summary(observation: Observation) -> dict:
    """Offload arithmetic the LLM is bad at: accel, yaw rate, lane offset."""
    agents = observation.agents
    ego = observation.ego_index
    steps = [t for t, ok in enumerate(agents.valid[ego]) if ok]
    times = observation.history_times_s

    def span() -> float:
        return times[steps[-1]] - times[steps[0]]

    speeds = [math.hypot(*agents.velocity_xy[ego][t]) for t in steps]
    accel = (speeds[-1] - speeds[0]) / span() if len(steps) > 1 else 0.0
    yaws = [agents.bbox_yaw[ego][t] for t in steps]
    yaw_rate = (yaws[-1] - yaws[0]) / span() if len(steps) > 1 else 0.0

    offset = None
    best = None
    for xyz, direction, etype, ok in zip(observation.roadgraph.xyz, observation.roadgraph.direction,
                                         observation.roadgraph.element_type, observation.roadgraph.valid):
        if not ok or etype not in LANE_TYPES:
            continue
        distance = math.hypot(xyz[0], xyz[1])
        if best is None or distance < best:
            best = distance
            norm = math.hypot(direction[0], direction[1]) or 1.0
            offset = (direction[0] * xyz[1] - direction[1] * xyz[0]) / norm
    return {'accel_mps2': round(accel, 2), 'yaw_rate_degps': round(math.degrees(yaw_rate), 2),
            'lane_offset_m': None if offset is None else round(offset, 2)}


def with_role_prompt(messages: list[dict]) -> list[dict]:
    """State the self-driving role; the word "ego" alone is undefined jargon."""
    result = [dict(message) for message in messages]
    result[0]['content'] = ROLE_SENTENCE + '\n' + result[0]['content']
    return result


def with_reasoning_output(messages: list[dict]) -> list[dict]:
    """Ask for 2-3 rationale sentences before the same motion JSON."""
    result = [dict(message) for message in messages]
    assert result[0]['content'].count(HYBRID_OUTPUT_INSTRUCTION) == 1
    result[0]['content'] = result[0]['content'].replace(HYBRID_OUTPUT_INSTRUCTION,
                                                        REASONING_OUTPUT_INSTRUCTION)
    return result


def extract_reasoned_json(text: str) -> str | None:
    """Find the motion JSON anywhere in free text; return None when absent."""
    number = r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
    pattern = re.compile(re.escape('{"speed_mps":') + number
                         + re.escape(',"curvature_1pm":') + number + re.escape('}'))
    match = pattern.search(text)
    if match is None:
        return None
    try:
        hybrid_output_model().model_validate_json(match.group(0))
    except ValueError:
        return None
    return match.group(0)


def ego_lane_light_note(observation: Observation) -> str:
    """Name the traffic light that controls the ego's current lane, if any."""
    road = observation.roadgraph
    lane, best = None, None
    for xyz, etype, element_id, ok in zip(road.xyz, road.element_type, road.element_id, road.valid):
        if ok and etype in LANE_TYPES:
            distance = math.hypot(xyz[0], xyz[1])
            if best is None or distance < best:
                best, lane = distance, element_id
    if lane is None:
        return 'No lane geometry is available near the ego vehicle.'
    lights = observation.lights
    current = len(lights.valid) - 1
    for slot in range(len(lights.valid[current])):
        if lights.valid[current][slot] and lights.lane_id[current][slot] == lane:
            x, y = lights.xyz[current][slot][:2]
            return (f'The traffic light controlling your current lane (id {lane}) '
                    f'shows state {lights.state[current][slot]} at ({x:.2f}, {y:.2f}) m.')
    return f'No traffic light controls your current lane (id {lane}).'
