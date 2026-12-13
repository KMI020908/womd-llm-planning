"""Playground input variants: derived motion, role prompt, reasoning, light-lane tag.

Exploratory knobs for notebooks/06_input_playground.ipynb; none of this is a
versioned result until a knob graduates through preregistration.
"""
import json
import math
import re

from src.data.womd_dataset import Observation
from src.models.hybrid_zero_shot import HYBRID_OUTPUT_INSTRUCTION, hybrid_output_model

LANE_TYPES = (1, 2, 3)

MAP_TYPE_NAMES = {1: 'freeway_lane', 2: 'lane', 3: 'bike_lane', 15: 'road_edge',
                  16: 'road_edge', 17: 'stop_sign', 18: 'crosswalk', 19: 'speed_bump'}
AGENT_TYPE_NAMES = {0: 'unknown', 1: 'vehicle', 2: 'pedestrian', 3: 'cyclist', 4: 'other'}
LIGHT_STATE_NAMES = {0: 'unknown', 1: 'arrow_stop', 2: 'arrow_caution', 3: 'arrow_go',
                     4: 'stop', 5: 'caution', 6: 'go', 7: 'flashing_stop', 8: 'flashing_caution'}
LEGEND_PREFIXES = ('Map types:', 'Agent types:', 'Traffic lights:',
                   '17 stop sign,', '5 caution,')

COMPACT_SYSTEM = '''You are the motion planner of a self-driving car. Predict the motion of your own
vehicle ("ego") for the next 5 seconds from the observed scene in the user message.

SCENE FORMAT
- Coordinates: CURRENT ego frame, x forward, y left, meters. Your current position
  is the origin; that does not mean you are stationary.
- Null means unobserved, not zero.
- Map entities are ordered polylines; "yours" marks your current lane, "controls"
  links a traffic light to a lane.
- The route intent, when given, is a navigation command to follow.

TASK
Return ONLY a compact JSON object with exactly two keys in this order:
{"speed_mps":NUMBER,"curvature_1pm":NUMBER}
- speed_mps: nonnegative scalar speed in m/s, two decimals.
- curvature_1pm: signed path curvature in 1/m, four decimals; positive turns left,
  negative right, zero straight.
- A deterministic generator integrates these constants over the full 5 seconds,
  starting from the CURRENT measured velocity direction. Do not output positions
  or timestamps. No markdown, explanation, extra keys, or missing values.

RULES
- Stay consistent with the measured velocity and history; account for road
  geometry, other actors and signals.
- Zero speed means staying in place; zero curvature means straight motion.
- Stopping is allowed when warranted; do not invent a stop or a turn without
  scene evidence.'''


def with_compact_system(messages: list[dict]) -> list[dict]:
    """Replace the whole system prompt with the compact structured version."""
    result = [dict(message) for message in messages]
    result[0]['content'] = COMPACT_SYSTEM
    return result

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


def _user_payload(content: str) -> tuple[str, dict, str]:
    """Split the scene JSON from its instruction prefix and motion suffix."""
    index = content.index('{')
    payload, end = json.JSONDecoder().raw_decode(content, index)
    return content[:index], payload, content[end:]


def _dump_payload(prefix: str, payload: dict, suffix: str) -> str:
    return (prefix + json.dumps(payload, ensure_ascii=True, allow_nan=False,
                                separators=(',', ':')) + suffix)


def with_decoded_labels(messages: list[dict]) -> list[dict]:
    """Write label names into the scene JSON and drop the code legend from system."""
    result = [dict(message) for message in messages]
    prefix, payload, suffix = _user_payload(result[1]['content'])
    for row in payload.get('neighbors', []):
        row['type'] = AGENT_TYPE_NAMES.get(row['type'], row['type'])
    for row in payload.get('map_points', []):
        row[1] = MAP_TYPE_NAMES.get(row[1], row[1])
    for history in payload.get('light_histories', []):
        for entry in history:
            if entry is not None:
                entry[1] = LIGHT_STATE_NAMES.get(entry[1], entry[1])
    result[1]['content'] = _dump_payload(prefix, payload, suffix)
    lines = result[0]['content'].split('\n')
    result[0]['content'] = '\n'.join(line for line in lines
                                     if not line.startswith(LEGEND_PREFIXES))
    return result


LINE_TYPES = {'freeway_lane', 'lane', 'bike_lane', 'road_edge'}
ENTITY_MAX_GAP_M = 3.0       # larger gap splits one feature into separate segments
ENTITY_MAX_POINTS = 20       # decimate longer polylines, keep endpoints


def _chain(points: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """Greedy nearest-neighbour chains; a gap over ENTITY_MAX_GAP_M starts a segment."""
    remaining = sorted(points)  # deterministic start
    segments = []
    current = [remaining.pop(0)]
    while remaining:
        tail = current[-1]
        nearest = min(remaining, key=lambda p: math.dist(tail, p))
        if math.dist(tail, nearest) > ENTITY_MAX_GAP_M:
            segments.append(current)
            current = [remaining.pop(remaining.index(nearest))]
        else:
            current.append(nearest)
            remaining.remove(nearest)
    segments.append(current)
    return segments


def _decimate(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) <= ENTITY_MAX_POINTS:
        return points
    step = (len(points) - 1) / (ENTITY_MAX_POINTS - 1)
    return [points[round(i * step)] for i in range(ENTITY_MAX_POINTS)]


def with_entities(messages: list[dict]) -> list[dict]:
    """Replace sparse map samples with named polyline/point entities."""
    result = [dict(message) for message in messages]
    prefix, payload, suffix = _user_payload(result[1]['content'])
    groups: dict[str, list] = {}
    for row in payload.get('map_points', []):
        name = MAP_TYPE_NAMES.get(row[1], row[1])
        groups.setdefault(row[0], []).append((name, (row[2], row[3])))
    entities = []
    lane_names: dict[str, str] = {}
    origin_dist = lambda pts: min(math.hypot(*p) for p in pts)
    line_index = 0
    for feature, rows in sorted(groups.items(), key=lambda kv: origin_dist([p for _, p in kv[1]])):
        etype = rows[0][0]
        if etype in LINE_TYPES:
            points = [p for _, p in rows]
            for segment in _chain(points):
                kept = _decimate(segment)
                length = sum(math.dist(a, b) for a, b in zip(segment, segment[1:]))
                line_index += 1
                name = f'{etype}{line_index}'
                # shortcut: a split feature's light points at the first segment; fine near ego
                lane_names.setdefault(feature, name)
                entities.append({'entity': etype, 'name': name,
                                 'points': [[round(x, 2), round(y, 2)] for x, y in kept],
                                 'length_m': round(length, 1),
                                 '_dist': origin_dist(segment)})
        else:
            cx = sum(p[0] for _, p in rows) / len(rows)
            cy = sum(p[1] for _, p in rows) / len(rows)
            entities.append({'entity': etype, 'at': [round(cx, 2), round(cy, 2)]})
    lane_like = [e for e in entities if e.get('entity') in ('freeway_lane', 'lane', 'bike_lane')]
    if lane_like:
        nearest = min(lane_like, key=lambda e: e['_dist'])
        nearest['yours'] = True
    for entity in entities:
        entity.pop('_dist', None)
    for history in payload.get('light_histories', []):
        observed = [entry for entry in history if entry is not None]
        if not observed:
            continue
        latest = observed[-1]
        state = LIGHT_STATE_NAMES.get(latest[1], latest[1])
        light = {'entity': 'traffic_light', 'state': state,
                 'at': [round(latest[2], 2), round(latest[3], 2)]}
        if latest[0] in lane_names:
            light['controls'] = lane_names[latest[0]]
        entities.append(light)
    for key in ('map_columns', 'map_points', 'light_columns', 'light_histories'):
        payload.pop(key, None)
    payload['map_entities'] = entities
    result[1]['content'] = _dump_payload(prefix, payload, suffix)
    system = result[0]['content']
    for sentence in (' All map feature and controlled-lane IDs are categorical labels.',
                     'Map points are sparse samples; their order does not establish connectivity.\n'):
        assert sentence in system, sentence
        system = system.replace(sentence, '')
    result[0]['content'] = system + ('\nMap entities are ordered polylines in the same ego frame; '
                                     '"yours" marks your current lane, "controls" links a light to it.')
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
            state = lights.state[current][slot]
            name = LIGHT_STATE_NAMES.get(state, state)
            return (f'The traffic light controlling your current lane (id {lane}) '
                    f'shows "{name}" at ({x:.2f}, {y:.2f}) m.')
    return f'No traffic light controls your current lane (id {lane}).'
