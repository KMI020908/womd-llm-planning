"""Causal numeric-to-text planning input and strict, unrepaired trajectory output."""
from dataclasses import dataclass
import hashlib
import json
import math

from src.data.womd_dataset import Observation, Prediction, ProtocolConfig


@dataclass(frozen=True)
class SceneTextConfig:
    """Bound prompt size using past/current geometry only, never target availability."""

    max_neighbors: int = 16
    max_map_points: int = 96
    max_lights: int = 8
    radius_m: float = 100.0
    neighbor_radius_m: float | None = None
    map_cell_m: float = 2.0
    decimal_places: int = 2

    def __post_init__(self) -> None:
        for value in (self.max_neighbors, self.max_map_points, self.max_lights):
            if type(value) is not int or value < 0:
                raise ValueError("Scene limits must be nonnegative integers")
        if type(self.decimal_places) is not int or not 0 <= self.decimal_places <= 6:
            raise ValueError("Invalid decimal precision")
        neighbor_radius = self.radius_m if self.neighbor_radius_m is None else self.neighbor_radius_m
        if not all(math.isfinite(v) and v > 0
                   for v in (self.radius_m, neighbor_radius, self.map_cell_m)):
            raise ValueError("Spatial limits must be finite and positive")


def _rounded(values: tuple, digits: int) -> list[float]:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite observed feature")
    return [round(float(v), digits) + 0.0 for v in values]


def scene_text(observation: Observation, config: SceneTextConfig = SceneTextConfig()) -> tuple[str, dict]:
    """Serialize only Observation; invalid states become null, never observed zeros."""
    if not isinstance(observation, Observation):
        raise TypeError("Pass Observation only, never PlanningSample/Target/context")
    agents, road, lights = observation.agents, observation.roadgraph, observation.lights
    ego = observation.ego_index
    if observation.history_times_s != tuple(i / 10 for i in range(-10, 1)) or not agents.valid[ego][-1]:
        raise ValueError("Expected valid current ego and eleven history steps")
    digits = config.decimal_places
    neighbor_radius = (config.radius_m if config.neighbor_radius_m is None
                       else config.neighbor_radius_m)

    def state(slot: int, t: int) -> list | None:
        if not agents.valid[slot][t]:
            return None
        values = (*agents.xyz[slot][t], *agents.velocity_xy[slot][t],
                  agents.bbox_yaw[slot][t], agents.velocity_yaw[slot][t], *agents.size_lwh[slot][t])
        return _rounded(values, digits)

    neighbors = []
    for slot, mask in enumerate(agents.valid):
        if slot == ego or not any(mask):
            continue
        latest = max(t for t, valid in enumerate(mask) if valid)
        distance = math.hypot(*agents.xyz[slot][latest][:2])
        if distance <= neighbor_radius:
            neighbors.append((distance, slot))
    neighbors.sort()
    neighbor_rows = [{"type": agents.object_type[slot], "history": [state(slot, t) for t in (0, 5, 10)]}
                     for _, slot in neighbors[:config.max_neighbors]]
    points = sorted((math.hypot(*xyz[:2]), i) for i, (xyz, valid) in
                    enumerate(zip(road.xyz, road.valid)) if valid and math.hypot(*xyz[:2]) <= config.radius_m)
    cells, chosen = set(), []
    for _, index in points:
        x, y = road.xyz[index][:2]
        cell = (road.element_id[index], road.element_type[index],
                math.floor(x / config.map_cell_m), math.floor(y / config.map_cell_m))
        if cell not in cells:
            cells.add(cell)
            chosen.append(index)
    map_rows = [[f"feature_{road.element_id[i]}", road.element_type[i],
                 *_rounded((*road.xyz[i], *road.direction[i]), digits)]
                for i in chosen[:config.max_map_points]]
    light_slots = []
    slots = len(lights.valid[-1])
    for slot in range(slots):
        observed = [t for t in range(11) if lights.valid[t][slot]]
        if observed:
            distance = math.hypot(*lights.xyz[observed[-1]][slot][:2])
            if distance <= neighbor_radius:
                light_slots.append((distance, slot))
    light_slots.sort()
    light_rows = []
    for _, slot in light_slots[:config.max_lights]:
        light_rows.append([([f"feature_{lights.lane_id[t][slot]}", lights.state[t][slot],
                             *_rounded(lights.xyz[t][slot], digits)] if lights.valid[t][slot] else None)
                           for t in (0, 5, 10)])
    diagnostics = {"neighbors_in_radius": len(neighbors), "neighbors_kept": len(neighbor_rows),
                   "map_points_in_radius": len(points), "map_cells_in_radius": len(chosen),
                   "map_points_kept": len(map_rows), "light_slots_in_radius": len(light_slots),
                   "light_slots_kept": len(light_rows)}
    payload = {"format": "womd_text_v1", "frame": "current ego: x forward, y left, z up",
               "units": "meters, meters/second, radians", "route_intent": "unavailable",
               "agent_columns": ["x", "y", "z", "vx", "vy", "body_yaw", "velocity_yaw", "length", "width", "height"],
               "ego_times_s": list(observation.history_times_s), "ego": [state(ego, t) for t in range(11)],
               "neighbor_times_s": [-1.0, -0.5, 0.0], "neighbors": neighbor_rows,
               "map_columns": ["categorical_feature_id", "element_type", "x", "y", "z", "dx", "dy", "dz"],
               "map_points": map_rows, "light_times_s": [-1.0, -0.5, 0.0],
               "light_columns": ["categorical_lane_id", "state", "x", "y", "z"],
               "light_histories": light_rows, "selection": diagnostics}
    text = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return text, {**diagnostics, "scene_sha256": hashlib.sha256(text.encode()).hexdigest()}


SYSTEM_PROMPT = """You predict the ego vehicle trajectory from measured past/current states.
Use only the supplied scene. Coordinates use the CURRENT ego frame: x forward, y left.
Null means unobserved, not a state at zero. All map feature and controlled-lane IDs are categorical labels.
Map points are sparse samples; their order does not establish connectivity.
Map types: 1 freeway lane, 2 surface street lane, 3 bike lane, 15/16 road edges,
17 stop sign, 18 crosswalk, 19 speed bump. Other types are not decoded here.
Agent types: 1 vehicle, 2 pedestrian, 3 cyclist, 4 other, 0 unknown.
Traffic lights: 0 unknown, 1 arrow stop, 2 arrow caution, 3 arrow go, 4 stop,
5 caution, 6 go, 7 flashing stop, 8 flashing caution. Lights control their lane ID.
Account for measured motion, road geometry, other actors and signals. Route intent is
unavailable: do not assume an unseen navigation command or observations outside the crop."""

NESTED_OUTPUT_INSTRUCTION = """Return ONLY a JSON object with the single key "waypoints" and exactly 50 [x,y] pairs
in meters, at times 0.1,0.2,...,5.0 seconds. Coordinates are absolute within the CURRENT
ego frame, not displacements between consecutive steps. Use two decimal places.
No markdown, explanation, additional keys, or missing points. No current-time point."""

FLAT_OUTPUT_INSTRUCTION = """Return ONLY a JSON object with the single key "waypoints" and exactly 100 numbers
in meters in alternating order [x1,y1,x2,y2,...,x50,y50], at times 0.1,0.2,...,5.0 seconds.
Each x,y pair is an absolute point in the CURRENT ego frame, not a displacement.
Use two decimal places. No markdown, explanation, additional keys, or missing numbers.
No current-time point."""

MOTION_INSTRUCTION = """The current ego position is the coordinate origin, not a statement that the vehicle is stationary.
Read vx and vy as velocity in meters per second; use the observed ego history to interpret its motion.
The first output pair is the position 0.1 seconds AFTER the current state, then one pair every 0.1 seconds.
Every pair uses the SAME current ego frame; do not reset the origin at each future step.
Fifty [0,0] positions mean remaining at the current location for the entire five seconds.
Predict motion consistent with the measured velocity and plausible changes due to the observed scene.
Stopping is allowed when warranted; do not invent a stop or a navigation turn without scene evidence."""


def planning_messages(observation: Observation, config: SceneTextConfig = SceneTextConfig(),
                     flat_waypoints: bool = False,
                     prompt_revision: str = "v2") -> tuple[list[dict], dict]:
    """Single zero-shot request: no trajectory demonstrations or baseline suggestions."""
    text, diagnostics = scene_text(observation, config)
    instruction = FLAT_OUTPUT_INSTRUCTION if flat_waypoints else NESTED_OUTPUT_INSTRUCTION
    if prompt_revision not in {"v2", "motion_v3"}:
        raise ValueError("Unknown prompt revision")
    system = SYSTEM_PROMPT + "\n" + instruction
    user = "Predict the next 5 seconds from this observed scene:\n" + text
    if prompt_revision == "motion_v3":
        system += "\n" + MOTION_INSTRUCTION
        payload = json.loads(text)
        current = payload['ego'][-1]
        motion = {"current_vx_mps": current[3], "current_vy_mps": current[4],
                  "current_speed_mps": round(math.hypot(*current[3:5]), 2)}
        user += "\nCurrent ego motion (repeated from the scene): " + json.dumps(motion)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], diagnostics


def invalid_prediction(config: ProtocolConfig = ProtocolConfig()) -> Prediction:
    """Retain failed attempts without generating a substitute geometric trajectory."""
    return Prediction(((0.0, 0.0),) * config.future_steps, (False,) * config.future_steps,
                      config.target_times_s, "invalid_output")


def parse_trajectory(text: str, config: ProtocolConfig = ProtocolConfig()) -> tuple[Prediction, str | None]:
    """Reject malformed/partial output; no extraction, repair, clipping or interpolation."""
    def unique_object(pairs: list) -> dict:
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate_json_key")
            obj[key] = value
        return obj

    try:
        if not isinstance(text, str) or len(text) > 30000:
            raise ValueError("invalid_text_size")
        obj = json.loads(text, object_pairs_hook=unique_object)
        if type(obj) is not dict or set(obj) != {"waypoints"}:
            raise ValueError("expected_waypoints_object")
        rows = obj["waypoints"]
        if type(rows) is not list or len(rows) != config.future_steps:
            raise ValueError("wrong_horizon")
        for xy in rows:
            if (type(xy) is not list or len(xy) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in xy)):
                raise ValueError("invalid_coordinate")
        prediction = Prediction(tuple(tuple(float(v) for v in xy) for xy in rows),
                                (True,) * config.future_steps, config.target_times_s)
        return prediction, None
    except (ValueError, OverflowError, RecursionError) as exc:
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        return invalid_prediction(config), reason[:160]
