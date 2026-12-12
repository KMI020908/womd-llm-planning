"""Small, dependency-free helpers embedded in the standalone Kaggle EDA notebook."""
from copy import deepcopy
from math import cos, sin

STEPS = {"past": 10, "current": 1, "future": 80}
AGENT_TYPES = {0: "unset", 1: "vehicle", 2: "pedestrian", 3: "cyclist", 4: "other"}
LIGHT_STATES = {
    0: "unknown", 1: "arrow_stop", 2: "arrow_caution", 3: "arrow_go",
    4: "stop", 5: "caution", 6: "go", 7: "flashing_stop", 8: "flashing_caution",
}
ROAD_TYPES = {
    0: "unknown", 1: "lane_freeway", 2: "lane_surface_street", 3: "lane_bike",
    6: "broken_single_white", 7: "solid_single_white", 8: "solid_double_white",
    9: "broken_single_yellow", 10: "broken_double_yellow", 11: "solid_single_yellow",
    12: "solid_double_yellow", 13: "passing_double_yellow", 15: "road_edge_boundary",
    16: "road_edge_median", 17: "stop_sign", 18: "crosswalk", 19: "speed_bump",
    20: "driveway",
}


def feature_shape(key: str, count: int, agents: int) -> tuple[int, ...]:
    """Infer standard WOMD axes from a feature name; preserve unknown fields flat."""
    parts = key.split("/")
    if parts[0] == "state":
        if len(parts) == 3 and parts[1] in STEPS:
            shape = (agents, STEPS[parts[1]])
        elif len(parts) == 2:
            shape = (agents,)
        else:
            return (count,)
    elif parts[0] == "roadgraph_samples":
        width = 3 if parts[-1] in {"xyz", "dir"} else 1
        if count % width:
            raise ValueError(f"Unexpected roadgraph length: {key}: {count}")
        shape = (count // width, width)
    elif parts[0] == "traffic_light_state" and len(parts) == 3 and parts[1] in STEPS:
        steps = STEPS[parts[1]]
        if parts[-1] == "timestamp_micros":
            shape = (steps,)
        elif count % steps == 0:
            shape = (steps, count // steps)
        else:
            raise ValueError(f"Unexpected light length: {key}: {count}")
    else:
        return (count,)
    size = 1
    for dimension in shape:
        size *= dimension
    if size != count:
        raise ValueError(f"Schema mismatch: {key}: {count} values, expected {shape}")
    return shape


def global_to_local(points, origin, yaw: float) -> list[tuple[float, float]]:
    """Translate and rotate points: local x forward, local y left; yaw in radians."""
    c, s = cos(yaw), sin(yaw)
    return [(c * (x - origin[0]) + s * (y - origin[1]),
             -s * (x - origin[0]) + c * (y - origin[1])) for x, y in points]


def local_to_global(points, origin, yaw: float) -> list[tuple[float, float]]:
    """Invert global_to_local using the same current ego pose."""
    c, s = cos(yaw), sin(yaw)
    return [(c * x - s * y + origin[0], s * x + c * y + origin[1]) for x, y in points]


def split_observation_target(features: dict) -> tuple[dict, dict]:
    """Illustrate a conservative boundary; this is not the production Dataset API.

    Excludes full-log metadata, prediction-selection flags and unverified paths.
    Target stores future ego candidates for later explicit SDC selection.
    """
    static = {"state/type", "state/is_sdc"}
    observation = {}
    target = {}
    for key, value in features.items():
        parts = key.split("/")
        is_history = (len(parts) == 3 and parts[0] in {"state", "traffic_light_state"}
                      and parts[1] in {"past", "current"})
        if key in static or key.startswith("roadgraph_samples/") or is_history:
            observation[key] = deepcopy(value)
        if key in {"state/future/x", "state/future/y", "state/future/valid"}:
            target[key] = deepcopy(value)
    return observation, target
