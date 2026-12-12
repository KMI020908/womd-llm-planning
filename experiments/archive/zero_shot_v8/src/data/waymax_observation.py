"""Explicit causal boundary between a Waymax simulation and our planner API."""
import math

from src.data.womd_dataset import Observation, EgoFrame, build_observation


def observation_from_simulation(state) -> tuple[Observation, EgoFrame]:
    """Read only eleven simulated states ending now, static map and lights up to now.

    No access to log_trajectory, sdc_paths or full-log selection metadata.
    Callers must replace Waymax's full-log-averaged dimensions with causal sizes.
    Nominal simulation times are used; velocity yaw is derived from velocity XY.
    """
    t = int(state.timestep)
    if t < 10:
        raise ValueError("Eleven simulated history/current slots are required")
    trajectory = state.sim_trajectory
    if t >= trajectory.x.shape[-1]:
        raise ValueError("Current step exceeds the simulated trajectory")
    mapping = {"x": "x", "y": "y", "z": "z", "velocity_x": "vel_x", "velocity_y": "vel_y",
               "bbox_yaw": "yaw", "length": "length", "width": "width", "height": "height", "valid": "valid"}
    history = {key: getattr(trajectory, attr)[:, t - 10:t + 1].tolist() for key, attr in mapping.items()}
    n = len(history["valid"])
    history["vel_yaw"] = [[math.atan2(vy, vx) for vx, vy in zip(xs, ys)]
                           for xs, ys in zip(history["velocity_x"], history["velocity_y"])]
    history["timestamp_micros"] = [list(range(-1_000_000, 1, 100_000)) for _ in range(n)]
    raw = {"state/is_sdc": state.object_metadata.is_sdc.tolist(),
           "state/type": state.object_metadata.object_types.tolist()}
    for part, start, stop in (("past", 0, 10), ("current", 10, 11)):
        for key, values in history.items():
            raw[f"state/{part}/{key}"] = [v for row in values for v in row[start:stop]]
        lights = state.log_traffic_light
        for key, attr in {"x": "x", "y": "y", "z": "z", "id": "lane_ids", "state": "state", "valid": "valid"}.items():
            slots = getattr(lights, attr)[:, t - 10 + start:t - 10 + stop].tolist()
            raw[f"traffic_light_state/{part}/{key}"] = [v for row in zip(*slots) for v in row]
    roadgraph = state.roadgraph_points
    for key, attr in {"xyz": "xyz", "dir": "dir_xyz", "id": "ids", "type": "types", "valid": "valid"}.items():
        values = getattr(roadgraph, attr).tolist()
        raw[f"roadgraph_samples/{key}"] = [v for row in values for v in row] if key in {"xyz", "dir"} else values
    return build_observation(raw)
