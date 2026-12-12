"""Deterministic router-style intent text from a selected route path polyline.

The command is voiced like navigation: distance to the next maneuver along the
path, never a time and never future motion. Maneuvers beyond max_distance_m are
out of scope ("follow the road"). The on_route flag never reaches this module:
selection happens upstream in src/data/route_paths.py.
"""
import math

from src.data.route_paths import RoutePath

DEFAULT_MAX_DISTANCE_M = 300.0
DEFAULT_TURN_THRESHOLD_RAD = math.radians(45.0)
DISTANCE_ROUND_M = 5.0


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def build_intent(path: RoutePath, max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
                 turn_threshold_rad: float = DEFAULT_TURN_THRESHOLD_RAD) -> str:
    """Voice the next maneuver as "in N m turn left/right" or "follow the road"."""
    points = [(xy[0], xy[1], s) for xy, s, ok in zip(path.xyz, path.arc_length, path.valid) if ok]
    headings = []
    arcs = []
    for (x0, y0, _), (x1, y1, s1) in zip(points, points[1:]):
        if math.hypot(x1 - x0, y1 - y0) < 1e-6:
            continue
        headings.append(math.atan2(y1 - y0, x1 - x0))
        arcs.append(s1)
    if len(headings) < 2:
        return "follow the road"
    # shortcut: first point where the cumulative signed heading change from the
    # initial segment exceeds the threshold; noisy wiggle is accepted (playground)
    cumulative = 0.0
    for prev, cur, s in zip(headings, headings[1:], arcs[:-1]):
        cumulative += _wrap(cur - prev)
        if abs(cumulative) >= turn_threshold_rad:
            if s > max_distance_m:
                return "follow the road"
            side = "left" if cumulative > 0 else "right"
            distance = int(DISTANCE_ROUND_M * round(s / DISTANCE_ROUND_M))
            return f"in {distance} m turn {side}" if distance > 0 else f"turn {side}"
    return "follow the road"
