"""Candidate legal SDC route paths from WOMD ``path_samples/*`` (map geometry only).

Leak discipline: the geometry of every candidate path comes from the static map
and contains no future motion. Only ``RoutePaths.on_route_index`` is derived from
the logged future trajectory, so it may be used solely to SELECT which candidate
to voice as router intent (the declared oracle-route gift); it must never appear
in any text shown to the model. ``RoutePath`` itself carries no on_route flag.
"""
from dataclasses import dataclass

from src.data.womd_dataset import EgoFrame, RawFeatures, _finite, _mask


@dataclass(frozen=True)
class RoutePath:
    """One candidate path in the current ego frame; axes [point, component]."""

    xyz: tuple
    arc_length: tuple[float, ...]
    lane_id: tuple[int, ...]
    valid: tuple[bool, ...]


@dataclass(frozen=True)
class RoutePaths:
    """All candidates; on_route_index selects one, -1 when no path is marked."""

    paths: tuple[RoutePath, ...]
    on_route_index: int


def parse_route_paths(raw: RawFeatures, frame: EgoFrame) -> RoutePaths:
    """Reshape flat path_samples lists into paths; sizes inferred from the data."""
    on_route = _mask(raw["path_samples/on_route"])
    if not on_route:
        raise ValueError("path_samples/on_route must be nonempty")
    num_paths = len(on_route)
    valid = _mask(raw["path_samples/valid"])
    if len(valid) % num_paths:
        raise ValueError("path_samples/valid length must divide by the number of paths")
    num_points = len(valid) // num_paths
    total = num_paths * num_points
    xyz = _finite(raw["path_samples/xyz"])
    ids = raw["path_samples/id"]
    arc = _finite(raw["path_samples/arc_length"])
    if len(xyz) != total * 3 or len(ids) != total or len(arc) != total:
        raise ValueError("path_samples field lengths disagree")

    paths = []
    for p in range(num_paths):
        base = p * num_points
        mask = tuple(valid[base:base + num_points])
        points = tuple(
            frame.position(_finite(xyz[(base + i) * 3:(base + i) * 3 + 3])) if ok else (0.0, 0.0, 0.0)
            for i, ok in enumerate(mask))
        paths.append(RoutePath(
            points,
            tuple(float(arc[base + i]) if mask[i] else 0.0 for i in range(num_points)),
            tuple(int(ids[base + i]) if mask[i] else -1 for i in range(num_points)), mask))
    marked = [i for i, flag in enumerate(on_route) if flag]
    return RoutePaths(tuple(paths), marked[0] if marked else -1)
