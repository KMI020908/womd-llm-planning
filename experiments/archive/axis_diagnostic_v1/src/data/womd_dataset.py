"""Versioned, immutable planning samples from flat WOMD TFExample features."""
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable, Iterator, Mapping, Sequence

PROTOCOL_VERSION = "womd_ego_v1"
RawFeatures = Mapping[str, Sequence]


@dataclass(frozen=True)
class ProtocolConfig:
    """Use ten past states and a configurable prefix of the 80 future states."""

    future_steps: int = 50

    def __post_init__(self) -> None:
        if type(self.future_steps) is not int or not 1 <= self.future_steps <= 80:
            raise ValueError("future_steps must be an integer in [1, 80]")

    @property
    def target_times_s(self) -> tuple[float, ...]:
        return tuple(i / 10 for i in range(1, self.future_steps + 1))


@dataclass(frozen=True)
class EgoFrame:
    """Evaluator context: current global ego pose; xyz in meters, yaw in radians."""

    origin_xyz: tuple[float, float, float]
    yaw: float

    def position(self, xyz: Sequence[float]) -> tuple[float, float, float]:
        x, y, z = xyz
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x - self.origin_xyz[0], y - self.origin_xyz[1]
        return c * dx + s * dy, -s * dx + c * dy, z - self.origin_xyz[2]

    def vector(self, xyz: Sequence[float]) -> tuple[float, float, float]:
        x, y, z = xyz
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * x + s * y, -s * x + c * y, z

    def to_global(self, xy: Sequence[float]) -> tuple[float, float]:
        x, y = xy
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * x - s * y + self.origin_xyz[0], s * x + c * y + self.origin_xyz[1]


@dataclass(frozen=True)
class AgentHistory:
    """Axes [slot, 11, component]; invalid entries are zero and require masks."""

    xyz: tuple
    velocity_xy: tuple
    bbox_yaw: tuple
    velocity_yaw: tuple
    size_lwh: tuple
    valid: tuple
    object_type: tuple[int, ...]


@dataclass(frozen=True)
class Roadgraph:
    """Axes [road point, component]; directions rotate without translation."""

    xyz: tuple
    direction: tuple
    element_id: tuple[int, ...]
    element_type: tuple[int, ...]
    valid: tuple[bool, ...]


@dataclass(frozen=True)
class TrafficLights:
    """Axes [11, light slot, component]; lane IDs remain time-dependent."""

    xyz: tuple
    lane_id: tuple
    state: tuple
    valid: tuple


@dataclass(frozen=True)
class Observation:
    """Planner input only: past/current states, map and past/current lights."""

    ego_index: int
    agents: AgentHistory
    roadgraph: Roadgraph
    lights: TrafficLights
    history_times_s: tuple[float, ...] = tuple(i / 10 for i in range(-10, 1))


def _check_trajectory(waypoints: tuple, valid: tuple, times_s: tuple) -> None:
    if not all(isinstance(v, tuple) for v in (waypoints, valid, times_s)):
        raise ValueError("Trajectory arrays must be immutable tuples")
    if not times_s or len(waypoints) != len(valid) or len(valid) != len(times_s):
        raise ValueError("Trajectory axes must agree and be nonempty")
    if any(type(v) is not bool for v in valid):
        raise ValueError("Trajectory mask must contain bool values")
    if any(not math.isfinite(t) or t <= 0 for t in times_s):
        raise ValueError("Future times must be finite and positive")
    if any(b <= a for a, b in zip(times_s, times_s[1:])):
        raise ValueError("Future times must increase")
    if len(times_s) > 80 or times_s != tuple(i / 10 for i in range(1, len(times_s) + 1)):
        raise ValueError("Trajectory must use the protocol's future 10 Hz grid")
    for xy, is_valid in zip(waypoints, valid):
        if not isinstance(xy, tuple) or len(xy) != 2 or any(not math.isfinite(v) for v in xy):
            raise ValueError("Waypoints must have two finite coordinates")
        if not is_valid and tuple(xy) != (0.0, 0.0):
            raise ValueError("Invalid trajectory points must be zero-filled")


@dataclass(frozen=True)
class Target:
    """Future ego XY in the current ego frame; never a planner argument."""

    waypoints: tuple
    valid: tuple[bool, ...]
    times_s: tuple[float, ...]

    def __post_init__(self) -> None:
        _check_trajectory(self.waypoints, self.valid, self.times_s)


@dataclass(frozen=True)
class Prediction:
    """Common numeric output contract; parsing and models belong to later stages."""

    waypoints: tuple
    valid: tuple[bool, ...]
    times_s: tuple[float, ...]
    status: str = "ok"

    def __post_init__(self) -> None:
        _check_trajectory(self.waypoints, self.valid, self.times_s)
        if self.status not in {"ok", "invalid_output"}:
            raise ValueError("Unknown prediction status")
        if self.status == "ok" and not all(self.valid):
            raise ValueError("An ok prediction must cover the full requested horizon")
        if self.status == "invalid_output" and any(self.valid):
            raise ValueError("Invalid output cannot claim valid waypoints")


@dataclass(frozen=True)
class SampleContext:
    """Loader/evaluator metadata, kept separate from the planner input."""

    scenario_key: str
    split: str
    record_index: int
    frame: EgoFrame


@dataclass(frozen=True)
class PlanningSample:
    """Call a future planner with sample.observation, never with this container."""

    observation: Observation
    target: Target
    context: SampleContext


def _values(raw: RawFeatures, key: str, size: int) -> Sequence:
    values = raw[key]
    if len(values) != size:
        raise ValueError(f"{key}: expected {size} values, got {len(values)}")
    return values


def _mask(values: Sequence) -> tuple[bool, ...]:
    if any(v not in (0, 1) for v in values):
        raise ValueError("valid must be 0 or 1")
    return tuple(v == 1 for v in values)


def _finite(values: Sequence) -> tuple[float, ...]:
    result = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in result):
        raise ValueError("Nonfinite value in a valid state")
    return result


def _angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def _check_times(values: Sequence, valid: Sequence[bool], current: int,
                 nominal: Sequence[float]) -> None:
    """Match sensor timestamps to nominal 10 Hz steps within half a frame."""
    for timestamp, keep, expected in zip(values, valid, nominal):
        if keep and abs((int(timestamp) - current) / 1e6 - expected) >= 0.05:
            raise ValueError("Timestamp differs from nominal grid by at least half a frame")


def _agent_history(raw: RawFeatures, n: int, frame: EgoFrame) -> AgentHistory:
    fields = ("x", "y", "z", "velocity_x", "velocity_y", "bbox_yaw", "vel_yaw", "length", "width", "height")
    histories = {name: [[] for _ in range(n)] for name in fields}
    masks = [[] for _ in range(n)]
    for part, steps in (("past", 10), ("current", 1)):
        mask = _mask(_values(raw, f"state/{part}/valid", n * steps))
        data = {f: _values(raw, f"state/{part}/{f}", n * steps) for f in fields}
        for i in range(n):
            for t in range(steps):
                j = i * steps + t
                masks[i].append(mask[j])
                for f in fields:
                    histories[f][i].append(float(data[f][j]) if mask[j] else 0.0)
    xyz, velocity, yaw, vel_yaw, sizes = [], [], [], [], []
    for i in range(n):
        p, v, h, vh, sz = [], [], [], [], []
        for t, valid in enumerate(masks[i]):
            values = _finite([histories[f][i][t] for f in fields])
            p.append(frame.position(values[:3]) if valid else (0.0, 0.0, 0.0))
            v.append(frame.vector((*values[3:5], 0.0))[:2] if valid else (0.0, 0.0))
            h.append(_angle(values[5] - frame.yaw) if valid else 0.0)
            vh.append(_angle(values[6] - frame.yaw) if valid else 0.0)
            if valid and min(values[7:]) < 0:
                raise ValueError("Negative valid object size")
            sz.append(values[7:] if valid else (0.0, 0.0, 0.0))
        xyz.append(tuple(p)); velocity.append(tuple(v)); yaw.append(tuple(h))
        vel_yaw.append(tuple(vh)); sizes.append(tuple(sz))
    types = _values(raw, "state/type", n)
    return AgentHistory(tuple(xyz), tuple(velocity), tuple(yaw), tuple(vel_yaw),
                        tuple(sizes), tuple(tuple(m) for m in masks),
                        tuple(int(types[i]) if any(masks[i]) else 0 for i in range(n)))


def _roadgraph(raw: RawFeatures, frame: EgoFrame) -> Roadgraph:
    mask = _mask(raw["roadgraph_samples/valid"])
    n = len(mask)
    xyz = _values(raw, "roadgraph_samples/xyz", n * 3)
    direction = _values(raw, "roadgraph_samples/dir", n * 3)
    ids = _values(raw, "roadgraph_samples/id", n)
    types = _values(raw, "roadgraph_samples/type", n)
    return Roadgraph(
        tuple(frame.position(_finite(xyz[i * 3:i * 3 + 3])) if valid else (0.0,) * 3 for i, valid in enumerate(mask)),
        tuple(frame.vector(_finite(direction[i * 3:i * 3 + 3])) if valid else (0.0,) * 3 for i, valid in enumerate(mask)),
        tuple(int(ids[i]) if valid else -1 for i, valid in enumerate(mask)),
        tuple(int(types[i]) if valid else 0 for i, valid in enumerate(mask)), mask,
    )


def _lights(raw: RawFeatures, frame: EgoFrame) -> TrafficLights:
    slots = len(raw["traffic_light_state/current/valid"])
    positions, ids, states, masks = [], [], [], []
    for part, steps in (("past", 10), ("current", 1)):
        mask = _mask(_values(raw, f"traffic_light_state/{part}/valid", steps * slots))
        data = {f: _values(raw, f"traffic_light_state/{part}/{f}", steps * slots)
                for f in ("x", "y", "z", "id", "state")}
        for t in range(steps):
            indices = range(t * slots, (t + 1) * slots)
            positions.append(tuple(frame.position(_finite([data[f][j] for f in ("x", "y", "z")]))
                                   if mask[j] else (0.0,) * 3 for j in indices))
            ids.append(tuple(int(data["id"][j]) if mask[j] else -1 for j in indices))
            states.append(tuple(int(data["state"][j]) if mask[j] else 0 for j in indices))
            masks.append(tuple(mask[j] for j in indices))
    return TrafficLights(tuple(positions), tuple(ids), tuple(states), tuple(masks))


def build_observation(raw: RawFeatures) -> tuple[Observation, EgoFrame]:
    """Read only explicitly permitted fields; no future or full-log IDs needed."""
    is_sdc = raw["state/is_sdc"]
    n = len(is_sdc)
    ego_slots = [i for i, v in enumerate(is_sdc) if v == 1]
    if len(ego_slots) != 1:
        raise ValueError("Exactly one SDC is required")
    ego = ego_slots[0]
    current_valid = _mask(_values(raw, "state/current/valid", n))
    if not current_valid[ego]:
        raise ValueError("Current SDC state is invalid")
    origin = _finite([_values(raw, f"state/current/{f}", n)[ego] for f in ("x", "y", "z")])
    yaw = _finite([_values(raw, "state/current/bbox_yaw", n)[ego]])[0]
    frame = EgoFrame(origin, yaw)
    current_time = int(_values(raw, "state/current/timestamp_micros", n)[ego])
    for part, steps in (("past", 10), ("current", 1)):
        times = _values(raw, f"state/{part}/timestamp_micros", n * steps)
        mask = _mask(_values(raw, f"state/{part}/valid", n * steps))
        nominal = tuple((t - 10) / 10 if part == "past" else 0.0 for t in range(steps)) * n
        _check_times(times, mask, current_time, nominal)
    observation = Observation(ego, _agent_history(raw, n, frame), _roadgraph(raw, frame), _lights(raw, frame))
    return observation, frame


def build_target(raw: RawFeatures, ego: int, n: int, frame: EgoFrame,
                 config: ProtocolConfig) -> Target:
    """Select future ego points after constructing the current-only coordinate frame."""
    mask = _mask(_values(raw, "state/future/valid", n * 80))
    xs = _values(raw, "state/future/x", n * 80)
    ys = _values(raw, "state/future/y", n * 80)
    indices = range(ego * 80, ego * 80 + config.future_steps)
    valid = tuple(mask[j] for j in indices)
    times = _values(raw, "state/future/timestamp_micros", n * 80)
    current = int(_values(raw, "state/current/timestamp_micros", n)[ego])
    _check_times(tuple(times[j] for j in indices), valid, current, config.target_times_s)
    points = tuple(frame.position((*_finite((xs[j], ys[j])), frame.origin_xyz[2]))[:2]
                   if mask[j] else (0.0, 0.0) for j in indices)
    return Target(points, valid, config.target_times_s)


def iter_samples(records: Iterable[RawFeatures], split: str,
                 config: ProtocolConfig = ProtocolConfig()) -> Iterator[PlanningSample]:
    """Stream official train/validation samples; reject duplicate IDs within each pass."""
    if split not in {"training", "validation"}:
        raise ValueError("Only official training and validation are supported")
    seen = set()
    for index, raw in enumerate(records):
        identity = _values(raw, "scenario/id", 1)[0]
        if not isinstance(identity, bytes) or not identity:
            raise ValueError("A nonempty bytes scenario/id is required")
        key = hashlib.sha256(identity).hexdigest()
        if key in seen:
            raise ValueError("Duplicate scenario ID in loader pass")
        seen.add(key)
        obs, frame = build_observation(raw)
        target = build_target(raw, obs.ego_index, len(obs.agents.valid), frame, config)
        yield PlanningSample(obs, target, SampleContext(key, split, index, frame))


def assert_disjoint_splits(training_keys: Sequence[str], validation_keys: Sequence[str]) -> None:
    """Fail on duplicates within a split or any observed cross-split overlap."""
    if len(set(training_keys)) != len(training_keys) or len(set(validation_keys)) != len(validation_keys):
        raise ValueError("Duplicate scenario IDs within a split")
    if set(training_keys) & set(validation_keys):
        raise ValueError("Training and validation scenario IDs overlap")


def iter_tfrecord_features(path: str, limit: int) -> Iterator[dict]:
    """Decode flat protobuf lists lazily; TensorFlow is needed only in Kaggle."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer")
    import tensorflow as tf

    dataset = tf.data.TFRecordDataset(path, compression_type="", num_parallel_reads=1)
    for record in dataset.take(limit):
        example = tf.train.Example.FromString(record.numpy())
        raw = {}
        for key, feature in example.features.feature.items():
            kind = feature.WhichOneof("kind")
            if kind is not None:
                raw[key] = list(getattr(feature, kind).value)
        yield raw
