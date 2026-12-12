"""Common pure-pursuit and speed controller for timed ego waypoints."""
from dataclasses import dataclass
import math

from src.data.womd_dataset import EgoFrame, Prediction, ProtocolConfig


@dataclass(frozen=True)
class ControllerConfig:
    """Project choices, fixed before diagnostic closed-loop runs; SI units."""

    dt: float = 0.1
    lookahead_seconds: float = 0.5
    min_lookahead_m: float = 2.0
    speed_gain: float = 1.0
    max_accel: float = 2.0
    max_brake: float = 4.0
    max_curvature: float = 0.2
    reverse_tolerance_mps: float = 0.1

    def __post_init__(self) -> None:
        values = (self.dt, self.lookahead_seconds, self.min_lookahead_m, self.speed_gain,
                  self.max_accel, self.max_brake, self.max_curvature, self.reverse_tolerance_mps)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Controller parameters must be finite and positive")
        if self.dt != 0.1 or abs(self.lookahead_seconds / self.dt - round(self.lookahead_seconds / self.dt)) > 1e-9:
            raise ValueError("Use the 10 Hz protocol and an integer-step lookahead")


@dataclass(frozen=True)
class EgoMotion:
    """Current global vehicle pose and velocity; never a future log pose."""

    x: float
    y: float
    yaw: float
    velocity_x: float
    velocity_y: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.x, self.y, self.yaw, self.velocity_x, self.velocity_y)):
            raise ValueError("Nonfinite current ego motion")

    @property
    def speed(self) -> float:
        return math.hypot(self.velocity_x, self.velocity_y)


@dataclass(frozen=True)
class GlobalPlan:
    """A committed planner output in global coordinates, anchored at a replan step."""

    origin_xy: tuple[float, float]
    waypoints: tuple
    start_step: int


@dataclass(frozen=True)
class ControlCommand:
    """Acceleration in m/s² and curvature in 1/m, plus tracking diagnostics."""

    acceleration: float
    curvature: float
    desired_speed_mps: float
    acceleration_clipped: bool
    curvature_clipped: bool
    target_behind: bool
    lookahead_distance_m: float


def commit_plan(prediction: Prediction, frame: EgoFrame, start_step: int) -> GlobalPlan:
    """Convert the same Prediction interface used in open-loop into a held global plan."""
    if prediction.status != "ok" or prediction.times_s != ProtocolConfig().target_times_s:
        raise ValueError("A complete valid five-second Prediction is required")
    if type(start_step) is not int or start_step < 0:
        raise ValueError("start_step must be a nonnegative integer")
    points = tuple(frame.to_global(xy) for xy in prediction.waypoints)
    return GlobalPlan(frame.origin_xyz[:2], points, start_step)


def control_waypoints(motion: EgoMotion, plan: GlobalPlan, current_step: int,
                      config: ControllerConfig = ControllerConfig()) -> ControlCommand:
    """Track a held plan with forward-only bicycle controls; no logged targets are read."""
    age = current_step - plan.start_step
    if type(current_step) is not int or not 0 <= age < len(plan.waypoints):
        raise ValueError("Current step is outside the committed plan")
    forward_speed = motion.velocity_x * math.cos(motion.yaw) + motion.velocity_y * math.sin(motion.yaw)
    if forward_speed < -config.reverse_tolerance_mps:
        raise ValueError("Reverse motion unsupported by the forward-only bicycle controller")
    prior = plan.origin_xy if age == 0 else plan.waypoints[age - 1]
    next_point = plan.waypoints[age]
    desired_speed = math.hypot(next_point[0] - prior[0], next_point[1] - prior[1]) / config.dt
    target_index = min(len(plan.waypoints) - 1, age + round(config.lookahead_seconds / config.dt) - 1)
    for index in range(target_index, len(plan.waypoints)):
        target_index = index
        if math.hypot(plan.waypoints[index][0] - motion.x, plan.waypoints[index][1] - motion.y) >= config.min_lookahead_m:
            break
    dx = plan.waypoints[target_index][0] - motion.x
    dy = plan.waypoints[target_index][1] - motion.y
    c, s = math.cos(motion.yaw), math.sin(motion.yaw)
    local_x, local_y = c * dx + s * dy, -s * dx + c * dy
    distance_squared = local_x * local_x + local_y * local_y
    raw_curvature = 2 * local_y / distance_squared if distance_squared > 1e-12 else 0.0
    curvature = max(-config.max_curvature, min(config.max_curvature, raw_curvature))
    raw_acceleration = config.speed_gain * (desired_speed - motion.speed)
    # The Waymax bicycle uses speed magnitude: do not let a braking step cross zero.
    min_acceleration = max(-config.max_brake, -motion.speed / config.dt)
    acceleration = max(min_acceleration, min(config.max_accel, raw_acceleration))
    if not all(math.isfinite(v) for v in (acceleration, curvature, desired_speed)):
        raise ValueError("Controller produced nonfinite values")
    return ControlCommand(acceleration, curvature, desired_speed,
                          acceleration != raw_acceleration, curvature != raw_curvature,
                          local_x < 0, math.sqrt(distance_squared))


def scheduled_replan(step_since_start: int, interval_steps: int = 5) -> bool:
    """Replan at 0, 0.5, 1.0, ... seconds on the 10 Hz simulation grid."""
    if type(step_since_start) is not int or step_since_start < 0:
        raise ValueError("step_since_start must be a nonnegative integer")
    if type(interval_steps) is not int or interval_steps <= 0:
        raise ValueError("interval_steps must be a positive integer")
    return step_since_start % interval_steps == 0
