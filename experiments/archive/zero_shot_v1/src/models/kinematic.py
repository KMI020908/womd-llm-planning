"""Untrained CV and constant-turn-rate planners using ego past/current only."""
from dataclasses import dataclass
import math

from src.data.womd_dataset import Observation, Prediction, ProtocolConfig


@dataclass(frozen=True)
class TurnRateEstimate:
    """OLS body-yaw rate over available history; no future or tuning involved."""

    radians_per_second: float
    valid_history_points: int
    fallback_to_cv: bool


def _current_motion(observation: Observation) -> tuple[tuple, tuple]:
    ego = observation.ego_index
    if not observation.agents.valid[ego][-1]:
        raise ValueError("Current ego state must be valid")
    xy = observation.agents.xyz[ego][-1][:2]
    velocity = observation.agents.velocity_xy[ego][-1]
    if not all(math.isfinite(v) for v in (*xy, *velocity)):
        raise ValueError("Current ego motion contains nonfinite values")
    return xy, velocity


def estimate_turn_rate(observation: Observation) -> TurnRateEstimate:
    """Unwrap bbox yaw and fit a slope across valid nominal times from -1 to 0 s."""
    ego = observation.ego_index
    mask = observation.agents.valid[ego]
    times = observation.history_times_s
    angles = observation.agents.bbox_yaw[ego]
    if not (len(mask) == len(times) == len(angles) == 11):
        raise ValueError("Expected eleven history/current time slots")
    if not mask[-1]:
        raise ValueError("Current ego state must be valid")
    selected = [(t, a) for t, a, valid in zip(times, angles, mask) if valid]
    if any(not math.isfinite(v) for pair in selected for v in pair):
        raise ValueError("Valid history contains nonfinite times or headings")
    if any(not -1.0 <= t <= 0.0 for t, _ in selected):
        raise ValueError("Turn-rate estimation only permits the one-second history")
    if any(b[0] <= a[0] for a, b in zip(selected, selected[1:])):
        raise ValueError("History times must increase")
    if len(selected) < 2:
        return TurnRateEstimate(0.0, len(selected), True)
    unwrapped = [selected[0][1]]
    for (_, previous), (_, current) in zip(selected, selected[1:]):
        difference = current - previous
        unwrapped.append(unwrapped[-1] + math.atan2(math.sin(difference), math.cos(difference)))
    mean_t = math.fsum(t for t, _ in selected) / len(selected)
    mean_yaw = math.fsum(unwrapped) / len(selected)
    denominator = math.fsum((t - mean_t) ** 2 for t, _ in selected)
    rate = math.fsum((t - mean_t) * (yaw - mean_yaw)
                     for (t, _), yaw in zip(selected, unwrapped)) / denominator
    if not math.isfinite(rate):
        raise ValueError("Nonfinite turn-rate estimate")
    return TurnRateEstimate(rate, len(selected), False)


def predict_cv(observation: Observation, config: ProtocolConfig = ProtocolConfig()) -> Prediction:
    """Continue the current measured velocity vector at constant speed/direction."""
    (x, y), (vx, vy) = _current_motion(observation)
    times = config.target_times_s
    points = tuple((x + vx * t, y + vy * t) for t in times)
    return Prediction(points, (True,) * len(times), times)


def _rotation_integrals(theta: float) -> tuple[float, float]:
    """Stable sin(theta)/theta and (1-cos(theta))/theta, including zero turn."""
    if abs(theta) < 1e-4:
        square = theta * theta
        return 1 - square / 6 + square * square / 120, theta * (0.5 - square / 24 + square * square / 720)
    return math.sin(theta) / theta, (1 - math.cos(theta)) / theta


def predict_ctrv(observation: Observation, config: ProtocolConfig = ProtocolConfig()) -> Prediction:
    """Rotate current velocity at constant fitted body-yaw rate and integrate it.

    Retains the current velocity/body-heading offset, including reverse motion.
    At zero turn rate this reduces exactly to vector CV; no rate clipping is used.
    """
    (x, y), (vx, vy) = _current_motion(observation)
    omega = estimate_turn_rate(observation).radians_per_second
    times = config.target_times_s
    points = []
    for t in times:
        sinc, cosc = _rotation_integrals(omega * t)
        points.append((x + t * (vx * sinc - vy * cosc),
                       y + t * (vx * cosc + vy * sinc)))
    return Prediction(tuple(points), (True,) * len(times), times)
