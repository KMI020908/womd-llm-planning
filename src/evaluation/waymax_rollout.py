"""Waymax bicycle rollouts with causal observations and a shared waypoint controller.

Heavy dependencies are imported only when constructing WaymaxRuntime in Kaggle.
"""
from dataclasses import asdict, dataclass
import math
import statistics
import time
from typing import Callable

from src.data.womd_dataset import Observation, Prediction, ProtocolConfig
from src.data.waymax_observation import observation_from_simulation
from src.evaluation.controller import ControllerConfig, EgoMotion, commit_plan, control_waypoints, scheduled_replan
from src.evaluation.closed_loop_metrics import summarize_episode


@dataclass(frozen=True)
class RolloutConfig:
    """Five seconds of simulation, replanning every five 0.1-second steps."""

    num_steps: int = 50
    replan_steps: int = 5

    def __post_init__(self) -> None:
        if type(self.num_steps) is not int or not 1 <= self.num_steps <= 80:
            raise ValueError("num_steps must be an integer in [1, 80]")
        if type(self.replan_steps) is not int or not 1 <= self.replan_steps <= 50:
            raise ValueError("replan_steps must be an integer in [1, 50]")


class WaymaxRuntime:
    """Single-agent environment; other objects replay the log and may appear later."""

    def __init__(self, controller_config: ControllerConfig = ControllerConfig()) -> None:
        import jax
        import jax.numpy as jnp
        from waymax import config, datatypes, dynamics, env, metrics
        from waymax.metrics.comfort import KinematicsInfeasibilityMetric

        if max(controller_config.max_accel, controller_config.max_brake) > 6.0 or controller_config.max_curvature > 0.3:
            raise ValueError("Controller limits exceed the explicitly configured Waymax dynamics")
        self.controller_config = controller_config
        self.jax, self.jnp, self.datatypes = jax, jnp, datatypes
        self.environment = env.PlanningAgentEnvironment(
            dynamics_model=dynamics.InvertibleBicycleModel(dt=0.1, max_accel=6.0, max_steering=0.3, normalize_actions=False),
            config=config.EnvironmentConfig(max_num_objects=128, init_steps=11,
                controlled_object=config.ObjectType.SDC, compute_reward=False,
                allow_new_objects_after_warmup=True, metrics=config.MetricsConfig(metrics_to_run=())),
        )
        self._overlap = metrics.OverlapMetric()
        self._offroad = metrics.OffroadMetric()
        self._divergence = metrics.LogDivergenceMetric()
        self._kinematic = KinematicsInfeasibilityMetric(dt=0.1, max_acc=10.4, max_steering=0.3)
        self.step = jax.jit(self._causal_step)
        self.metric_arrays = jax.jit(self._metric_arrays)

    def reset(self, loaded_state, raw: dict):
        """Undo the loader's full-log dimension averaging before initializing history."""
        n = loaded_state.num_objects
        dimensions = {}
        for field in ("length", "width", "height"):
            dimensions[field] = self.jnp.concatenate([
                self.jnp.asarray(raw[f"state/{part}/{field}"], dtype=self.jnp.float32).reshape(n, steps)
                for part, steps in (("past", 10), ("current", 1), ("future", 80))
            ], axis=-1)
        loaded_state = loaded_state.replace(log_trajectory=loaded_state.log_trajectory.replace(**dimensions))
        return self.environment.reset(loaded_state)

    def _causal_step(self, state, action):
        """Hold ego dimensions/z; update background geometry from its now-current log."""
        advanced = self.environment.step(state, action)
        t = advanced.timestep
        replacements = {}
        for field in ("length", "width", "height", "z"):
            previous = getattr(state.sim_trajectory, field)[:, state.timestep]
            background_now = getattr(state.log_trajectory, field)[:, t]
            values = self.jnp.where(state.object_metadata.is_sdc, previous, background_now)
            replacements[field] = getattr(advanced.sim_trajectory, field).at[:, t].set(values)
        return advanced.replace(sim_trajectory=advanced.sim_trajectory.replace(**replacements))

    def _metric_arrays(self, state, ego):
        """Overlap needs all actors; offroad can be evaluated on ego alone."""
        jnp, jax = self.jnp, self.jax
        ego_valid = state.sim_trajectory.valid[ego, state.timestep]
        results = {}
        for name, metric in (("overlap", self._overlap), ("log_divergence", self._divergence),
                             ("kinematic_infeasibility", self._kinematic)):
            result = metric.compute(state)
            valid = result.valid[ego] & ego_valid
            if name == "kinematic_infeasibility":
                valid = valid & (state.timestep > 10)
            results[name] = (result.value[ego], valid)
        take = lambda array: jax.lax.dynamic_slice_in_dim(array, ego, 1, axis=0)
        ego_state = state.replace(
            sim_trajectory=jax.tree_util.tree_map(take, state.sim_trajectory),
            log_trajectory=jax.tree_util.tree_map(take, state.log_trajectory),
            object_metadata=jax.tree_util.tree_map(take, state.object_metadata),
        )
        result = self._offroad.compute(ego_state)
        road = state.roadgraph_points
        has_edges = jnp.any(road.valid & ((road.types == 15) | (road.types == 16)))
        results["offroad"] = (result.value[0], result.valid[0] & ego_valid & has_edges)
        return results

    def read_metrics(self, state, ego: int) -> dict:
        """Synchronize metric outputs and preserve unavailable values as None."""
        arrays = self.jax.device_get(self.metric_arrays(state, ego))
        result = {}
        for name, (value, valid) in arrays.items():
            if bool(valid) and not math.isfinite(float(value)):
                raise ValueError(f"Nonfinite valid metric: {name}")
            result[name] = float(value) if bool(valid) else None
        return result

    def motion(self, state, ego: int) -> EgoMotion:
        t = int(state.timestep)
        trajectory = state.sim_trajectory
        if not bool(trajectory.valid[ego, t]):
            raise ValueError("Simulated ego became invalid")
        return EgoMotion(*(float(getattr(trajectory, field)[ego, t]) for field in ("x", "y", "yaw", "vel_x", "vel_y")))

    def action(self, acceleration: float, curvature: float):
        return self.datatypes.Action(data=self.jnp.asarray([acceleration, curvature], dtype=self.jnp.float32),
                                     valid=self.jnp.asarray([True], dtype=self.jnp.bool_))


def run_waymax_episode(runtime: WaymaxRuntime, loaded_state, raw: dict,
                       planner: Callable[[Observation, ProtocolConfig], Prediction], model_id: str,
                       scenario_key: str, split: str, record_index: int,
                       rollout_config: RolloutConfig = RolloutConfig(), capture_frames: bool = False) -> dict:
    """Run one attempt; a stopped/failed episode remains in scenario denominators."""
    started = time.perf_counter()
    state = runtime.reset(loaded_state, raw)
    ego_slots = [i for i, v in enumerate(state.object_metadata.is_sdc.tolist()) if v]
    if len(ego_slots) != 1 or int(state.timestep) != 10:
        raise ValueError("Expected one SDC and reset timestep 10")
    ego = ego_slots[0]
    if int(state.remaining_timesteps) < rollout_config.num_steps:
        raise ValueError("Not enough logged environment time for this rollout")
    initial = runtime.read_metrics(state, ego)
    rows, frames, latencies = [], [], []
    ego_trace = []
    failure = None
    plan = None
    replans = 0

    def capture() -> None:
        from waymax import visualization
        from PIL import Image, ImageDraw

        image = Image.fromarray(visualization.plot_simulator_state(state, use_log_traj=False)).convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 22), fill="white")
        draw.text((8, 5), f"{model_id.upper()} | t={(int(state.timestep) - 10) / 10:.1f}s | background: log replay", fill="black")
        frames.append(image)

    if capture_frames:
        capture()
    start_motion = runtime.motion(state, ego)
    ego_trace.append((start_motion.x, start_motion.y))
    for index in range(rollout_config.num_steps):
        try:
            t = int(state.timestep)
            if scheduled_replan(index, rollout_config.replan_steps):
                observation, frame = observation_from_simulation(state)
                before = time.perf_counter_ns()
                prediction = planner(observation, ProtocolConfig())
                latencies.append((time.perf_counter_ns() - before) / 1e6)
                plan = commit_plan(prediction, frame, t)
                replans += 1
            motion = runtime.motion(state, ego)
            command = control_waypoints(motion, plan, t, runtime.controller_config)
            target_point = plan.waypoints[t - plan.start_step]
            state = runtime.step(state, runtime.action(command.acceleration, command.curvature))
            values = runtime.read_metrics(state, ego)
            motion = runtime.motion(state, ego)
            tracking_error = math.hypot(motion.x - target_point[0], motion.y - target_point[1])
            rows.append({"simulation_time_s": (index + 1) / 10, "state_timestep": int(state.timestep),
                         **values, **asdict(command), "speed_mps": motion.speed, "tracking_error_m": tracking_error})
            ego_trace.append((motion.x, motion.y))
            if capture_frames and ((index + 1) % rollout_config.replan_steps == 0 or index + 1 == rollout_config.num_steps):
                capture()
        except (ValueError, OverflowError) as exc:
            failure = f"{type(exc).__name__}: {exc}"
            break
    summary = {"model_id": model_id, "scenario_key": scenario_key, "split": split, "record_index": record_index,
               **summarize_episode(rows, initial, rollout_config.num_steps, failure), "replans": replans,
               "planner_latency_median_ms": statistics.median(latencies) if latencies else None,
               "wall_s": time.perf_counter() - started}
    for row in rows:
        row.update(model_id=model_id, scenario_key=scenario_key, split=split, record_index=record_index)
    return {"summary": summary, "steps": rows, "frames": frames, "ego_trace": ego_trace, "final_state": state}
