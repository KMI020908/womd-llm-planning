"""Mask-aware five-second trajectory metrics and scenario-level aggregation."""
import hashlib
import math
import statistics
import time
from typing import Callable, Iterable

from src.data.womd_dataset import Observation, PlanningSample, Prediction, ProtocolConfig, Target

METRIC_NAMES = ("ade_m", "fde_5s_m", "l2_1s_m", "l2_3s_m", "l2_5s_m")


def score_prediction(prediction: Prediction, target: Target) -> dict:
    """ADE averages valid target points; fixed-time errors never use earlier substitutes."""
    times = ProtocolConfig().target_times_s
    if target.times_s != times or prediction.times_s != times:
        raise ValueError("Evaluation requires the common 0.1..5.0 s grid")
    result = {name: None for name in METRIC_NAMES}
    result.update(target_valid_points=sum(target.valid), prediction_status=prediction.status,
                  target_mask_sha256=hashlib.sha256(bytes(target.valid)).hexdigest())
    if prediction.status != "ok":
        return result
    errors = tuple(math.hypot(px - tx, py - ty) if valid else None
                   for (px, py), (tx, ty), valid in zip(prediction.waypoints, target.waypoints, target.valid))
    if any(e is not None and not math.isfinite(e) for e in errors):
        raise ValueError("Nonfinite trajectory error")
    available = [e for e in errors if e is not None]
    result["ade_m"] = math.fsum(available) / len(available) if available else None
    for index, key in ((9, "l2_1s_m"), (29, "l2_3s_m"), (49, "l2_5s_m"), (49, "fde_5s_m")):
        result[key] = errors[index]
    return result


def evaluate_sample(sample: PlanningSample, model_id: str,
                    planner: Callable[[Observation, ProtocolConfig], Prediction],
                    timing_repeats: int = 5) -> tuple[dict, Prediction]:
    """One warmup then repeated CPU planner calls; excludes loading and metrics time."""
    if type(timing_repeats) is not int or timing_repeats <= 0:
        raise ValueError("timing_repeats must be a positive integer")
    config = ProtocolConfig()
    durations = []
    error = None
    try:
        prediction = planner(sample.observation, config)
        for _ in range(timing_repeats):
            start = time.perf_counter_ns()
            prediction = planner(sample.observation, config)
            durations.append((time.perf_counter_ns() - start) / 1e6)
        scores = score_prediction(prediction, sample.target)
    except (ValueError, OverflowError) as exc:
        # Numeric/contract failures remain in the attempted-scenario denominator.
        prediction = Prediction(((0.0, 0.0),) * 50, (False,) * 50, config.target_times_s, "invalid_output")
        scores = score_prediction(prediction, sample.target)
        error = f"{type(exc).__name__}: {exc}"
    row = {"model_id": model_id, "scenario_key": sample.context.scenario_key,
           "split": sample.context.split, "record_index": sample.context.record_index,
           **scores, "latency_ms": statistics.median(durations) if durations and error is None else None,
           "timed_calls": len(durations), "error": error}
    return row, prediction


def summarize_rows(rows: Iterable[dict]) -> list[dict]:
    """Equal weight per scenario; publish each metric's own denominator and failure rate."""
    groups = {}
    for row in rows:
        groups.setdefault((row["split"], row["model_id"]), []).append(row)
    summary = []
    for (split, model_id), group in sorted(groups.items()):
        keys = [row["scenario_key"] for row in group]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate scenario/model rows would bias the average")
        invalid = sum(row["prediction_status"] != "ok" for row in group)
        item = {"split": split, "model_id": model_id, "attempted_scenarios": len(group),
                "invalid_predictions": invalid, "invalid_output_rate": invalid / len(group),
                "scenarios_without_target": sum(row["target_valid_points"] == 0 for row in group)}
        for key in METRIC_NAMES:
            values = [row[key] for row in group if row[key] is not None]
            item[key] = statistics.mean(values) if values else None
            item[key + "_n"] = len(values)
        latencies = sorted(row["latency_ms"] for row in group if row["latency_ms"] is not None)
        item["latency_median_ms"] = statistics.median(latencies) if latencies else None
        item["latency_p95_ms"] = latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None
        item["latency_n"] = len(latencies)
        summary.append(item)
    return summary


def paired_ade_rows(rows: Iterable[dict]) -> list[dict]:
    """Join CV/CTRV by split and ID; positive CV-minus-CTRV means lower CTRV ADE."""
    groups = {}
    for row in rows:
        key = (row["split"], row["scenario_key"])
        methods = groups.setdefault(key, {})
        if row["model_id"] in methods:
            raise ValueError("Duplicate method for a paired scenario")
        methods[row["model_id"]] = row
    result = []
    for (split, key), methods in sorted(groups.items()):
        if set(methods) != {"cv", "ctrv"}:
            raise ValueError("Both methods must attempt exactly the same scenario IDs")
        cv, ctrv = methods["cv"], methods["ctrv"]
        if (cv["target_valid_points"] != ctrv["target_valid_points"]
                or cv["target_mask_sha256"] != ctrv["target_mask_sha256"]):
            raise ValueError("Paired methods must use identical target masks")
        difference = cv["ade_m"] - ctrv["ade_m"] if cv["ade_m"] is not None and ctrv["ade_m"] is not None else None
        result.append({"split": split, "scenario_key": key, "ade_cv_minus_ctrv_m": difference})
    return result
