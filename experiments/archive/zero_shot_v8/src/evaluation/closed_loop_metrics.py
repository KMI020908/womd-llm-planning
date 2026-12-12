"""Scenario-level closed-loop summaries with explicit failure and coverage accounting."""
import statistics
from typing import Iterable

BINARY_CLOSED_METRICS = ("overlap", "offroad", "kinematic_infeasibility")


def summarize_episode(step_rows: list[dict], initial_metrics: dict, expected_steps: int,
                      failure: str | None) -> dict:
    """A finished rollout is not necessarily collision-free or otherwise successful."""
    completed = failure is None and len(step_rows) == expected_steps
    result = {"completed": completed, "executed_steps": len(step_rows), "expected_steps": expected_steps,
              "failure": failure, "initial_overlap": initial_metrics.get("overlap"),
              "initial_offroad": initial_metrics.get("offroad")}
    for name in BINARY_CLOSED_METRICS:
        values = [row[name] for row in step_rows if row.get(name) is not None]
        result[name + "_valid_steps"] = len(values)
        result[name + "_any"] = any(v > 0 for v in values) if values else None
        result[name + "_step_fraction"] = statistics.mean(v > 0 for v in values) if values else None
    divergences = [row["log_divergence"] for row in step_rows if row.get("log_divergence") is not None]
    result["log_divergence_valid_steps"] = len(divergences)
    result["mean_log_divergence_m"] = statistics.mean(divergences) if divergences else None
    result["final_log_divergence_m"] = step_rows[-1].get("log_divergence") if completed else None
    result["controller_clipped_steps"] = sum(row.get("acceleration_clipped", False) or row.get("curvature_clipped", False)
                                             for row in step_rows)
    tracking = [row["tracking_error_m"] for row in step_rows if row.get("tracking_error_m") is not None]
    result["mean_tracking_error_m"] = statistics.mean(tracking) if tracking else None
    # Full-horizon event-free completion is only a diagnostic, not a safety claim.
    has_coverage = all(result[name + "_valid_steps"] == expected_steps for name in BINARY_CLOSED_METRICS)
    result["completed_without_flagged_events"] = (completed and has_coverage
        and not any(result[name + "_any"] for name in BINARY_CLOSED_METRICS))
    return result


def summarize_closed_loop(episodes: Iterable[dict]) -> list[dict]:
    """Report any observed events and complete-horizon rates separately."""
    groups = {}
    for row in episodes:
        groups.setdefault((row["split"], row["model_id"]), []).append(row)
    summaries = []
    for (split, model_id), rows in sorted(groups.items()):
        keys = [row["scenario_key"] for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate scenario/model episodes")
        item = {"split": split, "model_id": model_id, "attempted_scenarios": len(rows),
                "completed_scenarios": sum(row["completed"] for row in rows),
                "completion_rate": statistics.mean(row["completed"] for row in rows),
                "failed_scenarios": sum(not row["completed"] for row in rows),
                "event_free_completed_scenarios": sum(row["completed_without_flagged_events"] for row in rows)}
        for metric in BINARY_CLOSED_METRICS:
            observed = [row[metric + "_any"] for row in rows if row[metric + "_any"] is not None]
            full = [row for row in rows if row["completed"] and row[metric + "_valid_steps"] == row["expected_steps"]]
            item[metric + "_observed_any_count"] = sum(observed)
            item[metric + "_observed_any_n"] = len(observed)
            item[metric + "_full_horizon_rate"] = statistics.mean(row[metric + "_any"] for row in full) if full else None
            item[metric + "_full_horizon_n"] = len(full)
        for metric in ("mean_log_divergence_m", "final_log_divergence_m", "mean_tracking_error_m"):
            values = [row[metric] for row in rows if row["completed"] and row[metric] is not None]
            item[metric] = statistics.mean(values) if values else None
            item[metric + "_n"] = len(values)
        summaries.append(item)
    return summaries
