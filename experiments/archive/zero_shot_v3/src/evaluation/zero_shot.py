"""Single-call common-scenario evaluation, including invalid language outputs."""
import statistics
import time
from typing import Callable, Iterable, Mapping

from src.data.womd_dataset import Observation, PlanningSample, Prediction, ProtocolConfig
from src.models.zero_shot import invalid_prediction
from src.evaluation.open_loop import score_prediction


def evaluate_once(sample: PlanningSample, model_id: str,
                  planner: Callable[[Observation, ProtocolConfig], Prediction]) -> tuple[dict, Prediction]:
    """Time one complete planner call; never repeat expensive language generation."""
    start = time.perf_counter()
    error = None
    elapsed_ms = None
    try:
        prediction = planner(sample.observation, ProtocolConfig())
        elapsed_ms = (time.perf_counter() - start) * 1000
        scores = score_prediction(prediction, sample.target)
    except (ValueError, OverflowError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        prediction = invalid_prediction()
        scores = score_prediction(prediction, sample.target)
    if elapsed_ms is None:
        elapsed_ms = (time.perf_counter() - start) * 1000
    metadata = {} if error is not None else getattr(planner, "last_metadata", {})
    return {"model_id": model_id, "scenario_key": sample.context.scenario_key,
            "split": sample.context.split, "record_index": sample.context.record_index, **scores,
            "latency_ms": elapsed_ms, "timed_calls": 1,
            "error": error or metadata.get("failure_reason"),
            "prompt_tokens": metadata.get("prompt_tokens"),
            "generated_tokens": metadata.get("generated_tokens"),
            "prompt_sha256": metadata.get("prompt_sha256")}, prediction


def assert_common_attempts(rows: Iterable[dict], scenario_keys: Iterable[str], methods: Iterable[str]) -> None:
    """Require complete common attempts and identical target masks even after failures."""
    rows, keys, methods = tuple(rows), tuple(scenario_keys), tuple(methods)
    if not keys or len(set(keys)) != len(keys) or not methods or len(set(methods)) != len(methods):
        raise ValueError("Expected unique nonempty scenarios and methods")
    groups = {}
    for row in rows:
        key, method = row["scenario_key"], row["model_id"]
        if key not in keys or method not in methods or (key, method) in groups:
            raise ValueError("Unexpected or duplicate attempt")
        groups[key, method] = row
    if len(groups) != len(keys) * len(methods):
        raise ValueError("Methods did not attempt exactly the same scenarios")
    for method in methods:
        if tuple(row["scenario_key"] for row in rows if row["model_id"] == method) != keys:
            raise ValueError("Methods attempted scenarios in a different order")
    for key in keys:
        masks = {(groups[key, method]["target_mask_sha256"], groups[key, method]["split"],
                  groups[key, method]["target_valid_points"]) for method in methods}
        if len(masks) != 1:
            raise ValueError("Methods used different targets or roles")


def paired_method_rows(rows: Iterable[dict], scenario_keys: Iterable[str], methods: Iterable[str]) -> list[dict]:
    """Publish common-valid ADE differences plus all attempted/valid counts."""
    rows, keys, methods = tuple(rows), tuple(scenario_keys), tuple(methods)
    assert_common_attempts(rows, keys, methods)
    lookup = {(row["scenario_key"], row["model_id"]): row for row in rows}
    result = []
    for i, first in enumerate(methods):
        for second in methods[i + 1:]:
            differences = [lookup[key, first]["ade_m"] - lookup[key, second]["ade_m"]
                           for key in keys if lookup[key, first]["ade_m"] is not None
                           and lookup[key, second]["ade_m"] is not None]
            result.append({"method_a": first, "method_b": second, "attempted_pairs": len(keys),
                           "valid_pairs": len(differences),
                           "mean_ade_a_minus_b_m": statistics.mean(differences) if differences else None})
    return result
