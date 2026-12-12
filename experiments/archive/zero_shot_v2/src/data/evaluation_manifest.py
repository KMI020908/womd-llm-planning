"""Verify shared scenario manifests and load their exact generation-pinned records."""
import hashlib
import json
from typing import Iterable, Iterator, Mapping

from src.data.split_protocol import ScenarioRecord, manifest_sha256
from src.data.womd_dataset import PlanningSample, ProtocolConfig, SampleContext, build_observation, build_target


def read_evaluation_manifest(payload: bytes, specification: Mapping) -> tuple[ScenarioRecord, ...]:
    """Verify the entire fixed role before selecting any smoke-run prefix."""
    if hashlib.sha256(payload).hexdigest() != specification["file_sha256"]:
        raise ValueError("Shared manifest file digest mismatch")
    records = tuple(ScenarioRecord(**json.loads(line)) for line in payload.splitlines())
    if len(records) != specification["sample_count"]:
        raise ValueError("Shared manifest count mismatch")
    if manifest_sha256(records) != specification["ordered_locator_sha256"]:
        raise ValueError("Shared manifest locator digest mismatch")
    if len({r.scenario_key for r in records}) != len(records):
        raise ValueError("Duplicate shared scenario ID")
    if len({(r.source_object, r.source_generation, r.record_index) for r in records}) != len(records):
        raise ValueError("Duplicate shared record locator")
    return records


def samples_from_selected_records(raw_records: Iterable[Mapping], selected: Iterable[ScenarioRecord],
                                  source_object: str, source_generation: str, role: str) -> Iterator[PlanningSample]:
    """Stream source order, verify every selected ID; any data failure aborts the run."""
    if role not in {"dev", "holdout"}:
        raise ValueError("Only shared evaluation roles are supported")
    selection = tuple(selected)
    if not selection:
        raise ValueError("Empty selection")
    if any(r.source_object != source_object or r.source_generation != source_generation for r in selection):
        raise ValueError("Selected source/generation mismatch")
    if any(r.official_split != "validation" for r in selection):
        raise ValueError("Evaluation roles must use official validation records")
    wanted = {r.record_index: r for r in selection}
    if len(wanted) != len(selection) or len({r.scenario_key for r in selection}) != len(selection):
        raise ValueError("Duplicate selected record")
    found = set()
    for index, raw in enumerate(raw_records):
        if index not in wanted:
            continue
        record = wanted[index]
        identity = raw["scenario/id"]
        if len(identity) != 1 or not isinstance(identity[0], bytes) or not identity[0]:
            raise ValueError("Invalid scenario ID")
        if hashlib.sha256(identity[0]).hexdigest() != record.scenario_key:
            raise ValueError("Selected scenario ID mismatch")
        observation, frame = build_observation(raw)
        target = build_target(raw, observation.ego_index, len(observation.agents.valid), frame, ProtocolConfig())
        found.add(index)
        yield PlanningSample(observation, target, SampleContext(record.scenario_key, role, index, frame))
        if found == set(wanted):
            break
    if found != set(wanted):
        raise ValueError("Selected records are missing; do not silently shorten evaluation")
