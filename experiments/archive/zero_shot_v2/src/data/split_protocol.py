"""Deterministic scenario-level manifests; only ID hashes and locators are used."""
from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Iterable, Mapping


@dataclass(frozen=True)
class ScenarioRecord:
    """Locate a record in a generation-pinned source without exposing raw IDs."""

    scenario_key: str
    official_split: str
    source_object: str
    source_generation: str
    record_index: int

    def __post_init__(self) -> None:
        if (len(self.scenario_key) != 64
                or any(c not in "0123456789abcdef" for c in self.scenario_key)):
            raise ValueError("scenario_key must be a lowercase SHA256 digest")
        if self.official_split not in {"training", "validation"}:
            raise ValueError("Unsupported official split")
        if not self.source_object.startswith(f"uncompressed/tf_example/{self.official_split}/"):
            raise ValueError("Source object and official split disagree")
        if not self.source_generation.isdecimal() or int(self.source_generation) <= 0:
            raise ValueError("A positive pinned source generation is required")
        if type(self.record_index) is not int or self.record_index < 0:
            raise ValueError("record_index must be a nonnegative integer")


def source_objects(role: Mapping) -> tuple[str, ...]:
    """Resolve an explicit shard list, with no bucket listing order dependency."""
    split, count, indices = role["official_split"], role["shard_count"], role["shard_indices"]
    if split not in {"training", "validation"} or type(count) is not int or count <= 0:
        raise ValueError("Invalid source split or shard count")
    if (not indices or len(indices) != len(set(indices))
            or any(type(i) is not int or not 0 <= i < count for i in indices)):
        raise ValueError("Invalid or duplicate shard indices")
    return tuple(f"uncompressed/tf_example/{split}/{split}_tfexample.tfrecord-{i:05d}-of-{count:05d}"
                 for i in indices)


def select_manifests(records_by_role: Mapping[str, Iterable[ScenarioRecord]],
                     config: Mapping) -> dict[str, tuple[ScenarioRecord, ...]]:
    """Audit all scanned IDs before ranking; fail rather than fill or deduplicate."""
    roles = config["roles"]
    if set(roles) != {"train", "dev", "holdout"} or set(records_by_role) != set(roles):
        raise ValueError("Exactly train/dev/holdout roles are required")
    if type(config["selection_seed"]) is not int:
        raise ValueError("selection_seed must be an integer")
    excluded = set(config["excluded_diagnostic_keys"])
    seen_keys, seen_sources, seen_locators = set(), set(), set()
    result = {}
    for name, role in roles.items():
        count = role["sample_count"]
        if type(count) is not int or count <= 0:
            raise ValueError("sample_count must be a positive integer")
        if role["official_split"] != ("training" if name == "train" else "validation"):
            raise ValueError("Role uses the wrong official split")
        sources = set(source_objects(role))
        if sources & seen_sources:
            raise ValueError("Source shards overlap between roles")
        seen_sources.update(sources)
        candidates, observed_sources, generations = [], set(), {}
        for record in records_by_role[name]:
            if record.source_object not in sources or record.official_split != role["official_split"]:
                raise ValueError("Record is outside the declared role sources")
            if record.source_object in generations and generations[record.source_object] != record.source_generation:
                raise ValueError("Mixed generations within one source")
            generations[record.source_object] = record.source_generation
            observed_sources.add(record.source_object)
            locator = (record.source_object, record.source_generation, record.record_index)
            if locator in seen_locators:
                raise ValueError("Duplicate record locator")
            seen_locators.add(locator)
            if record.scenario_key in seen_keys:
                raise ValueError("Duplicate scenario ID within or across scanned roles")
            seen_keys.add(record.scenario_key)
            if record.scenario_key not in excluded:
                candidates.append(record)
        if observed_sources != sources:
            raise ValueError("A declared source has no scanned records")
        if len(candidates) < count:
            raise ValueError(f"Insufficient {name} candidates: {len(candidates)} < {count}")
        def rank(record: ScenarioRecord) -> tuple[str, str]:
            payload = f"{config['selection_seed']}:{name}:{record.scenario_key}"
            return hashlib.sha256(payload.encode()).hexdigest(), record.scenario_key
        result[name] = tuple(sorted(candidates, key=rank)[:count])
    return result


def manifest_sha256(records: Iterable[ScenarioRecord]) -> str:
    """Hash exact ordered identities and source locators using canonical JSON."""
    payload = json.dumps([asdict(r) for r in records], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
