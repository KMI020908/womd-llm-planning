"""Offline split isolation and reproducibility checks."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

from src.data.split_protocol import ScenarioRecord, manifest_sha256, select_manifests, source_objects

ROOT = Path(__file__).resolve().parents[1]


def split_fixture() -> tuple[dict, dict]:
    """Build disjoint synthetic ID-only pools with two candidates per role."""
    config = {"selection_seed": 67, "roles": {}}
    pools = {}
    for number, name in enumerate(("train", "dev", "holdout")):
        role = {"official_split": "training" if name == "train" else "validation",
                "shard_count": 10, "shard_indices": [number + 1], "sample_count": 1}
        config["roles"][name] = role
        pools[name] = [ScenarioRecord(hashlib.sha256(f"{name}-{i}".encode()).hexdigest(),
                      role["official_split"], source_objects(role)[0], "123", i) for i in range(2)]
    return config, pools


class SplitProtocolTests(unittest.TestCase):
    def test_order_independent_and_disjoint(self):
        config, pools = split_fixture()
        a = select_manifests(pools, config)
        b = select_manifests({k: reversed(v) for k, v in reversed(list(pools.items()))}, config)
        self.assertEqual(a, b)
        self.assertEqual(len({r.scenario_key for records in a.values() for r in records}), 3)

    def test_insufficient_pool_fails(self):
        config, pools = split_fixture()
        config["roles"]["train"]["sample_count"] = 3
        with self.assertRaisesRegex(ValueError, "Insufficient train"):
            select_manifests(pools, config)

    def test_duplicate_even_outside_selected_subset_fails(self):
        config, pools = split_fixture()
        r = pools["dev"][1]
        pools["dev"][1] = ScenarioRecord(pools["train"][1].scenario_key, r.official_split,
                                         r.source_object, r.source_generation, r.record_index)
        with self.assertRaisesRegex(ValueError, "Duplicate scenario"):
            select_manifests(pools, config)

    def test_duplicate_locator_and_generation_mismatch_fail(self):
        for generation in ("123", "124"):
            config, pools = split_fixture()
            a, b = pools["train"]
            pools["train"][1] = ScenarioRecord(b.scenario_key, b.official_split,
                                              b.source_object, generation, a.record_index)
            with self.assertRaises(ValueError):
                select_manifests(pools, config)

    def test_wrong_source_empty_source_and_missing_role_fail(self):
        for change in ("wrong_source", "empty", "missing", "overlap"):
            config, pools = split_fixture()
            if change == "wrong_source":
                config["roles"]["train"]["shard_indices"] = [9]
            elif change == "empty":
                pools["train"] = []
            elif change == "missing":
                del pools["holdout"]
            else:
                config["roles"]["holdout"] = deepcopy(config["roles"]["dev"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                select_manifests(pools, config)

    def test_no_model_or_target_data_in_index(self):
        self.assertEqual(set(ScenarioRecord.__dataclass_fields__),
                         {"scenario_key", "official_split", "source_object", "source_generation", "record_index"})

    def test_hash_tracks_identity_order_and_generation(self):
        _, pools = split_fixture()
        a, b = pools["train"]
        self.assertNotEqual(manifest_sha256([a, b]), manifest_sha256([b, a]))
        changed = ScenarioRecord(a.scenario_key, a.official_split, a.source_object, "124", a.record_index)
        self.assertNotEqual(manifest_sha256([a]), manifest_sha256([changed]))

    def test_invalid_identity_and_source_rejected(self):
        _, pools = split_fixture()
        record = pools["train"][0]
        from dataclasses import asdict
        for field, value in (("scenario_key", "raw-id"), ("source_generation", "0"),
                             ("record_index", -1), ("record_index", True),
                             ("official_split", "test"), ("source_object", "other")):
            fields = asdict(record); fields[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                ScenarioRecord(**fields)


class SplitNotebookTests(unittest.TestCase):
    def test_embedded_sources_config_and_syntax(self):
        nb = json.loads((ROOT / "experiments/archive/structured_pilot/04_data_protocol.ipynb").read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        archived_source = ROOT / "experiments/archive/structured_pilot/split_protocol.py"
        self.assertIn(archived_source.read_text().strip(), [c.strip() for c in code])
        config = json.loads((ROOT / "experiments/archive/structured_pilot/structured_pilot_v2.json").read_text())
        self.assertTrue(any(json.dumps(config, ensure_ascii=False, sort_keys=True) in c for c in code))
        for source in code:
            if not source.startswith("%pip"):
                ast.parse(source)
        self.assertTrue(all(not c.get("outputs") and c.get("execution_count") is None
                            for c in nb["cells"] if c["cell_type"] == "code"))


class CurrentProtocolTests(unittest.TestCase):
    def test_seed_67_simple_sources_and_verified_manifests(self):
        from scripts.validate_protocol_outputs import validate_outputs
        config = json.loads((ROOT / "configs/data_protocol_v4.json").read_text())
        self.assertEqual(config["selection_seed"], 67)
        self.assertNotIn("excluded_diagnostic_keys", config)
        self.assertEqual(config["roles"]["train"]["shard_indices"], [1, 2, 3, 4, 5])
        self.assertEqual(config["roles"]["dev"]["shard_indices"], [1])
        self.assertEqual(config["roles"]["holdout"]["shard_indices"], [2])
        report = validate_outputs(ROOT / "results/data_protocol_v4")
        self.assertEqual(report["selected_counts"], {"train": 2048, "dev": 256, "holdout": 256})
        self.assertTrue(report["full_pool_selection_independently_reproduced"])
        evaluation = json.loads((ROOT / "configs/evaluation_v2.json").read_text())
        self.assertEqual(evaluation["selection_seed"], 67)
        self.assertNotEqual((ROOT / evaluation["roles"]["dev"]["manifest"]).read_bytes(),
                            (ROOT / "results/data_protocol_v3/dev_manifest.jsonl").read_bytes())


class ProtocolArtifactTests(unittest.TestCase):
    def test_notebook_exports_roundtrip_and_changed_selection_is_rejected(self):
        from dataclasses import asdict
        from datetime import datetime, timezone
        import importlib.metadata as metadata
        import platform
        import tempfile
        from scripts.validate_protocol_outputs import validate_outputs
        config = json.loads((ROOT / 'experiments/archive/structured_pilot/structured_pilot_v2.json').read_text())
        pools, sources = {}, []
        for role, spec in config['roles'].items():
            pools[role] = []
            for name in source_objects(spec):
                count = 512 if role == 'train' else 300
                sources.append({'object': name, 'bucket': config['bucket'], 'role': role,
                                'generation': '123', 'bytes': 100, 'crc32c': 'synthetic',
                                'records': count, 'complete_scan': True})
                pools[role].extend(ScenarioRecord(hashlib.sha256(f'{name}:{i}'.encode()).hexdigest(),
                                   spec['official_split'], name, '123', i) for i in range(count))
        selected = select_manifests(pools, config)
        nb = json.loads((ROOT / 'experiments/archive/structured_pilot/04_data_protocol.ipynb').read_text())
        class Checked:
            testsRun = 8
            def wasSuccessful(self):
                return True
        class Metadata:
            def version(self, name):
                return 'synthetic'
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'scanned_index.jsonl').write_text('\n'.join(
                json.dumps({'role': role, **asdict(r)}) for role, rows in pools.items() for r in rows) + '\n')
            namespace = {'CONFIG': config, 'OUT': out, 'selected': selected, 'pools': pools,
                         'scanned_sources': sources, 'checked': Checked(), 'asdict': asdict,
                         'datetime': datetime, 'timezone': timezone, 'metadata': Metadata(),
                         'platform': platform, 'hashlib': hashlib, 'json': json,
                         'manifest_sha256': manifest_sha256}
            exec(''.join(nb['cells'][-1]['source']), namespace)
            report = validate_outputs(out)
            self.assertEqual(report['selected_counts'], {'train': 2048, 'dev': 256, 'holdout': 256})
            self.assertTrue(report['full_pool_selection_independently_reproduced'])
            path = out / 'train_manifest.jsonl'
            lines = path.read_text().splitlines()
            lines[0], lines[1] = lines[1], lines[0]
            path.write_text('\n'.join(lines) + '\n')
            with self.assertRaisesRegex(ValueError, 'Independent selection'):
                validate_outputs(out)
