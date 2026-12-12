"""Verify downloaded ID-only split artifacts without TensorFlow or raw WOMD."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.split_protocol import ScenarioRecord, manifest_sha256, select_manifests, source_objects


def validate_outputs(directory: Path) -> dict:
    """Check configuration, locators, counts, ID isolation and manifest checksums."""
    config = json.loads((directory / 'config.json').read_text())
    protocol_paths = {
        'structured_pilot_v2': ROOT / 'experiments/archive/structured_pilot/structured_pilot_v2.json',
        'data_protocol_v4': ROOT / 'configs/data_protocol_v4.json',
    }
    if config['experiment_id'] not in protocol_paths:
        raise ValueError('Unknown data protocol')
    expected = json.loads(protocol_paths[config['experiment_id']].read_text())
    if config != expected:
        raise ValueError('Executed configuration differs from local protocol')
    manifest = json.loads((directory / 'run_manifest.json').read_text())
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if manifest['config_sha256'] != digest:
        raise ValueError('Configuration digest mismatch')
    if manifest['training_performed'] or manifest['holdout_metrics_computed']:
        raise ValueError('Audit must not train or score holdout')
    if config['experiment_id'] == 'structured_pilot_v2':
        if manifest['synthetic_tests'] != {'run': 8, 'passed': True}:
            raise ValueError('Embedded tests did not pass')
        expected_source = ROOT / 'experiments/archive/structured_pilot/split_protocol.py'
    else:
        expected_source = ROOT / 'src/data/split_protocol.py'
    if (directory / 'source_module.py').read_bytes() != expected_source.read_bytes():
        raise ValueError('Executed source differs from tested module')
    sources = manifest['sources']
    if config.get('source_audit'):
        audit_path = ROOT / config['source_audit']
        audit_bytes = audit_path.read_bytes()
        audit = json.loads(audit_bytes)
        if (sources != audit['sources'] or manifest['source_audit'] != config['source_audit']
                or manifest['source_audit_sha256'] != hashlib.sha256(audit_bytes).hexdigest()):
            raise ValueError('Source audit provenance mismatch')
    names = [s['object'] for s in sources]
    declared = {o for spec in config['roles'].values() for o in source_objects(spec)}
    if len(names) != len(set(names)) or set(names) != declared:
        raise ValueError('Source inventory mismatch')
    if sum(s['bytes'] for s in sources) > config['max_download_bytes']:
        raise ValueError('Download budget exceeded')
    source_by_name = {s['object']: s for s in sources}
    if any(s['complete_scan'] is not True or s['records'] <= 0 or not s['crc32c'] for s in sources):
        raise ValueError('A source was not fully scanned')
    pools = {role: [] for role in config['roles']}
    scanned_index_bytes = (directory / 'scanned_index.jsonl').read_bytes()
    if ('scanned_index_sha256' in manifest
            and manifest['scanned_index_sha256'] != hashlib.sha256(scanned_index_bytes).hexdigest()):
        raise ValueError('Scanned index digest mismatch')
    for line in scanned_index_bytes.decode().splitlines():
        row = json.loads(line)
        role = row.pop('role')
        pools[role].append(ScenarioRecord(**row))
    reproduced = select_manifests(pools, config)
    for src in sources:
        rows = [r for r in pools[src['role']] if r.source_object == src['object']]
        if (len(rows) != src['records']
                or sorted(r.record_index for r in rows) != list(range(src['records']))
                or any(r.source_generation != src['generation'] for r in rows)):
            raise ValueError('Incomplete or inconsistent scanned source index')
    for role, rows in pools.items():
        digest = hashlib.sha256('\n'.join(sorted(r.scenario_key for r in rows)).encode()).hexdigest()
        if digest != manifest['scanned_id_sha256'][role]:
            raise ValueError('Full scanned index digest mismatch')
    seen, locators, counts, hashes = set(), set(), {}, {}
    for role, spec in config['roles'].items():
        rows = [ScenarioRecord(**json.loads(line)) for line in
                (directory / f'{role}_manifest.jsonl').read_text().splitlines()]
        if tuple(rows) != reproduced[role]:
            raise ValueError('Independent selection does not match notebook')
        if len(rows) != spec['sample_count'] or manifest['selected_counts'][role] != len(rows):
            raise ValueError(f'Wrong selected count: {role}')
        ranks = []
        for record in rows:
            src = source_by_name[record.source_object]
            if (record.source_object not in source_objects(spec) or src['role'] != role
                    or record.source_generation != src['generation']
                    or record.record_index >= src['records']):
                raise ValueError('Invalid selected source locator')
            locator = (record.source_object, record.source_generation, record.record_index)
            if record.scenario_key in seen or locator in locators:
                raise ValueError('Duplicate ID or locator in selection')
            seen.add(record.scenario_key); locators.add(locator)
            rank = hashlib.sha256(f"{config['selection_seed']}:{role}:{record.scenario_key}".encode()).hexdigest()
            ranks.append((rank, record.scenario_key))
        if ranks != sorted(ranks):
            raise ValueError('Selected records are not in deterministic rank order')
        hashes[role] = manifest_sha256(rows)
        if hashes[role] != manifest['manifest_sha256'][role]:
            raise ValueError('Manifest digest mismatch')
        counts[role] = len(rows)
    if manifest['duplicate_ids'] != 0:
        raise ValueError('Reported duplicate count is nonzero')
    checksums = {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in sorted(directory.iterdir()) if p.is_file()}
    return {'selected_counts': counts, 'manifest_sha256': hashes,
            'scanned_counts': {role: sum(s['records'] for s in sources if s['role'] == role)
                               for role in config['roles']},
            'download_bytes': sum(s['bytes'] for s in sources), 'files': checksums,
            'full_pool_selection_independently_reproduced': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_outputs(args.directory), ensure_ascii=False, indent=2))
