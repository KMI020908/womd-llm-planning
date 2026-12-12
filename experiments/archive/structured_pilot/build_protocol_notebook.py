"""Build a standalone CPU-only split audit; no training or holdout scoring."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_notebook() -> None:
    """Embed versioned source, offline tests and an ID-only full shard scan."""
    cells = []

    def add(kind: str, source: str) -> None:
        cell = {"cell_type": kind, "id": f"protocol-{len(cells):02d}",
                "metadata": {}, "source": source.strip().splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
# 04 · Разделение данных до обучения

**not executed на WOMD.** CPU + Internet. Сначала подключите Google Cloud credentials
к новому notebook и сообщите Codex «готово». Не вставляйте секреты в код.

Проектный пилот: 2048 train / 256 dev / 256 holdout из пяти training и двух validation
шардов, исключая шард 0 и все 60 диагностических ID. Это не официальный test и не
репрезентативный benchmark. Независимость по логам/географии не подтверждена.

Все объявленные шарды читаются полностью, по одному. Ожидается несколько GB сетевого
трафика; жёсткий предел — 16 GiB по metadata до скачивания. Сырые файлы временные,
после чтения удаляются; outputs содержат только хеши ID, локаторы и агрегаты.
Отбираем по SHA256(seed:role:scenario_key); future/target не декодируются в индекс.
Holdout не оценивается. Обучение и запуск planner здесь отсутствуют.
""")
    add("code", "%pip install -q google-cloud-storage==3.17.1 google-crc32c==1.9.0")
    add("code", """
import base64
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import shutil
import tempfile
import unittest
from copy import deepcopy
import google_crc32c
from google.cloud import storage
import tensorflow as tf

OUT = Path('/kaggle/working/data_protocol_outputs')
OUT.mkdir(parents=True, exist_ok=True)
print('CPU split audit; TensorFlow', tf.__version__)
""")
    config = json.loads((ROOT / "configs/structured_pilot_v2.json").read_text())
    add("code", "CONFIG = json.loads(" + repr(json.dumps(config, ensure_ascii=False, sort_keys=True)) + ")")
    module = (ROOT / "src/data/split_protocol.py").read_text()
    add("code", module)
    tests = (ROOT / "tests/test_split_protocol.py").read_text()
    subset = tests[tests.index("def split_fixture"):tests.index("class SplitNotebookTests")]
    add("code", subset + """
suite = unittest.defaultTestLoader.loadTestsFromTestCase(SplitProtocolTests)
checked = unittest.TextTestRunner(verbosity=2).run(suite)
assert checked.wasSuccessful()
""")
    # Reuse the previously executed credential conversion; no implicit ADC fallback.
    previous = json.loads((ROOT / "notebooks/01_dataset_api.ipynb").read_text())
    auth = next("".join(c["source"]) for c in previous["cells"]
                if "from kaggle_secrets import UserSecretsClient" in "".join(c["source"]))
    auth = auth[:auth.index("source_info = {}")]
    add("markdown", """
## Авторизация и pin источников

Сначала фиксируем metadata всех семи объектов, проверяем общий объём,
затем читаем по 1024 байта каждого объекта. Любая ошибка авторизации останавливает запуск.
Изменение generation меняет manifest; последующие эксперименты обязаны использовать
проверенный manifest и соответствующие поколения объектов.
""")
    add("code", auth + """
sources = {}
for role, spec in CONFIG['roles'].items():
    for name in source_objects(spec):
        blob = storage_client.bucket(CONFIG['bucket']).get_blob(name)
        if blob is None:
            raise RuntimeError(f'Missing declared source: {name}')
        sources[name] = {'bucket': CONFIG['bucket'], 'object': name, 'role': role,
                         'generation': str(blob.generation), 'bytes': int(blob.size), 'crc32c': blob.crc32c}
assert sum(s['bytes'] for s in sources.values()) <= CONFIG['max_download_bytes'], 'Download budget exceeded'
for src in sources.values():
    blob = storage_client.bucket(src['bucket']).blob(src['object'], generation=int(src['generation']))
    assert len(blob.download_as_bytes(start=0, end=1023)) == 1024
print('All 1 KB probes passed; planned bytes:', sum(s['bytes'] for s in sources.values()))
""")
    add("markdown", """
## Полное сканирование ID

Для каждого шарда проверяем размер и CRC32C, последовательно читаем TFRecord до EOF.
Сохраняем только SHA256 scenario/id и позицию записи. Нет фильтра по числу future-точек,
типу движения или результатам CV/CTRV. При нехватке записей протокол завершится ошибкой;
автоматически добавлять шарды или менять seed нельзя.
""")
    add("code", """
def file_crc32c(path: Path) -> str:
    checksum = google_crc32c.Checksum()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            checksum.update(chunk)
    return base64.b64encode(checksum.digest()).decode('ascii')

pools = {name: [] for name in CONFIG['roles']}
scanned_sources = []
for role, spec in CONFIG['roles'].items():
    for name in source_objects(spec):
        src = sources[name]
        # TemporaryDirectory keeps raw data outside /kaggle/working and removes it even on failure.
        with tempfile.TemporaryDirectory(prefix='womd_split_', dir='/tmp') as directory:
            path = Path(directory) / 'source.tfrecord'
            assert shutil.disk_usage(directory).free >= src['bytes'] + 512 * 1024**2, 'Insufficient disk'
            blob = storage_client.bucket(src['bucket']).blob(name, generation=int(src['generation']))
            blob.download_to_filename(str(path), checksum='crc32c')
            assert path.stat().st_size == src['bytes']
            assert file_crc32c(path) == src['crc32c']
            count = 0
            dataset = tf.data.TFRecordDataset(str(path), compression_type='', num_parallel_reads=1)
            for index, serialized in enumerate(dataset):
                # parse_single_example requests scenario/id only; no planning features or targets.
                parsed = tf.io.parse_single_example(serialized, {'scenario/id': tf.io.FixedLenFeature([], tf.string)})
                identity = parsed['scenario/id'].numpy()
                if not identity:
                    raise ValueError('Empty scenario ID')
                pools[role].append(ScenarioRecord(hashlib.sha256(identity).hexdigest(),
                    spec['official_split'], name, src['generation'], index))
                count += 1
            del dataset
            scanned_sources.append({**src, 'records': count, 'complete_scan': True})
            print(role, name.rsplit('/', 1)[-1], 'records:', count, '; CRC32C OK; EOF reached')

# Preserve the complete ID-only index for independent selection/duplicate auditing.
(OUT / 'scanned_index.jsonl').write_text('\\n'.join(
    json.dumps({'role': role, **asdict(r)}, sort_keys=True)
    for role, records in pools.items() for r in records) + '\\n')
selected = select_manifests(pools, CONFIG)
for role, records in selected.items():
    print(role, 'scanned:', len(pools[role]), 'selected:', len(records))
""")
    add("markdown", """
## Зафиксированный manifest

Успешный аудит подтверждает только объёмы и отсутствие общих scenario ID в прочитанном
пуле. После проверки артефактов отдельно материализуем разрешённые входы, проверим
маски/полноту target и вычислительный бюджет. Нельзя оценивать holdout до фиксации
всех сравниваемых моделей и checkpoint. Смена источников/бюджета оформляется новой версией.
""")
    add("code", """
config_digest = hashlib.sha256(json.dumps(CONFIG, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
manifest = {
    'experiment_id': CONFIG['experiment_id'], 'utc': datetime.now(timezone.utc).isoformat(),
    'config_sha256': config_digest, 'sources': scanned_sources,
    'selected_counts': {k: len(v) for k, v in selected.items()},
    'manifest_sha256': {k: manifest_sha256(v) for k, v in selected.items()},
    'scanned_id_sha256': {k: hashlib.sha256('\\n'.join(sorted(r.scenario_key for r in v)).encode()).hexdigest()
                          for k, v in pools.items()},
    'duplicate_ids': 0, 'selected_diagnostic_overlap': 0,
    'excluded_diagnostics_observed': sum(r.scenario_key in set(CONFIG['excluded_diagnostic_keys'])
                                       for pool in pools.values() for r in pool),
    'synthetic_tests': {'run': checked.testsRun, 'passed': checked.wasSuccessful()},
    'python': platform.python_version(),
    'versions': {name: metadata.version(name) for name in ['tensorflow', 'google-cloud-storage', 'google-crc32c']},
    'training_performed': False, 'holdout_metrics_computed': False,
    'scope': CONFIG['evaluation']['scope'],
}
# Write only after the entire cross-role audit has passed.
for role, records in selected.items():
    payload = '\\n'.join(json.dumps(asdict(r), sort_keys=True) for r in records) + '\\n'
    (OUT / f'{role}_manifest.jsonl').write_text(payload)
(OUT / 'config.json').write_text(json.dumps(CONFIG, ensure_ascii=False, indent=2))
(OUT / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
(OUT / 'source_module.py').write_text(SOURCE_MODULE)
print('ID-only audit complete. Training: False. Holdout scoring: False.')
""".replace("SOURCE_MODULE", repr(module)))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True,
          "language": "python", "sourceType": "notebook"}}, "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks/04_data_protocol.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")


if __name__ == '__main__':
    build_notebook()
