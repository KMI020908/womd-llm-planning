"""Build the standalone, dev-only frozen LM smoke experiment for Kaggle."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('src/data/womd_dataset.py', 'src/data/split_protocol.py', 'src/models/kinematic.py',
           'src/models/zero_shot.py', 'src/models/trajectory_output.py', 'src/models/zero_shot_audit.py', 'src/models/hf_zero_shot.py', 'src/data/evaluation_manifest.py',
           'src/evaluation/open_loop.py', 'src/evaluation/zero_shot.py',
           'src/evaluation/axis_diagnostic.py', 'src/evaluation/named_axis_diagnostic.py',
           'src/evaluation/named_input_diagnostic.py', 'src/models/named_zero_shot.py',
           'src/models/coarse_zero_shot.py', 'src/evaluation/coarse_axis_diagnostic.py')


def build_notebook(config_name: str = 'zero_shot_v6.json') -> None:
    """Embed immutable dev manifest, code and offline checks; do not embed holdout IDs."""
    experiment = json.loads((ROOT / 'configs' / config_name).read_text())
    hybrid = experiment['experiment_id'] in {'emma_inspired_zero_shot_v6',
                                             'emma_inspired_zero_shot_v7',
                                             'emma_inspired_zero_shot_v8'}
    profile = experiment['experiment_id'] == 'emma_inspired_zero_shot_v8'
    evaluation = json.loads((ROOT / 'configs/evaluation_v2.json').read_text())
    sources = json.loads((ROOT / 'results/data_protocol_v4/run_manifest.json').read_text())['sources']
    sources = [s for s in sources if s['role'] == 'dev']
    dev_payload = (ROOT / evaluation['roles']['dev']['manifest']).read_bytes()
    modules = MODULES + (('src/models/hybrid_zero_shot.py', 'src/evaluation/hybrid_axis_diagnostic.py')
                         if hybrid else ())
    if profile:
        modules += ('src/models/profile_zero_shot.py', 'src/evaluation/profile_axis_diagnostic.py')
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in modules}
    cells = []

    def add(kind: str, source: str, hidden: bool = False) -> None:
        cell = {'cell_type': kind, 'id': f'zero-shot-{len(cells):02d}', 'metadata': {},
                'source': source.strip('\n').splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
            if hidden:
                cell['metadata']['jupyter'] = {'source_hidden': True}
        cells.append(cell)

    if hybrid:
        if profile:
            title = '# 04 · WOMD open-loop V8: profile Qwen14B (K=5) / CV / CTRV'
            intro = '''**V8 executed 2026-11-30; dev gate failed by coverage (26/30).** Первые 30 ID закреплённого seed-67 dev manifest одинаковы для всех методов.
Qwen2.5-14B-Instruct frozen NF4 и весь V4 scene input сохранены. LLM выдаёт профиль
из пяти пар `(v_i, kappa_i)` на фиксированные моменты 1..5 s (плоский массив из 10 чисел);
детерминированный кусочно-постоянный CTRV-интегратор с непрерывным heading строит общие 50 XY.
Частичный ответ остаётся invalid; retries/repair/fallback/CV fallback отсутствуют.

ADE/FDE/L2, invalid rate, coverage, latency и парные сравнения. Dev gate: 30/30 valid и ADE/FDE
не выше 1.25× CTRV. Holdout/closed-loop не запускаются.'''
        else:
            title = '# 04 · WOMD open-loop V6: hybrid Qwen14B / CV / CTRV'
            intro = '''**V6 not executed.** Первые 30 ID закреплённого seed-67 dev manifest одинаковы для всех методов.
Qwen2.5-14B-Instruct frozen NF4 и весь V4 scene input сохранены. LLM выдаёт только
`speed_mps` и `curvature_1pm`; детерминированный CTRV-генератор строит общие 50 XY на 0.1..5.0 s.
Направление берётся из текущей скорости, а при её нуле — из текущего heading. Частичный ответ
остаётся invalid; retries/repair/fallback/CV fallback отсутствуют.

ADE/FDE/L2, invalid rate, coverage, latency и парные сравнения. Генератор математически совпадает
с CTRV, если LLM вернёт текущую скорость и угловую скорость, делённую на скорость; это сравнение
проверено локально, но не подменяет реальный LLM-результат. Dev gate: 30/30 valid и ADE/FDE
не выше 1.25× CTRV. Holdout/closed-loop не запускаются.'''
        add('markdown', f'''
{title}

{intro}
Лимиты прежние: input8192, output2048, soft time240s. Только GPU T4 ×2 + Internet.
Сырые WOMD и веса (~29.5 GB до quantization) находятся в /tmp; outputs — приватные
производные результаты.
''')
    else:
        add('markdown', '''
# 04 · WOMD open-loop V5: compact Qwen14B / CV / CTRV

**V5 not executed.** Первые 30 ID закреплённого dev manifest одинаковы для всех методов.
Qwen2.5-14B-Instruct frozen NF4 и весь V4 scene input сохранены. Меняется только выход:
десять плоских XY support pairs на 0.5..5.0 s вместо 50 объектов t/x/y. Полный ответ
заранее зафиксированным linear decoder преобразуется в общие 50 точек на 0.1..5.0 s.
Частичный ответ не интерполируется и остаётся invalid; retries/repair/fallback отсутствуют.

ADE/FDE/L2, invalid rate, coverage, latency и парные сравнения. Пять/десять support points
дополнительно оцениваются только по representation loss на dev Target до загрузки весов;
это не вход LLM. Выбранные десять точек после LLM-результатов не меняются.
Dev gate: 30/30 valid и ADE/FDE не выше 1.25× CTRV. Holdout/closed-loop не запускаются.
Лимиты прежние: input8192, output2048, soft time240s. Только GPU T4 ×2 + Internet.
Сырые WOMD и веса (~29.5 GB до quantization) находятся в /tmp; outputs — приватные
производные результаты. Длительность компактного варианта до запуска не гарантируется.
''')
    add('code', '''
import subprocess
import sys
import importlib.metadata as bootstrap_metadata

# Resolve external hosts before spending minutes retrying pip in an offline session.
dns_probe = "import socket; [socket.getaddrinfo(h, 443) for h in ('pypi.org', 'files.pythonhosted.org', 'huggingface.co', 'storage.googleapis.com')]"
try:
    network_check = subprocess.run([sys.executable, '-c', dns_probe],
                                   capture_output=True, timeout=15)
except subprocess.TimeoutExpired:
    raise RuntimeError('DNS/Internet check timed out. Enable Internet in Kaggle Session options and start a fresh session.') from None
if network_check.returncode != 0:
    raise RuntimeError('DNS/Internet is unavailable. Enable Internet in Kaggle Session options and start a fresh session; this is not a missing package version.')
print('DNS preflight passed', flush=True)
PACKAGE_PINS = {'google-cloud-storage': '3.17.1', 'google-crc32c': '1.9.0',
                'transformers': '4.57.1', 'accelerate': '1.11.0',
                'bitsandbytes': '0.48.2', 'huggingface-hub': '0.36.0',
                'lm-format-enforcer': '0.11.3', 'pydantic': '2.12.3'}
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                '--disable-pip-version-check', '--retries', '1', '--timeout', '20',
                *[f'{name}=={version}' for name, version in PACKAGE_PINS.items()]],
               check=True, timeout=1200)
for package_name, package_version in PACKAGE_PINS.items():
    assert bootstrap_metadata.version(package_name) == package_version, package_name
print('Pinned package installation verified', flush=True)
''')
    add('code', '''
import os
os.environ['HF_HOME'] = '/tmp/womd_hf_cache'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import base64
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import math
from pathlib import Path
import platform
import re
import shutil
import statistics
import tempfile
import time
import unittest
import zlib
import google_crc32c
from google.cloud import storage
import tensorflow as tf
# TensorFlow reads records on CPU; do not reserve GPU memory needed by the LM.
tf.config.set_visible_devices([], 'GPU')
import torch
assert torch.cuda.is_available(), 'Select a Kaggle GPU runtime with CUDA PyTorch before continuing'
gpu_devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print('Allocated CUDA devices:', gpu_devices, flush=True)
assert len(gpu_devices) == 2 and all('T4' in name for name in gpu_devices), 'This experiment requires exactly two Tesla T4 GPUs'
OUT = Path('/kaggle/working/zero_shot_outputs')
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(17)
torch.cuda.manual_seed_all(17)
print('Python', platform.python_version(), '; torch', torch.__version__, '; CUDA', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(0))
''')
    add('code', 'EXPERIMENT = json.loads(' + repr(json.dumps(experiment, ensure_ascii=False)) + ')\n'
        + 'EVALUATION = json.loads(' + repr(json.dumps(evaluation, ensure_ascii=False)) + ')\n'
        + 'SOURCE_INFO = json.loads(' + repr(json.dumps(sources)) + ')\n'
        + 'CODE_SHA256 = ' + repr(hashes) + '\n'
        + 'DEV_PAYLOAD = zlib.decompress(base64.b64decode(' + repr(base64.b64encode(zlib.compress(dev_payload)).decode()) + '))\n')
    for path in modules:
        source = '\n'.join(line for line in (ROOT / path).read_text().splitlines()
                           if not line.startswith('from src.')) + '\n'
        add('code', source, hidden=True)
    add('markdown', '''
## Проверки и общий набор сценариев

Фиксируем весь dev manifest по SHA256, затем берём его первые 30 ID без отбора по
ошибкам/движению/валидности future. Сначала автономные тесты границы future, parser,
общих attempts и точных record ID. Неудачные ответы LM остаются в invalid rate.
Ошибка чтения/построения данных останавливает запуск целиком, без сокращения выборки.
''')
    old_tests = (ROOT / 'tests/test_womd_dataset.py').read_text()
    fixture = old_tests[old_tests.index('def example_features'):old_tests.index('class ObservationTests')]
    tests = (ROOT / 'tests/test_zero_shot.py').read_text()
    suite = tests[tests.index('class ZeroShotTests'):tests.index('class ZeroShotNotebookTests')]
    named_tests = (ROOT / 'tests/test_named_axis_diagnostic.py').read_text()
    named_tests = named_tests[named_tests.index('class NamedAxisTests'):]
    real_tests = (ROOT / 'tests/test_named_zero_shot.py').read_text()
    real_tests = real_tests[real_tests.index('class NamedWomdTests'):]
    if hybrid:
        variant_tests = (ROOT / 'tests/test_hybrid_zero_shot.py').read_text()
        variant_tests = variant_tests[variant_tests.index('class HybridAxisTests'):]
        budget_suite = (',\n                            unittest.defaultTestLoader.loadTestsFromTestCase(HybridBudgetTests)'
                        if experiment['experiment_id'] in {'emma_inspired_zero_shot_v7', 'emma_inspired_zero_shot_v8'} else '')
        suite_classes = ('unittest.defaultTestLoader.loadTestsFromTestCase(HybridAxisTests),\n'
                         '                            unittest.defaultTestLoader.loadTestsFromTestCase(HybridWomdTests)'
                         + budget_suite)
        if profile:
            extra = (ROOT / 'tests/test_profile_zero_shot.py').read_text()
            variant_tests += '\n' + extra[extra.index('class ProfileAxisTests'):]
            suite_classes += (',\n                            unittest.defaultTestLoader.loadTestsFromTestCase(ProfileAxisTests)')
    else:
        coarse_tests = (ROOT / 'tests/test_coarse_zero_shot.py').read_text()
        variant_tests = (coarse_tests[coarse_tests.index('def support_coordinates'):])
        suite_classes = ('unittest.defaultTestLoader.loadTestsFromTestCase(CoarseAxisTests),\n'
                         '                            unittest.defaultTestLoader.loadTestsFromTestCase(CoarseWomdTests)')
    add('code', fixture + '\n' + suite + '\n' + named_tests + '\n' + real_tests + '\n'
        + variant_tests + '''
suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(ZeroShotTests),
                            unittest.defaultTestLoader.loadTestsFromTestCase(StructuredOutputTests),
                            unittest.defaultTestLoader.loadTestsFromTestCase(NamedAxisTests),
                            unittest.defaultTestLoader.loadTestsFromTestCase(NamedWomdTests),
                            ''' + suite_classes + '''])
checked = unittest.TextTestRunner(verbosity=2).run(suite)
assert checked.wasSuccessful()
assert not checked.skipped, 'Schema checks must execute in Kaggle, not be skipped'
assert checked.testsRun == EXPERIMENT['expected_synthetic_tests']
assert EXPERIMENT['evaluation_role'] == 'dev' and not EXPERIMENT['holdout_access']
ALL_DEV = read_evaluation_manifest(DEV_PAYLOAD, EVALUATION['roles']['dev'])
SELECTED = ALL_DEV[:EXPERIMENT['smoke_scenarios']]
assert len(SELECTED) == EXPERIMENT['smoke_scenarios'] == 30
EXPECTED_KEYS = [r.scenario_key for r in SELECTED]
assert set(EXPERIMENT['methods']) == set(EVALUATION['methods'])
print('Selected common dev scenarios:', len(SELECTED))
''', hidden=True)
    add('markdown', '''
## Доступ к WOMD

Авторизованный Storage SDK: metadata должны совпасть с уже проверенными generation,
размером и CRC32C. Затем 1 KB probe. Локальный шард проверяется полностью и удаляется
после чтения. Авторизация SDK не заменяется установкой библиотек.
''')
    previous = json.loads((ROOT / 'notebooks/01_dataset_api.ipynb').read_text())
    auth = next(''.join(c['source']) for c in previous['cells']
                if 'from kaggle_secrets import UserSecretsClient' in ''.join(c['source']))
    add('code', auth[:auth.index('source_info = {}')] + '''
for src in SOURCE_INFO:
    metadata_blob = storage_client.bucket(src['bucket']).get_blob(src['object'], generation=int(src['generation']))
    assert metadata_blob is not None
    assert (int(metadata_blob.size), str(metadata_blob.generation), metadata_blob.crc32c) == (src['bytes'], src['generation'], src['crc32c'])
    blob = storage_client.bucket(src['bucket']).blob(src['object'], generation=int(src['generation']))
    assert len(blob.download_as_bytes(start=0, end=1023)) == 1024
print('Pinned sources and 1 KB probe OK')
''')
    add('code', '''
def file_crc32c(path: Path) -> str:
    checksum = google_crc32c.Checksum()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            checksum.update(chunk)
    return base64.b64encode(checksum.digest()).decode('ascii')

# A bounded development sample can be materialized before loading the LM.
# All data checks finish first; a bad source/target aborts every method together.
samples_by_key = {}
input_audits = []

def audited_records(records, selected_source):
    selected_indices = {r.record_index for r in selected_source}
    for index, raw in enumerate(records):
        if index in selected_indices:
            try:
                observation, _ = build_observation(raw)
            except ValueError as error:
                raise ValueError(f"Selected dev record_index {index}: {error}") from error
            report = audit_ego_input(raw, observation, SceneTextConfig(**EXPERIMENT['scene']))
            report['scenario_key'] = hashlib.sha256(raw['scenario/id'][0]).hexdigest()
            input_audits.append(report)
        yield raw

for src in SOURCE_INFO:
    selected_source = [r for r in SELECTED if r.source_object == src['object']]
    if not selected_source:
        continue
    with tempfile.TemporaryDirectory(prefix='womd_zero_shot_', dir='/tmp') as directory:
        assert shutil.disk_usage(directory).free > src['bytes'] + 512 * 1024**2
        path = Path(directory) / 'source.tfrecord'
        blob = storage_client.bucket(src['bucket']).blob(src['object'], generation=int(src['generation']))
        blob.download_to_filename(str(path), checksum='crc32c')
        assert path.stat().st_size == src['bytes'] and file_crc32c(path) == src['crc32c']
        raw_records = iter_tfrecord_features(str(path), max(r.record_index for r in selected_source) + 1)
        for sample in samples_from_selected_records(audited_records(raw_records, selected_source), selected_source, src['object'], src['generation'], 'dev'):
            assert sample.context.scenario_key not in samples_by_key
            samples_by_key[sample.context.scenario_key] = sample
        raw_records.close()
assert set(samples_by_key) == set(EXPECTED_KEYS)
SAMPLES = [samples_by_key[key] for key in EXPECTED_KEYS]
assert {r['scenario_key'] for r in input_audits} == set(EXPECTED_KEYS)
(OUT / 'input_audit.json').write_text(json.dumps(input_audits, indent=2))
print('Input audit:', json.dumps(input_audits), flush=True)
print('Exact scenario IDs loaded; shared Observation/Target ready for all methods')
''')
    if not hybrid:
        add('code', '''
# Measure only the representational cost of a complete support grid. No Target enters a prompt.
representation = {'selected_support_points': EXPERIMENT['representation_diagnostics']['selected_support_points'],
                  'results': {}}
assert representation['selected_support_points'] == 10
for support_points in EXPERIMENT['representation_diagnostics']['candidate_support_points']:
    stride = 50 // support_points
    per_scenario = []
    for sample in SAMPLES:
        assert all(sample.target.valid), 'Representation diagnostic expects the verified full dev target'
        anchors = [sample.target.waypoints[index]
                   for index in range(stride - 1, 50, stride)]
        coordinates = [value for point in anchors for value in point]
        decoded = interpolate_support_points(coordinates, support_points=support_points)
        prediction = Prediction(decoded, (True,) * 50, ProtocolConfig().target_times_s)
        scores = score_prediction(prediction, sample.target)
        per_scenario.append({'scenario_key': sample.context.scenario_key,
                             'ade_m': scores['ade_m'], 'fde_5s_m': scores['fde_5s_m']})
    representation['results'][str(support_points)] = {
        'support_dt_s': 5.0 / support_points,
        'mean_ade_m': statistics.mean(row['ade_m'] for row in per_scenario),
        'mean_fde_5s_m': statistics.mean(row['fde_5s_m'] for row in per_scenario),
        'max_ade_m': max(row['ade_m'] for row in per_scenario),
        'max_fde_5s_m': max(row['fde_5s_m'] for row in per_scenario),
        'scenario_count': len(per_scenario)}
(OUT / 'representation_diagnostics.json').write_text(json.dumps(representation, indent=2))
print('Target-only representation diagnostics (never planner input):', json.dumps(representation), flush=True)
''')
    add('code', '''
from transformers import AutoTokenizer
audit_tokenizer = AutoTokenizer.from_pretrained(EXPERIMENT['model']['model_id'],
    revision=EXPERIMENT['model']['revision'], trust_remote_code=False)
numeric_replay = check_numeric_tokenizer(audit_tokenizer)
if EXPERIMENT['experiment_id'] == 'emma_inspired_zero_shot_v8':
    profile_replay = check_profile_tokenizer(audit_tokenizer)
    assert max(profile_replay['output_token_counts'].values()) < EXPERIMENT['model']['max_new_tokens']
    (OUT / 'profile_replay.json').write_text(json.dumps(profile_replay, indent=2))
    print('Profile tokenizer replay:', json.dumps(profile_replay), flush=True)
elif EXPERIMENT['experiment_id'] in {'emma_inspired_zero_shot_v6', 'emma_inspired_zero_shot_v7'}:
    hybrid_replay = check_hybrid_tokenizer(audit_tokenizer)
    assert max(hybrid_replay['output_token_counts'].values()) < EXPERIMENT['model']['max_new_tokens']
    (OUT / 'hybrid_replay.json').write_text(json.dumps(hybrid_replay, indent=2))
    print('Hybrid tokenizer replay:', json.dumps(hybrid_replay), flush=True)
else:
    coarse_replay = check_coarse_tokenizer(audit_tokenizer)
    assert max(coarse_replay['output_token_counts'].values()) < EXPERIMENT['model']['max_new_tokens']
    (OUT / 'coarse_replay.json').write_text(json.dumps(coarse_replay, indent=2))
    print('Compact tokenizer replay:', json.dumps(coarse_replay), flush=True)
(OUT / 'numeric_replay.json').write_text(json.dumps(numeric_replay, indent=2))
print('Numeric tokenizer replay:', json.dumps(numeric_replay), flush=True)
del audit_tokenizer
''')
    add('markdown', '''
## Замороженная модель и первые прогнозы

Qwen2.5 не является EMMA и не обучена нами на вождении. Берём фиксированную revision;
готовый LMFE RegexParser фиксирует полный выходной контракт, Pydantic проверяет все значения.
Только затем заранее объявленный deterministic decoder создаёт общие 50 точек; это не ремонт частичного ответа.
Веса NF4 approximate/frozen, greedy decoding, один ответ на сценарий. Никаких retries,
исправления JSON или CV fallback. Переполнение prompt — invalid output без усечения.
`max_time` — мягкий лимит генерации, не жёсткий deadline. Реальные версии GPU/CUDA/пакетов,
память, токены, latency и failure reasons сохраняются после запуска.
''')
    add('code', '''
assert shutil.disk_usage('/tmp').free > 32 * 1024**3, 'Need at least 32 GiB for model download/cache'
model_load_start = time.perf_counter()
planner_class = (ProfileTextPlanner
                 if EXPERIMENT['experiment_id'] == 'emma_inspired_zero_shot_v8'
                 else BudgetedHybridTextPlanner if EXPERIMENT['experiment_id'] == 'emma_inspired_zero_shot_v7'
                 else HybridTextPlanner if EXPERIMENT['experiment_id'] == 'emma_inspired_zero_shot_v6'
                 else CoarseTextPlanner)
lm = planner_class(GenerationConfig(**EXPERIMENT['model']), SceneTextConfig(**EXPERIMENT['scene']))
model_load_s = time.perf_counter() - model_load_start
assert not lm.model.training and not any(p.requires_grad for p in lm.model.parameters())
lm.warmup()
for sample in SAMPLES:
    predict_cv(sample.observation)
    predict_ctrv(sample.observation)
planners = {'cv': predict_cv, 'ctrv': predict_ctrv, 'emma_inspired_zero_shot': lm}
# Include model memory in recorded peak.
rows, responses, predictions = [], [], []
for sample in SAMPLES:
    for method in EXPERIMENT['methods']:
        try:
            row, prediction = evaluate_once(sample, method, planners[method])
        except RuntimeError:
            if method == 'emma_inspired_zero_shot':
                print('LM failure diagnostics:', {k: lm.last_metadata.get(k) for k in
                      ['prompt_tokens', 'prefill_chunk_size', 'neighbors_kept', 'map_points_kept']}, flush=True)
            raise
        rows.append(row)
        predictions.append({'scenario_key': sample.context.scenario_key, 'model_id': method,
                            'status': prediction.status, 'waypoints': prediction.waypoints})
        if method == 'emma_inspired_zero_shot':
            responses.append({'scenario_key': sample.context.scenario_key, **lm.last_metadata})
        # Persist each attempt immediately; incomplete runs never publish aggregates.
        with (OUT / 'attempts_checkpoint.jsonl').open('a') as checkpoint:
            checkpoint.write(json.dumps({'row': row, 'prediction': predictions[-1],
                                        'response': lm.last_metadata if method == 'emma_inspired_zero_shot' else None}) + '\\n')
        print(method, sample.context.scenario_key[:12], prediction.status, 'ADE:', row['ade_m'], flush=True)
assert_common_attempts(rows, EXPECTED_KEYS, EXPERIMENT['methods'])
summary = summarize_rows(rows)
paired = paired_method_rows(rows, EXPECTED_KEYS, EXPERIMENT['methods'])
by_method = {row['model_id']: row for row in summary}
ctrv_summary = by_method['ctrv']
lm_summary = by_method['emma_inspired_zero_shot']
ade_ratio = (lm_summary['ade_m'] / ctrv_summary['ade_m']
             if lm_summary['ade_m'] is not None and ctrv_summary['ade_m'] else None)
fde_ratio = (lm_summary['fde_5s_m'] / ctrv_summary['fde_5s_m']
             if lm_summary['fde_5s_m'] is not None and ctrv_summary['fde_5s_m'] else None)
gate = EXPERIMENT['acceptance_gate']
validity_passed = (lm_summary['invalid_predictions'] == 0
                   and lm_summary['attempted_scenarios'] == gate['required_valid_predictions']
                   and all(response['failure_reason'] is None for response in responses))
acceptance = {
    'scope': gate['scope'], 'validity_passed': validity_passed,
    'valid_predictions': lm_summary['attempted_scenarios'] - lm_summary['invalid_predictions'],
    'required_valid_predictions': gate['required_valid_predictions'],
    'ade_ratio_to_ctrv': ade_ratio, 'fde_5s_ratio_to_ctrv': fde_ratio,
    'ade_max_ratio': gate['ade_max_ratio_to_ctrv'],
    'fde_5s_max_ratio': gate['fde_5s_max_ratio_to_ctrv'],
    'ade_passed': ade_ratio is not None and ade_ratio <= gate['ade_max_ratio_to_ctrv'],
    'fde_5s_passed': fde_ratio is not None and fde_ratio <= gate['fde_5s_max_ratio_to_ctrv']}
acceptance['passed'] = validity_passed and acceptance['ade_passed'] and acceptance['fde_5s_passed']
print(json.dumps(summary, indent=2))
print('Preregistered dev acceptance:', json.dumps(acceptance), flush=True)
''')
    add('markdown', '''
## Сохранение и границы вывода

90 общих попыток на 30 dev-сценариях. Это ограниченная оценка, не финальный benchmark.
Меньшая ADE среди валидных ответов не означает преимущество при большом invalid rate.
Таймер одного planner call включает сериализацию/tokenization/generation/decode,
не включает IO/загрузку модели/метрики; время прежнего CPU benchmark устроено иначе.
Holdout и closed-loop на этом smoke-этапе не запускаются. Prompt и протокол можно
дорабатывать на dev, каждую ревизию фиксировать до окончательного сравнения.
''')
    add('code', '''
import csv

def write_csv(name: str, values: list[dict]) -> None:
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)

write_csv('scenario_metrics.csv', rows)
write_csv('aggregate_metrics.csv', summary)
write_csv('paired_metrics.csv', paired)
for name, records in [('responses.jsonl', responses), ('predictions.jsonl', predictions)]:
    (OUT / name).write_text('\\n'.join(json.dumps(r, allow_nan=False) for r in records) + '\\n')
(OUT / 'experiment_config.json').write_text(json.dumps(EXPERIMENT, ensure_ascii=False, indent=2))
(OUT / 'evaluation_protocol.json').write_text(json.dumps(EVALUATION, ensure_ascii=False, indent=2))
(OUT / 'acceptance.json').write_text(json.dumps(acceptance, indent=2))
(OUT / 'dev_manifest.jsonl').write_bytes(DEV_PAYLOAD)
manifest = {
    'experiment_id': EXPERIMENT['experiment_id'], 'utc': datetime.now(timezone.utc).isoformat(),
    'mode': 'bounded_dev_open_loop', 'attempted_scenarios_per_method': len(SAMPLES),
    'ordered_scenario_keys': EXPECTED_KEYS, 'model': EXPERIMENT['model'],
    'config_sha256': hashlib.sha256(json.dumps(EXPERIMENT, sort_keys=True).encode()).hexdigest(),
    'code_sha256': CODE_SHA256, 'sources': SOURCE_INFO,
    'synthetic_tests': {'run': checked.testsRun, 'passed': checked.wasSuccessful()},
    'model_load_s': model_load_s, 'python': platform.python_version(), 'torch': torch.__version__,
    'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
    'gpu_devices': gpu_devices, 'gpu_device_count': len(gpu_devices),
    'gpu_total_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
    'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
    'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
    'versions': {name: metadata.version(name) for name in
                 ['tensorflow', 'transformers', 'accelerate', 'bitsandbytes', 'huggingface-hub', 'google-cloud-storage', 'google-crc32c', 'lm-format-enforcer', 'pydantic']},
    'training_performed': False, 'holdout_accessed': False, 'closed_loop_performed': False,
    'scope': 'first30 common dev open-loop; not full dev or final holdout',
}
(OUT / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print('Dev evaluation complete; training=False; holdout=False; closed_loop=False')
''')
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
          'language_info': {'name': 'python'}, 'kaggle': {'accelerator': 'gpu', 'isInternetEnabled': True,
          'language': 'python', 'sourceType': 'notebook'}}, 'nbformat': 4, 'nbformat_minor': 5}
    (ROOT / 'notebooks/04_emma_zero_shot.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    build_notebook(sys.argv[1] if len(sys.argv) > 1 else 'zero_shot_v6.json')
