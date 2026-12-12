"""Build a standalone synthetic test using the pinned V3 inference components."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('src/data/womd_dataset.py', 'src/models/zero_shot.py',
           'src/models/trajectory_output.py', 'src/models/hf_zero_shot.py',
           'src/evaluation/axis_diagnostic.py')


def build_notebook(config_name: str = 'axis_compact14b_v1.json') -> None:
    """Embed only synthetic inputs; no WOMD records, auth or holdout access."""
    config = json.loads((ROOT / 'configs' / config_name).read_text())
    compact = config['experiment_id'] == 'axis_compact14b_v1'
    hybrid = config['experiment_id'] == 'axis_hybrid14b_v1'
    profile = config['experiment_id'] == 'axis_profile14b_v1'
    named_input = compact or hybrid or profile or config['experiment_id'] in {'axis_named_input_v1', 'axis_qwen14b_v1'}
    named = config['experiment_id'] in {'axis_named_v1', 'axis_named_input_v1', 'axis_qwen14b_v1'}
    modules = MODULES + (('src/evaluation/named_axis_diagnostic.py',)
                         if named or compact or hybrid else ())
    if hybrid:
        modules += ('src/models/kinematic.py',)
    if named_input:
        modules += ('src/evaluation/named_input_diagnostic.py',)
    if compact:
        modules += ('src/models/named_zero_shot.py', 'src/models/coarse_zero_shot.py',
                    'src/evaluation/coarse_axis_diagnostic.py')
    if hybrid:
        modules += ('src/models/named_zero_shot.py', 'src/models/hybrid_zero_shot.py',
                    'src/evaluation/hybrid_axis_diagnostic.py')
    if profile:
        modules += ('src/models/named_zero_shot.py', 'src/models/hybrid_zero_shot.py',
                    'src/models/profile_zero_shot.py', 'src/evaluation/named_axis_diagnostic.py',
                    'src/evaluation/hybrid_axis_diagnostic.py',
                    'src/evaluation/profile_axis_diagnostic.py')
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in modules}
    cells = []

    def add(kind: str, source: str) -> None:
        cell = {'cell_type': kind, 'id': f'axis-{len(cells):02d}', 'metadata': {},
                'source': source.strip('\n').splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''
# 05 · Проверка осей Qwen на искусственных данных

**Not executed.** Шесть заранее заданных случаев: остановка, движение вперёд 5/15 m/s,
по +Y/−Y 5 m/s, диагональ (3,4) m/s. Только точная история ego за 1 s; карта/соседи/lights пусты.
В каждом тесте явно задано продолжение постоянной скорости. Это математическая диагностика,
не WOMD benchmark и не реалистичный боковой манёвр автомобиля.
Используется готовая Qwen с замороженными весами; параметры выбранного варианта
закреплены в EXPERIMENT. К system prompt добавлена одинаковая инструкция синтетического теста. Правильная будущая траектория
модели не показывается. Никакого обучения, tools-планировщика или ремонта ответов.
Только T4 ×2 + Internet. WOMD и Google Cloud credentials этому notebook не нужны.
''')
    if profile:
        add('markdown', '''
## Профиль скорости/кривизны K=5 — абляция K=1 → K=5

Модель/revision/NF4, именной вход и budgets сохранены. Вместо одной постоянной пары LLM выдаёт
пять пар на фиксированные моменты 1..5 s: плоский JSON-массив из десяти чисел. Строгий parser
проверяет все десять чисел, затем детерминированный кусочно-постоянный CTRV-интегратор строит
50 XY с непрерывным heading. Шесть случаев: два постоянных и четыре с меняющейся динамикой.
Требуется 6/6 valid, 6/6 ADE<=0.25 m и невырожденность профиля на четырёх меняющихся случаях.
Неполный ответ не ремонтируется; CV/CTRV fallback отсутствует. Реальный WOMD не запускать
до прохождения synthetic gate.

Статус: version23 выполнен и упал на gate (6/6 valid, в допуске 2/6, невырожденных 0/4) из-за
ошибки протокола — старая constant-velocity инструкция применялась и к меняющимся случаям
(отчёт `results/axis_profile14b_v23_validation.md`). Протокол исправлен на семантический
промпт; version27 с исправлением отменена и не перезапускалась.
''')
    elif hybrid:
        add('markdown', '''
## Гибрид Qwen14B + детерминированный генератор — одна новая ревизия

Модель/revision/NF4, именной вход и budgets сохранены. Вместо координат LLM выдаёт только
`speed_mps` и `curvature_1pm`, постоянные на пять секунд. Строгий parser проверяет оба числа;
затем детерминированный CTRV-интегратор использует текущее направление скорости и создаёт
50 XY на общей сетке. При нулевой текущей скорости используется heading корпуса.
Неполный ответ не ремонтируется; CV/CTRV fallback отсутствует. Это synthetic gate,
не доказательство качества WOMD planning. Реальный запуск разрешён только при 6/6 valid
и 6/6 ADE≤0.25 m.
''')
    elif compact:
        add('markdown', '''
## Компактный выход Qwen14B — одна новая ревизия

Модель/revision/NF4, именной вход, system/calibration instruction и все budgets сохранены.
Вместо 50 объектов t/x/y модель выдаёт десять плоских XY support pairs на 0.5..5.0 s.
Полный массив из 20 чисел проверяется Pydantic и только затем фиксированным linear decoder
превращается в 50 точек. Scorer по-прежнему проверяет все 50 времён и допуск ADE≤0.25 m.
Неполный ответ не интерполируется. Это synthetic gate, не доказательство WOMD planning.
''')
    elif config['experiment_id'] == 'axis_qwen14b_v1':
        add('markdown', '''
## Смена модели: Qwen2.5-7B → Qwen2.5-14B-Instruct

Меняется только checkpoint/tokenizer. Последние именованные вход и выход t/x/y,
system/calibration instruction, шесть случаев, NF4/greedy/budgets сохранены.
Revision14B: cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8, Apache-2.0, без gated-доступа.
Веса до квантизации около29.5GB; модель в NF4 загружается на GPU0, как baseline.
Ожидаемую память надо подтвердить реальной загрузкой. Перед весами проверяется диск,
после запуска сохраняются фактическая GPU-память, время и все исходные ответы.
max_new_tokens=2048, max_time=180s прежние; незавершённые ответы остаются invalid.
''')
    elif named_input:
        add('markdown', '''
## Более понятный вход — одна новая проверка

История ego состоит из 11 именованных записей: t/x/y/z/vx/vy/body_yaw/velocity_yaw/length/width/height.
Все значения и их округление сохранены; названия находятся непосредственно рядом с числами.
System prompt и повтор текущей скорости прежние. Выход t/x/y, ограничитель, Qwen/NF4,
шесть случаев и все budgets совпадают с предыдущим named-output опытом (Kaggle V5).
max_new_tokens=2048, max_time=180 s. Это изменение только представления ego-history.
Тесты проверяют обратное восстановление всех исходных чисел и неизменность инструкции.
''')
    elif named:
        add('markdown', '''
## Именованный выход — одна новая ревизия

Вместо 100 чисел модель выдаёт 50 объектов с t/x/y. Время и порядок полей фиксирует
штатный LMFE RegexParser; Pydantic проверяет длину, конечные числа и временную сетку.
Это готовый ограничитель, не собственный decoder. Координаты не вычисляются за модель.
Из-за длины формата max_new_tokens=2048 вместо 1024; max_time=180 s и остальные настройки прежние.
Сначала проверяется схема и реальный tokenizer replay без загрузки весов.
''')
    previous = json.loads((ROOT / 'notebooks/04_emma_zero_shot.ipynb').read_text())
    bootstrap = ''.join(previous['cells'][1]['source'])
    bootstrap = bootstrap.replace(
        "PACKAGE_PINS = {'google-cloud-storage': '3.17.1', 'google-crc32c': '1.9.0',\n                'transformers':",
        "PACKAGE_PINS = {'transformers':")
    bootstrap = bootstrap.replace(
        "('pypi.org', 'files.pythonhosted.org', 'huggingface.co', 'storage.googleapis.com')",
        "('pypi.org', 'files.pythonhosted.org', 'huggingface.co')")
    add('code', bootstrap)
    add('code', '''
import os
os.environ['HF_HOME'] = '/tmp/womd_hf_cache'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import json, math, hashlib, time, platform, unittest, shutil
from pathlib import Path
from dataclasses import dataclass
import importlib.metadata as metadata
import torch
assert torch.cuda.is_available()
gpu_devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print('Allocated CUDA devices:', gpu_devices, flush=True)
assert len(gpu_devices) == 2 and all('T4' in name for name in gpu_devices)
torch.manual_seed(17)
torch.cuda.manual_seed_all(17)
OUT = Path('/kaggle/working/axis_diagnostic')
OUT.mkdir(parents=True, exist_ok=True)
''')
    add('code', 'EXPERIMENT = ' + repr(config) + '\nCODE_SHA256 = ' + repr(hashes))
    for path in modules:
        add('code', '\n'.join(line for line in (ROOT / path).read_text().splitlines()
                              if not line.startswith('from src.')))
    tests = (ROOT / 'tests/test_axis_diagnostic.py').read_text()
    test_source = tests[tests.index('class AxisDiagnosticTests'):]
    if named or compact:
        extra = (ROOT / 'tests/test_named_axis_diagnostic.py').read_text()
        test_source += '\n' + extra[extra.index('class NamedAxisTests'):]
    if named_input:
        extra = (ROOT / 'tests/test_named_input_diagnostic.py').read_text()
        test_source += '\n' + extra[extra.index('class NamedInputTests'):]
    if compact:
        extra = (ROOT / 'tests/test_coarse_zero_shot.py').read_text()
        test_source += '\n' + extra[extra.index('def support_coordinates'):extra.index('class CoarseWomdTests')]
    if hybrid:
        extra = (ROOT / 'tests/test_hybrid_zero_shot.py').read_text()
        test_source += '\n' + extra[extra.index('class HybridAxisTests'):extra.index('class HybridWomdTests')]
    if profile:
        extra = (ROOT / 'tests/test_profile_zero_shot.py').read_text()
        test_source += '\n' + extra[extra.index('class ProfileAxisTests'):]
    suites = '[unittest.defaultTestLoader.loadTestsFromTestCase(AxisDiagnosticTests)'
    if named or compact:
        suites += ', unittest.defaultTestLoader.loadTestsFromTestCase(NamedAxisTests)'
    if named_input:
        suites += ', unittest.defaultTestLoader.loadTestsFromTestCase(NamedInputTests)'
    if compact:
        suites += ', unittest.defaultTestLoader.loadTestsFromTestCase(CoarseAxisTests)'
    if hybrid:
        suites += ', unittest.defaultTestLoader.loadTestsFromTestCase(HybridAxisTests)'
    if profile:
        suites += ', unittest.defaultTestLoader.loadTestsFromTestCase(ProfileAxisTests)'
    add('code', test_source + '\nsuite = unittest.TestSuite(' + suites + '])\n' + '''
checked = unittest.TextTestRunner(verbosity=2).run(suite)
assert checked.wasSuccessful() and not checked.skipped and checked.testsRun == EXPERIMENT.get('synthetic_tests', 5)
if EXPERIMENT['experiment_id'] == 'axis_profile14b_v1':
    assert len(EXPERIMENT['cases']) == 6
    assert all(len(case) == 5 and len(case[3]) == 5 and len(case[4]) == 5
               for case in EXPERIMENT['cases'])
else:
    assert list(AXIS_CASES) == [tuple(case) for case in EXPERIMENT['cases']]
print('Synthetic inputs/scorer checks passed', flush=True)
''')
    if profile:
        add('code', '''
from transformers import AutoTokenizer
tokenizer_check = AutoTokenizer.from_pretrained(EXPERIMENT['model']['model_id'],
    revision=EXPERIMENT['model']['revision'], trust_remote_code=False)
profile_replay = check_profile_tokenizer(tokenizer_check)
assert max(profile_replay['output_token_counts'].values()) < EXPERIMENT['model']['max_new_tokens']
(OUT / 'profile_replay.json').write_text(json.dumps(profile_replay, indent=2))
print('Profile tokenizer replay:', json.dumps(profile_replay), flush=True)
del tokenizer_check
''')
    elif hybrid:
        add('code', '''
from transformers import AutoTokenizer
tokenizer_check = AutoTokenizer.from_pretrained(EXPERIMENT['model']['model_id'],
    revision=EXPERIMENT['model']['revision'], trust_remote_code=False)
hybrid_replay = check_hybrid_tokenizer(tokenizer_check)
assert max(hybrid_replay['output_token_counts'].values()) < EXPERIMENT['model']['max_new_tokens']
(OUT / 'hybrid_replay.json').write_text(json.dumps(hybrid_replay, indent=2))
print('Hybrid tokenizer replay:', json.dumps(hybrid_replay), flush=True)
del tokenizer_check
''')
    elif compact:
        add('code', '''
from transformers import AutoTokenizer
tokenizer_check = AutoTokenizer.from_pretrained(EXPERIMENT['model']['model_id'],
    revision=EXPERIMENT['model']['revision'], trust_remote_code=False)
coarse_replay = check_coarse_tokenizer(tokenizer_check)
assert max(coarse_replay['output_token_counts'].values()) < EXPERIMENT['model']['max_new_tokens']
(OUT / 'coarse_replay.json').write_text(json.dumps(coarse_replay, indent=2))
print('Compact tokenizer replay:', json.dumps(coarse_replay), flush=True)
del tokenizer_check
''')
    elif named:
        add('code', '''
from transformers import AutoTokenizer
tokenizer_check = AutoTokenizer.from_pretrained(EXPERIMENT['model']['model_id'],
    revision=EXPERIMENT['model']['revision'], trust_remote_code=False)
named_replay = check_named_tokenizer(tokenizer_check)
assert max(named_replay['output_token_counts'].values()) < EXPERIMENT['model']['max_new_tokens']
(OUT / 'named_replay.json').write_text(json.dumps(named_replay, indent=2))
print('Named tokenizer replay:', json.dumps(named_replay), flush=True)
del tokenizer_check
''')
    runner = ('run_profile_axis_case' if profile else 'run_hybrid_axis_case' if hybrid
              else 'run_coarse_axis_case' if compact
              else 'run_named_input_axis_case' if named_input else 'run_named_axis_case' if named else 'run_axis_case')
    add('code', 'RUN_AXIS_CASE = ' + runner)
    add('code', '''
resource_inventory = {'disk_free_bytes': shutil.disk_usage('/tmp').free,
                      'gpu0_free_bytes': torch.cuda.mem_get_info(0)[0],
                      'gpu0_total_bytes': torch.cuda.mem_get_info(0)[1]}
(OUT / 'resources.json').write_text(json.dumps(resource_inventory, indent=2))
print('Resource preflight:', json.dumps(resource_inventory), flush=True)
assert resource_inventory['disk_free_bytes'] >= EXPERIMENT.get('resource_preflight', {}).get('minimum_free_disk_bytes', 0), 'Insufficient disk for the pinned weights'
start = time.perf_counter()
planner_class = (ProfileTextPlanner if EXPERIMENT['experiment_id'] == 'axis_profile14b_v1'
                 else HybridTextPlanner if EXPERIMENT['experiment_id'] == 'axis_hybrid14b_v1'
                 else CoarseTextPlanner if EXPERIMENT['experiment_id'] == 'axis_compact14b_v1'
                 else FrozenTextPlanner)
lm = planner_class(GenerationConfig(**EXPERIMENT['model']), SceneTextConfig(**EXPERIMENT['scene']))
load_s = time.perf_counter() - start
lm.warmup()
torch.cuda.reset_peak_memory_stats()
records = []
if EXPERIMENT['experiment_id'] == 'axis_profile14b_v1':
    for name, vx, vy, speeds, curvatures in EXPERIMENT['cases']:
        record = RUN_AXIS_CASE(lm, name, vx, vy, speeds, curvatures)
        records.append(record)
else:
    for name, vx, vy in AXIS_CASES:
        record = RUN_AXIS_CASE(lm, name, vx, vy)
        records.append(record)
# Synthetic prompts contain no licensed data; retain exact requests and raw outputs.
(OUT / 'responses.jsonl').write_text('\\n'.join(json.dumps(r, allow_nan=False) for r in records) + '\\n')
for record in records:
    print(json.dumps({key: record.get(key) for key in ('case', 'status', 'scores', 'prompt_tokens',
          'generated_tokens', 'generation_elapsed_s')}, allow_nan=False), flush=True)
assert len(records) == 6 and [r['case'] for r in records] == [c[0] for c in EXPERIMENT['cases']]
moving = [r for r in records if r['status'] == 'ok' and (r['vx_mps'] or r['vy_mps'])]
aggregate_transforms = ({name: sum(r['scores']['transform_ade_m'][name] for r in moving) / len(moving)
                         for name in moving[0]['scores']['transform_ade_m']}
                        if moving and 'transform_ade_m' in moving[0]['scores'] else {})
summary = {'attempts': len(records), 'valid': sum(r['status'] == 'ok' for r in records),
           'within_tolerance': sum(r.get('scores', {}).get('within_tolerance', False) for r in records),
           'moving_valid': len(moving), 'moving_transform_mean_ade_m': aggregate_transforms,
           'axis_confusion_cases': [r['case'] for r in records if r.get('scores', {}).get('axis_confusion_evidence')]}
if EXPERIMENT['experiment_id'] == 'axis_profile14b_v1':
    varying = [r for r in records if r['case'] in
               {'brake_to_stop', 'accelerate', 'turn_then_straight', 'lane_change'}]
    summary['non_degenerate_varying'] = sum(
        1 for r in varying if r.get('profile_diagnostics', {}).get('profile_non_degenerate') is True)
    gate = EXPERIMENT['real_womd_gate']
    assert summary['valid'] >= gate['required_valid_cases']
    assert summary['within_tolerance'] >= gate['required_within_tolerance_cases']
    assert summary['non_degenerate_varying'] >= gate['required_non_degenerate_varying_cases']
(OUT / 'responses.jsonl').write_text('\\n'.join(json.dumps(r, allow_nan=False) for r in records) + '\\n')
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
print('AXIS SUMMARY', json.dumps(summary, allow_nan=False), flush=True)
(OUT / 'experiment_config.json').write_text(json.dumps(EXPERIMENT, indent=2))
manifest = {'experiment_id': EXPERIMENT['experiment_id'], 'code_sha256': CODE_SHA256,
            'config_sha256': hashlib.sha256(json.dumps(EXPERIMENT, sort_keys=True).encode()).hexdigest(),
            'gpu_devices': gpu_devices, 'model_load_s': load_s, 'python': platform.python_version(),
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'resource_inventory': resource_inventory,
            'versions': {name: metadata.version(name) for name in PACKAGE_PINS},
            'synthetic_tests': {'run': checked.testsRun, 'passed': checked.wasSuccessful()},
            'training_performed': False, 'womd_accessed': False, 'holdout_accessed': False}
(OUT / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
print('AXIS DIAGNOSTIC COMPLETE', json.dumps(summary), flush=True)
''')
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3',
                'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'},
                'kaggle': {'accelerator': 'gpu', 'isInternetEnabled': True}},
                'nbformat': 4, 'nbformat_minor': 5}
    (ROOT / 'notebooks/05_axis_diagnostic.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    build_notebook(sys.argv[1] if len(sys.argv) > 1 else 'axis_compact14b_v1.json')
