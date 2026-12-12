"""Build a standalone synthetic test using the pinned V3 inference components."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('src/data/womd_dataset.py', 'src/models/zero_shot.py',
           'src/models/trajectory_output.py', 'src/models/hf_zero_shot.py',
           'src/evaluation/axis_diagnostic.py')


def build_notebook() -> None:
    """Embed only synthetic inputs; no WOMD records, auth or holdout access."""
    config = json.loads((ROOT / 'configs/axis_diagnostic_v1.json').read_text())
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in MODULES}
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
Модель/веса/квантизация/JSON Schema/greedy/budgets совпадают с V3; к system prompt
добавлена одинаковая инструкция синтетического теста. Правильная будущая траектория
модели не показывается. Никакого обучения, tools-планировщика или ремонта ответов.
Только T4 ×2 + Internet. WOMD и Google Cloud credentials этому notebook не нужны.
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
import json, math, hashlib, time, platform, unittest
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
    for path in MODULES:
        add('code', '\n'.join(line for line in (ROOT / path).read_text().splitlines()
                              if not line.startswith('from src.')))
    tests = (ROOT / 'tests/test_axis_diagnostic.py').read_text()
    add('code', tests[tests.index('class AxisDiagnosticTests'):] + '''
suite = unittest.defaultTestLoader.loadTestsFromTestCase(AxisDiagnosticTests)
checked = unittest.TextTestRunner(verbosity=2).run(suite)
assert checked.wasSuccessful() and not checked.skipped and checked.testsRun == 5
assert list(AXIS_CASES) == [tuple(case) for case in EXPERIMENT['cases']]
print('Synthetic inputs/scorer checks passed', flush=True)
''')
    add('code', '''
start = time.perf_counter()
lm = FrozenTextPlanner(GenerationConfig(**EXPERIMENT['model']), SceneTextConfig(**EXPERIMENT['scene']))
load_s = time.perf_counter() - start
lm.warmup()
torch.cuda.reset_peak_memory_stats()
records = []
for name, vx, vy in AXIS_CASES:
    record = run_axis_case(lm, name, vx, vy)
    records.append(record)
    # Synthetic prompts contain no licensed data; retain exact requests and raw outputs.
    (OUT / 'responses.jsonl').write_text('\\n'.join(json.dumps(r, allow_nan=False) for r in records) + '\\n')
    print(json.dumps({key: record.get(key) for key in ('case', 'status', 'scores', 'prompt_tokens',
          'generated_tokens', 'generation_elapsed_s')}, allow_nan=False), flush=True)
assert len(records) == 6 and [r['case'] for r in records] == [c[0] for c in AXIS_CASES]
moving = [r for r in records if r['status'] == 'ok' and (r['vx_mps'] or r['vy_mps'])]
aggregate_transforms = ({name: sum(r['scores']['transform_ade_m'][name] for r in moving) / len(moving)
                         for name in moving[0]['scores']['transform_ade_m']} if moving else {})
summary = {'attempts': len(records), 'valid': sum(r['status'] == 'ok' for r in records),
           'within_tolerance': sum(r.get('scores', {}).get('within_tolerance', False) for r in records),
           'moving_valid': len(moving), 'moving_transform_mean_ade_m': aggregate_transforms,
           'axis_confusion_cases': [r['case'] for r in records if r.get('scores', {}).get('axis_confusion_evidence')]}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
(OUT / 'experiment_config.json').write_text(json.dumps(EXPERIMENT, indent=2))
manifest = {'experiment_id': EXPERIMENT['experiment_id'], 'code_sha256': CODE_SHA256,
            'config_sha256': hashlib.sha256(json.dumps(EXPERIMENT, sort_keys=True).encode()).hexdigest(),
            'gpu_devices': gpu_devices, 'model_load_s': load_s, 'python': platform.python_version(),
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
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
    build_notebook()
