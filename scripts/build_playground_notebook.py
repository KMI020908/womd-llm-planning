"""Build the standalone single-scenario input playground for Kaggle."""
import base64
import hashlib
import json
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('src/data/womd_dataset.py', 'src/data/route_paths.py',
           'src/models/zero_shot.py', 'src/models/trajectory_output.py',
           'src/models/kinematic.py', 'src/models/hf_zero_shot.py',
           'src/evaluation/axis_diagnostic.py', 'src/evaluation/named_axis_diagnostic.py',
           'src/evaluation/named_input_diagnostic.py', 'src/models/named_zero_shot.py',
           'src/models/hybrid_zero_shot.py', 'src/models/route_intent.py',
           'src/models/playground_variants.py')


def build_notebook() -> None:
    """Assemble notebooks/06_input_playground.ipynb from current src modules."""
    scene = json.loads((ROOT / 'configs/zero_shot_v7.json').read_text())['scene']
    manifest = json.loads((ROOT / 'results/data_protocol_v4/run_manifest.json').read_text())
    source = [s for s in manifest['sources'] if s['role'] == 'dev']
    dev_rows = [json.loads(line) for line in
                (ROOT / 'results/data_protocol_v4/dev_manifest.jsonl').read_text().splitlines()]
    first30 = sorted(row['record_index'] for row in dev_rows)[:30]
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in MODULES}
    cells = []

    def add(kind: str, source: str, hidden: bool = False) -> None:
        cell = {'cell_type': kind, 'id': f'playground-{len(cells):02d}', 'metadata': {},
                'source': source.strip('\n').splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
            if hidden:
                cell['metadata']['jupyter'] = {'source_hidden': True}
        cells.append(cell)

    add('markdown', '''
# 06 · Песочница входа: один сценарий WOMD, ручные ручки, глазами

**Exploratory — это не версия, не gate и не результат.** Один сценарий dev-шарда,
Qwen3.5-9B GGUF Q4_K_M через Ollama (llama.cpp), greedy, нативный thinking. Выход — 50 пространственных
точек (x,y), никаких констант и детерминированного интегратора. Цель — видеть
весь поток: какой текст читает модель, что она думает и генерирует, какие
точки выходят. Метрик по выборке здесь нет и быть не должно.

Два блока. **Одноразовый** (сверху вниз один раз за сессию): установка, конфиг,
код, авторизация, шард, сканер поворотов, модель. **Итеративный** (помечен ниже):
сценарий → маршрут → INPUT → токены → генерация → разбор → график. Его и
перезапускаешь целиком при смене ручек или record_index — шард и модель уже на
месте, перекачки не будет.

Ручки в ячейке PLAYGROUND: ризонинг (think: true в запросе Ollama),
интент маршрута (oracle-route, динамика очищена), производные движения,
пометка светофора своей полосы, имена вместо кодов, сущности карты вместо
россыпи точек, радиус соседей. История WOMD фиксирована на 1 с (10 шагов).

Только GPU T4 ×2 + Internet. Сырые WOMD и веса живут в /tmp до конца сессии.
Запуск — по явной команде пользователя.
''')
    add('code', '''
import subprocess
import sys
import importlib.metadata as bootstrap_metadata

dns_probe = "import socket; [socket.getaddrinfo(h, 443) for h in ('pypi.org', 'files.pythonhosted.org', 'huggingface.co', 'storage.googleapis.com')]"
try:
    network_check = subprocess.run([sys.executable, '-c', dns_probe], capture_output=True, timeout=15)
except subprocess.TimeoutExpired:
    raise RuntimeError('DNS/Internet check timed out. Enable Internet in Kaggle Session options and start a fresh session.') from None
if network_check.returncode != 0:
    raise RuntimeError('DNS/Internet is unavailable. Enable Internet in Kaggle Session options and start a fresh session.')
print('DNS preflight passed', flush=True)
PACKAGE_PINS = {'google-cloud-storage': '3.17.1', 'google-crc32c': '1.9.0',
                'zstandard': '0.25.0', 'pydantic': '2.12.3'}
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
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
import urllib.request
import zstandard
import google_crc32c
from google.cloud import storage
gpu_devices = [line.strip() for line in subprocess.run(
    ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
    capture_output=True, text=True, check=True).stdout.splitlines() if line.strip()]
print('Allocated CUDA devices:', gpu_devices, flush=True)
assert len(gpu_devices) == 2 and all('T4' in name for name in gpu_devices), 'This playground expects exactly two Tesla T4 GPUs'
OUT = Path('/kaggle/working/playground_outputs')
OUT.mkdir(parents=True, exist_ok=True)
''')
    add('markdown', '''
## Ручки и конфиг

Меняешь здесь; применяются в итеративном блоке внизу. `record_index` — индекс
записи в dev-шарде validation-00001 (первые 30 dev-сценариев протокола seed67
лежат по индексам из списка ниже). Модель одна — Qwen3.5-9B GGUF Q4_K_M
через Ollama (llama.cpp), без torch и HF-загрузки.
''')
    add('code', 'PLAYGROUND = ' + repr({
        'record_index': 264,
        'use_reasoning': True,
        'use_intent': True,
        'use_derived_motion': True,
        'use_light_lane_tag': True,
        'use_decoded_labels': True,
        'use_entities': True,
        'neighbor_radius_m': 50.0,
        'show_route_geometry': True,
    }) + '''
GENERATION = {'model_id': 'hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M',
              'num_ctx': 65536, 'max_new_tokens': 65536, 'max_time_s': 3600.0,  # HTTP timeout
              'prompt_revision': 'motion_v3'}
SCENE = {**''' + repr(scene) + ''', 'neighbor_radius_m': PLAYGROUND['neighbor_radius_m']}
SOURCE_INFO = json.loads(''' + repr(json.dumps(source)) + ''')
DEV_FIRST30_INDICES = ''' + repr(first30) + '''
CODE_SHA256 = ''' + repr(hashes) + '''
print('model:', GENERATION['model_id'])
print('Dev first30 record indices:', DEV_FIRST30_INDICES)
''')
    for path in MODULES:
        source_text = '\n'.join(line for line in (ROOT / path).read_text().splitlines()
                                if not line.startswith('from src.')) + '\n'
        add('code', source_text, hidden=True)
    add('code', '''
# Inline smoke asserts of the new modules (local tests live in the repo).
_raw_paths = {"path_samples/on_route": [0, 1],
              "path_samples/valid": [1, 1, 1, 1, 1, 0],
              "path_samples/xyz": [10, 20, 3, 20, 20, 3, 30, 20, 3,
                                   10, 22, 3, 10, 24, 3, -1, -1, -1],
              "path_samples/id": [101, 101, 102, 55, 55, -1],
              "path_samples/arc_length": [0.0, 10.0, 20.0, 0.0, 2.0, 4.0]}
_paths = parse_route_paths(_raw_paths, EgoFrame((10.0, 20.0, 3.0), math.pi / 2))
assert _paths.on_route_index == 1 and len(_paths.paths) == 2
_straight = RoutePath(tuple((x, 0.0, 0.0) for x in (0.0, 50.0, 100.0)), (0.0, 50.0, 100.0),
                      (1, 1, 1), (True, True, True))
assert build_intent(_straight) == 'follow the road'
_turn = RoutePath(tuple([(0.0, 0.0, 0.0), (30.0, 0.0, 0.0), (30.0, 20.0, 0.0)]),
                  (0.0, 30.0, 50.0), (1, 1, 1), (True, True, True))
assert build_intent(_turn) == 'in 30 m turn left'
print('route_paths / route_intent smoke asserts OK')
''')
    add('markdown', '''
## Доступ к WOMD и шард (один раз за сессию)

Авторизация пользователем уже подключена к этому аккаунту Kaggle. Шард
скачивается в /tmp, сверяется по размеру и CRC32C и остаётся там до конца
сессии — итеративный блок читает из него сценарии без перекачки.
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
print('Pinned dev source and 1 KB probe OK')
''')
    add('code', '''
def file_crc32c(path: Path) -> str:
    checksum = google_crc32c.Checksum()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            checksum.update(chunk)
    return base64.b64encode(checksum.digest()).decode('ascii')

src = SOURCE_INFO[0]
SHARD = Path('/tmp/womd_playground_dev.tfrecord')
if not SHARD.exists():
    assert shutil.disk_usage('/tmp').free > src['bytes'] + 512 * 1024**2
    blob = storage_client.bucket(src['bucket']).blob(src['object'], generation=int(src['generation']))
    blob.download_to_filename(str(SHARD), checksum='crc32c')
assert SHARD.stat().st_size == src['bytes'] and file_crc32c(SHARD) == src['crc32c']
print('dev shard ready:', SHARD, SHARD.stat().st_size, 'bytes')
''')
    add('markdown', '''
## Сканер поворотов (закомментирован по умолчанию)

Пробегает весь dev-шард и для каждого сценария считает изменение курса по
GT-будущему (5 с). Чтобы запустить, раскомментируй код ниже. Сканер читает
весь шард и не нужен для обычного прогона; модель Ollama живёт в отдельном
процессе, так что эта ячейка на неё не влияет.
''')
    add('code', '''
# import tensorflow as tf
# tf.config.set_visible_devices([], 'GPU')
# scan = []
# for index, raw in enumerate(iter_tfrecord_features(str(SHARD), src['records'])):
#     observation, frame = build_observation(raw)
#     target = build_target(raw, observation.ego_index, len(observation.agents.valid),
#                           frame, ProtocolConfig())
#     pts = [xy for xy, ok in zip(target.waypoints, target.valid) if ok]
#     headings = [math.atan2(b[1] - a[1], b[0] - a[0])
#                 for a, b in zip(pts, pts[1:]) if math.dist(a, b) > 0.05]
#     if headings:
#         delta = headings[-1] - headings[0]
#         turn = math.degrees(math.atan2(math.sin(delta), math.cos(delta)))
#     else:
#         turn = 0.0
#     path_m = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
#     scan.append((index, turn, path_m))
# scan.sort(key=lambda row: -abs(row[1]))
# print('top turns over the 5 s GT horizon (* = dev first30):')
# for index, turn, path_m in scan[:15]:
#     mark = '*' if index in DEV_FIRST30_INDICES else ' '
#     print(f'{mark} record {index}: turn {turn:+.0f} deg, path {path_m:.1f} m')
print('turn scanner disabled; uncomment to run')
''')
    add('markdown', '''
## Модель: Ollama (llama.cpp), GGUF Q4_K_M (один раз за сессию)

Ollama — один бинарник со своими CUDA-библиотеками; torch/transformers не нужны.
Сервер живёт в фоне до конца сессии, модель остаётся в VRAM между прогонами
(`keep_alive`), а на первом запросе грузится (load_duration в метриках).
Повторный запуск ячейки переиспользует скачанный бинарник, сервер и модель.
''')
    add('code', '''
OLLAMA_DIR = Path('/tmp/ollama')
OLLAMA_URL = 'http://127.0.0.1:11434'
if not (OLLAMA_DIR / 'bin/ollama').exists():
    assert shutil.disk_usage('/tmp').free > 15 * 1024**3, 'Need ~15 GiB for ollama and the GGUF'
    url = 'https://github.com/ollama/ollama/releases/download/v0.40.22/ollama-linux-amd64.tar.zst'
    print('downloading', url, flush=True)
    with urllib.request.urlopen(url, timeout=600) as response:
        with zstandard.ZstdDecompressor().stream_reader(response) as reader:
            with tarfile.open(fileobj=reader, mode='r|') as archive:
                archive.extractall(OLLAMA_DIR)
print('ollama binary ready', flush=True)
subprocess.run([str(OLLAMA_DIR / 'bin/ollama'), '--version'], check=True)
env = {**os.environ,
       'PATH': str(OLLAMA_DIR / 'bin') + ':' + os.environ.get('PATH', ''),
       'OLLAMA_MODELS': '/tmp/ollama_models',
       'OLLAMA_HOST': '127.0.0.1:11434',
       'OLLAMA_NUM_PARALLEL': '1'}

def ollama_up() -> bool:
    try:
        urllib.request.urlopen(OLLAMA_URL + '/api/tags', timeout=2).close()
        return True
    except OSError:
        return False

if ollama_up():
    print('ollama serve already running, reuse', flush=True)
else:
    server_log = open('/tmp/ollama_serve.log', 'w')
    server = subprocess.Popen([str(OLLAMA_DIR / 'bin/ollama'), 'serve'], env=env,
                              stdout=server_log, stderr=subprocess.STDOUT)
    for _ in range(60):
        if ollama_up():
            break
        time.sleep(2)
    else:
        raise RuntimeError('ollama server did not start; see /tmp/ollama_serve.log')
    print('ollama serve is up', flush=True)
pull_start = time.perf_counter()
pull = subprocess.run([str(OLLAMA_DIR / 'bin/ollama'), 'pull', GENERATION['model_id']], env=env,
                      capture_output=True, text=True, timeout=1800)
print(pull.stdout[-500:], pull.stderr[-500:], flush=True)
assert pull.returncode == 0, 'ollama pull failed'
print(f'pull: {time.perf_counter() - pull_start:.1f} s', flush=True)
print(subprocess.run([str(OLLAMA_DIR / 'bin/ollama'), 'list'], env=env,
                     capture_output=True, text=True).stdout, flush=True)
''')
    add('markdown', '''
## Итеративный блок — запускать отсюда и вниз

Сюда возвращаешься при смене record_index или ручек: выдели следующую ячейку и
Run → Run After. Шард и модель уже на месте, повторной загрузки не будет.
''')
    add('code', '''
import tensorflow as tf  # lazy; only needed to parse the TFRecord shard
try:
    tf.config.set_visible_devices([], 'GPU')
except RuntimeError:
    pass  # already configured earlier in this session
records = iter_tfrecord_features(str(SHARD), PLAYGROUND['record_index'] + 1)
raw = None
for raw in records:
    pass
records.close()
assert raw is not None and 'path_samples/on_route' in raw, 'Scenario must contain path_samples'
observation, frame = build_observation(raw)
config = ProtocolConfig()
n_agents = len(observation.agents.valid)
target = build_target(raw, observation.ego_index, n_agents, frame, config)
ego = observation.ego_index
speed_now = math.hypot(*observation.agents.velocity_xy[ego][-1])
valid_future = [(xy, t) for xy, ok, t in zip(target.waypoints, target.valid, target.times_s) if ok]
gt_displacement = math.dist(valid_future[0][0], valid_future[-1][0]) if len(valid_future) > 1 else 0.0
scenario_key = hashlib.sha256(raw['scenario/id'][0]).hexdigest()
print('record_index:', PLAYGROUND['record_index'], '; scenario_key:', scenario_key[:16])
print(f'current speed: {speed_now:.2f} m/s; GT displacement over 5 s: {gt_displacement:.2f} m')
print('agents:', sum(any(m) for m in observation.agents.valid), '; map points:', sum(observation.roadgraph.valid))
''')
    add('markdown', '''
## Маршрут и интент

`path_samples` — кандидатные легальные пути из карты. Флаг `on_route` выбирает,
какой из них реально проехали (oracle-route, динамика очищена: ни скорость,
ни момент поворота из лога в текст не попадают). Команда озвучивается как
навигация: «in N m turn left/right», дальше 300 м — «follow the road».
''')
    add('code', '''
route_paths = parse_route_paths(raw, frame)
print('candidate paths:', len(route_paths.paths),
      '; on_route index:', route_paths.on_route_index)
for i, path in enumerate(route_paths.paths):
    n_valid = sum(path.valid)
    if n_valid:
        print(f'  path {i}: {n_valid} points, arc {path.arc_length[0]:.0f}..'
              f'{max(s for s, ok in zip(path.arc_length, path.valid) if ok):.0f} m')
assert route_paths.on_route_index >= 0, 'No on_route path in this scenario; pick another record_index'
route_path = route_paths.paths[route_paths.on_route_index]
intent_text = build_intent(route_path) if PLAYGROUND['use_intent'] else None
print('ROUTE INTENT:', json.dumps(intent_text))
''')
    add('markdown', '''
## INPUT: что реально читает модель

Собираем сообщения: user — та же сцена, что у V7 (named ego), плюс ручки;
system — компактный контракт под выход точками. Ниже печатается **весь**
system- и user-текст без сокращений. Шаблон чата применит Ollama; число токенов
входа (`prompt_eval_count`) появится в метриках ответа.
''')
    add('code', '''
scene_cfg = SceneTextConfig(**SCENE)
messages, diagnostics = planning_messages(observation, scene_cfg, flat_waypoints=True,
                                          prompt_revision=GENERATION['prompt_revision'])
original, _ = scene_text(observation, scene_cfg)
named, _ = named_ego_scene_text(observation, scene_cfg)
assert messages[1]['content'].count(original) == 1
messages[1]['content'] = messages[1]['content'].replace(original, named, 1)
if PLAYGROUND['use_decoded_labels']:
    messages = with_decoded_labels(messages)
if PLAYGROUND['use_entities']:
    messages = with_entities(messages)
messages[0]['content'] = COMPACT_SYSTEM
extras = []
if PLAYGROUND['use_derived_motion']:
    extras.append('Derived ego motion: ' + json.dumps(derived_motion_summary(observation)))
if PLAYGROUND['use_light_lane_tag']:
    extras.append(ego_lane_light_note(observation))
if intent_text is not None:
    extras.append('Route intent: ' + json.dumps(intent_text))
if extras:
    messages[1]['content'] += '\\n' + '\\n'.join(extras)
print('=' * 30, 'SYSTEM', '=' * 30)
print(messages[0]['content'])
print('=' * 30, 'USER', '=' * 30)
print(messages[1]['content'])
''')
    add('markdown', '''
## Генерация и RAW OUTPUT

Запрос к локальному Ollama `/api/chat`: sampling (`temperature: 0.6`,
`top_p: 0.95`, `top_k: 20`, `min_p: 0`), лимит `num_predict`, контекст `num_ctx`,
thinking включается ручкой `use_reasoning`.
Ollama сам применяет chat template GGUF-модели и возвращает `thinking` и
`response` раздельно плюс метрики (`prompt_eval_count`, `eval_count`, tok/s,
`load_duration`). Первый запрос после старта дополнительно грузит модель в VRAM.
''')
    add('code', '''
body = json.dumps({
    'model': GENERATION['model_id'],
    'messages': messages,
    'stream': False,
    'think': PLAYGROUND['use_reasoning'],
    'keep_alive': '1h',
    'options': {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'min_p': 0,
                'num_predict': GENERATION['max_new_tokens'],
                'num_ctx': GENERATION['num_ctx']},
}).encode()
generation_start = time.perf_counter()
with urllib.request.urlopen(
        urllib.request.Request(OLLAMA_URL + '/api/chat', data=body,
                               headers={'Content-Type': 'application/json'}),
        timeout=GENERATION['max_time_s']) as response:
    result = json.loads(response.read())
generation_s = time.perf_counter() - generation_start
message = result.get('message') or {}
thinking = message.get('thinking') or ''
raw_response = message.get('content') or ''
generated_tokens = int(result.get('eval_count', 0))
eval_duration = result.get('eval_duration') or 0
tok_s = generated_tokens / (eval_duration / 1e9) if eval_duration else 0.0
prompt_tokens = int(result.get('prompt_eval_count', 0))
prompt_eval_duration = result.get('prompt_eval_duration') or 0
prompt_tok_s = prompt_tokens / (prompt_eval_duration / 1e9) if prompt_eval_duration else 0.0
load_s = (result.get('load_duration') or 0) / 1e9
print('=' * 30, 'THINKING', '=' * 30)
print(thinking)
print('=' * 30, 'RAW OUTPUT', '=' * 30)
print(raw_response)
print(f'generation: {generation_s:.1f} s; load: {load_s:.1f} s; '
      f'prompt tokens: {prompt_tokens} ({prompt_tok_s:.0f} tok/s); '
      f'completion tokens: {generated_tokens} ({tok_s:.1f} tok/s); '
      f'done_reason: {result.get("done_reason")}', flush=True)
if prompt_tokens >= GENERATION['num_ctx'] - GENERATION['max_new_tokens']:
    print('WARNING: prompt is close to num_ctx; answer may be truncated by context', flush=True)
''')
    add('markdown', '''
## Разбор: строгая валидация 50 точек, без ремонта

Нет валидного JSON — ячейка не падает, а печатает вероятную причину (обрыв по
токенам посреди thinking или ответ без JSON). График ниже тогда строится без
линии предсказания.
''')
    add('code', '''
extracted = extract_reasoned_json(raw_response)
prediction = None
if extracted is None:
    if result.get('done_reason') == 'length' or generated_tokens >= GENERATION['max_new_tokens']:
        print('NO VALID WAYPOINTS JSON: token budget exhausted mid-answer '
              f'({generated_tokens} tokens); thinking likely consumed the budget')
    else:
        print('NO VALID WAYPOINTS JSON: model answered without a valid 50-point object '
              f'({generated_tokens} tokens)')
else:
    prediction, error = parse_trajectory(extracted)
    assert error is None, f'Invalid waypoints: {error}'
    print('first points:', [tuple(round(v, 2) for v in p) for p in prediction.waypoints[:5]])
    print('last point:', tuple(round(v, 2) for v in prediction.waypoints[-1]))
print('GT last point:', tuple(round(v, 2) for v in target.waypoints[-1]),
      'valid:', all(target.valid))
''')
    add('markdown', '''
## График: GT vs предсказание vs CV/CTRV, карта и маршрут
''')
    add('code', '''
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 9))
road = observation.roadgraph
valid_points = [xyz for xyz, ok in zip(road.xyz, road.valid) if ok]
step = max(1, len(valid_points) // 2000)
ax.scatter([p[0] for p in valid_points][::step], [p[1] for p in valid_points][::step],
           s=1, c='lightgray', label='roadgraph')
if PLAYGROUND['show_route_geometry']:
    for i, path in enumerate(route_paths.paths):
        pts = [xy for xy, ok in zip(path.xyz, path.valid) if ok]
        style = {'linewidth': 2.5, 'c': 'limegreen', 'label': 'on_route path'} if i == route_paths.on_route_index \
            else {'linewidth': 0.8, 'c': 'silver', 'label': 'candidate paths' if i == 0 else None}
        ax.plot([p[0] for p in pts], [p[1] for p in pts], **style)
history = [xy[:2] for xy, ok in zip(observation.agents.xyz[ego], observation.agents.valid[ego]) if ok]
ax.plot([p[0] for p in history], [p[1] for p in history], 'b-o', markersize=3, label='ego history')
neighbors = [(observation.agents.xyz[s][-1][:2], observation.agents.object_type[s])
             for s in range(n_agents)
             if s != ego and observation.agents.valid[s][-1]]
if neighbors:
    ax.scatter([p[0][0] for p in neighbors], [p[0][1] for p in neighbors],
               c='red', s=14, marker='s', label='neighbors now')
ax.plot([p[0] for p in target.waypoints], [p[1] for p in target.waypoints],
        'g-o', markersize=2, label='GT future')
if prediction is not None:
    ax.plot([p[0] for p in prediction.waypoints], [p[1] for p in prediction.waypoints],
            color='orange', marker='x', markersize=2, label='LM prediction')
for method, style in [(predict_cv, '--'), (predict_ctrv, '-.')]:
    baseline = method(observation)
    ax.plot([p[0] for p in baseline.waypoints], [p[1] for p in baseline.waypoints],
            style, color='gray', label=method.__name__)
ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.legend()
ax.set_title(f"record {PLAYGROUND['record_index']} · intent={intent_text!r} · {generation_s:.1f} s")
plot_path = OUT / 'playground_plot.png'
fig.savefig(plot_path, dpi=150, bbox_inches='tight')
print('saved:', plot_path)
fig
''')
    add('markdown', '''
## Границы

Один сценарий, ручные ручки, без метрик по выборке. Числа и картинки отсюда —
не результат; ручка становится версией только через prereg. Выходные файлы:
playground_plot.png в /kaggle/working/playground_outputs.
''')
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
          'language_info': {'name': 'python'}, 'kaggle': {'accelerator': 'gpu', 'isInternetEnabled': True,
          'language': 'python', 'sourceType': 'notebook'}}, 'nbformat': 4, 'nbformat_minor': 5}
    (ROOT / 'notebooks/06_input_playground.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    build_notebook()
