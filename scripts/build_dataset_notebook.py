"""Rebuild the standalone Kaggle Dataset API notebook from tested repository code."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_notebook() -> None:
    """Embed reusable code while retaining short, sequential Russian explanations."""
    cells = []

    def add(kind: str, source: str, hidden: bool = False) -> None:
        cell = {"cell_type": kind, "id": f"dataset-{len(cells):02}",
                "metadata": {}, "source": source.strip("\n").splitlines(keepends=True)}
        if source.endswith("\n") and cell["source"]:
            cell["source"][-1] += "\n" if not cell["source"][-1].endswith("\n") else ""
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if hidden:
                cell["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(cell)

    add("markdown", """
# 01 · От сценария WOMD к входу и выходу планировщика

В предыдущем EDA мы познакомились с данными. Теперь фиксируем **единый договор между загрузчиком, моделью и оценкой**.
Моделей и результатов планирования в этом блокноте пока нет.

Путь: **проверки на маленьком примере → авторизация → training/validation → Observation/Target → контроль границы → диагностика**.
Все функции встроены; дополнительные файлы загружать не нужно. Исходники синхронизируются с `src/data/womd_dataset.py`.

**Перед запуском:** CPU, Internet; откройте редактор нового notebook и самостоятельно подключите Google Cloud credentials кнопкой Kaggle.
При работе с Codex сначала сообщите, что авторизация готова. Секреты в код и переписку не вставляйте.
Сначала читаем 1 KB, затем скачиваем по одному шарду официальных training и validation (порядка нескольких GB суммарно).
Сырые файлы остаются в `/tmp/womd`; в outputs попадают только агрегаты, схема, хеши ID и диагностические графики.

Код проверен в Kaggle: **версия 3 — COMPLETE**. Результаты: `results/dataset_api_v3/`. Редакционные правки пояснений не являются новым выполнением.
""")
    add("markdown", """
## 1. Что фиксируем до моделей?

| Структура | Содержание | Кто получает |
|---|---|---|
| Observation | Все слоты past/current с масками, типы, текущий SDC index, карта, past/current сигналы | Планировщик |
| Target | Первые 50 future ego XY и маска | Обучение и оценка |
| Prediction | Те же 50 ego-local XY, сетка времени, маска и статус | Общая оценка и будущий controller |
| SampleContext | Хеш scenario ID, официальный split, номер записи, текущая глобальная поза ego | Загрузчик и оценка |

Вызываем будущую модель только как `planner(sample.observation)`. Весь `PlanningSample` ей не передаём.
**Ego-local:** X вперёд, Y влево, Z относительно текущей высоты ego; метры, скорости m/s, углы rad.
История содержит 11 точек от −1.0 до 0 s; target — 50 точек от 0.1 до 5.0 s.
Реальные timestamps сопоставляем с номинальной сеткой 10 Hz с допуском меньше половины кадра.

`valid=False` сохраняется явно, а числовые заполнители обнуляются **после проверки маски**.
Нули не являются действительными состояниями без соответствующей маски. У неиспользуемых ID карты/сигналов заполнитель −1.
Метаданные полного лога (`state/id`, tracks_to_predict, objects_of_interest, difficulty) и непроверенные path/route поля во вход не попадают.
Число/отбор слотов не меняется по future; тип полностью ненаблюдавшегося в past/current слота обнуляется.
""")
    add("code", "%pip install -q google-cloud-storage==3.17.1 google-crc32c==1.9.0\n")
    add("code", """
import base64
from copy import deepcopy
from dataclasses import asdict, fields, FrozenInstanceError
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
from types import SimpleNamespace
import unittest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import google_crc32c
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from IPython.display import display

BUCKET = "waymo_open_dataset_motion_v_1_3_1"
N_PER_SPLIT = 30
OUT = Path("/kaggle/working/dataset_api_outputs")
CACHE = Path("/tmp/womd")
OUT.mkdir(exist_ok=True, parents=True)
CACHE.mkdir(exist_ok=True, parents=True)
pd.set_option("display.max_rows", 14)
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.2})
print("CPU Dataset API; Python", platform.python_version(), "; TensorFlow", tf.__version__)
""")
    add("markdown", """
## 2. Переиспользуемый Dataset API

Следующая свёрнутая ячейка содержит определения структур, преобразования, маски и потоковый загрузчик.
Её достаточно выполнить. В репозитории это отдельный модуль, который можно использовать в следующих этапах.
Для базового контракта достаточно стандартной библиотеки; TensorFlow нужен только для чтения TFRecord.
Вложенные tuples и frozen dataclasses защищают результаты от изменения исходных списков.
""")
    add("code", (ROOT / "src/data/womd_dataset.py").read_text(), hidden=True)
    add("code", """
CONFIG = ProtocolConfig(future_steps=50)
display(pd.DataFrame([
    {"структура": "agents.xyz / velocity_xy / size_lwh", "оси": "[N, 11, 3 / 2 / 3]"},
    {"структура": "agents.valid / bbox_yaw / velocity_yaw", "оси": "[N, 11]"},
    {"структура": "roadgraph.xyz / direction / valid", "оси": "[R, 3] / [R, 3] / [R]"},
    {"структура": "lights.xyz / lane_id / state / valid", "оси": "[11, L, 3] / [11, L]"},
    {"структура": "Target / Prediction waypoints + valid", "оси": "[50, 2] + [50]"},
]))
print("Protocol:", PROTOCOL_VERSION, "; target times:", CONFIG.target_times_s[0], "…", CONFIG.target_times_s[-1])
""")
    add("markdown", """
## 3. Проверяем контракт до скачивания данных

Синтетический пример с известным поворотом на 90° проверяет знак осей, вращение скорости и направления карты,
отсутствующие состояния, границу future, размеры, timestamps, SDC и повторяемость загрузчика.
Предсказание в этих тестах — **только пример формата**, не CV/CTRV и не результат модели.
""")
    tests = (ROOT / "tests/test_womd_dataset.py").read_text()
    subset = tests[tests.index("def example_features"):tests.index("class DatasetNotebookTests")]
    add("code", "api = SimpleNamespace(**globals())\n\n" + subset + """
suite = unittest.TestSuite([
    unittest.defaultTestLoader.loadTestsFromTestCase(ObservationTests),
    unittest.defaultTestLoader.loadTestsFromTestCase(TargetAndLoaderTests),
])
test_result = unittest.TextTestRunner(verbosity=2).run(suite)
assert test_result.wasSuccessful(), "Сначала исправьте проверки контракта"
""", hidden=True)
    add("markdown", """
## 4. Доступ к WOMD: сначала маленькая проверка

Это тот же подтверждённый маршрут, что в EDA: credential Kaggle → явно авторизованный Storage SDK → локальный TFRecord.
SDK может вернуть credential как JSON; приводим его к объекту google.auth.
Если credential отсутствует, остановитесь и подключите его через интерфейс Kaggle. Повторная установка библиотек авторизацию не заменяет.
""")
    add("code", """
from kaggle_secrets import UserSecretsClient
from google.cloud import storage

try:
    credential = UserSecretsClient().get_gcloud_credential()
except Exception:
    raise RuntimeError("Подключите Google Cloud credentials к этому notebook через Kaggle и повторите запуск.") from None
if isinstance(credential, (str, dict)):
    from google.oauth2.credentials import Credentials as UserCredentials
    from google.oauth2.service_account import Credentials as ServiceCredentials
    try:
        info = json.loads(credential) if isinstance(credential, str) else credential
        credential = (ServiceCredentials.from_service_account_info(info)
                      if info.get("type") == "service_account"
                      else UserCredentials.from_authorized_user_info(info))
    except Exception:
        raise RuntimeError("Не удалось разобрать credential. Повторите авторизацию Kaggle.") from None
storage_client = storage.Client(credentials=credential, project="womd-eda")
source_info = {}
blobs = {}
for split in ("training", "validation"):
    prefix = f"uncompressed/tf_example/{split}/{split}_tfexample.tfrecord-"
    first = next(iter(storage_client.list_blobs(BUCKET, prefix=prefix, max_results=1)), None)
    if first is None:
        raise RuntimeError(f"Не найден TFExample-шард {split}")
    first.reload()
    blob = storage_client.bucket(BUCKET).blob(first.name, generation=int(first.generation))
    assert len(blob.download_as_bytes(start=0, end=1023)) == 1024
    blobs[split] = blob
    source_info[split] = {"bucket": BUCKET, "object": first.name, "bytes": int(first.size),
                          "generation": str(first.generation), "crc32c": first.crc32c}
    print(split, ": probe 1024 bytes OK; shard", round(first.size / 1e9, 2), "GB")
""")
    add("code", """
def file_crc32c(path: Path) -> str:
    checksum = google_crc32c.Checksum()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return base64.b64encode(checksum.digest()).decode("ascii")

local_files = {}
for split, blob in blobs.items():
    src = source_info[split]
    path = CACHE / src["object"].rsplit("/", 1)[-1]
    reusable = path.exists() and path.stat().st_size == src["bytes"]
    reusable = reusable and file_crc32c(path) == src["crc32c"]
    if not reusable:
        if shutil.disk_usage(CACHE).free < src["bytes"] + 512 * 1024**2:
            raise RuntimeError("Недостаточно места для шарда и запаса 512 MiB")
        partial = path.with_suffix(".partial")
        blob.download_to_filename(str(partial), checksum="crc32c")
        assert partial.stat().st_size == src["bytes"]
        assert file_crc32c(partial) == src["crc32c"]
        partial.replace(path)
    local_files[split] = path
    print(split, ": local size and CRC32C OK")
""")
    add("markdown", """
## 5. Два официальных split: потоковое чтение

Читаем первые 30 записей первого шарда каждого split, без shuffle и случайного отбора.
Это **проверка API**, не готовая обучающая выборка и не оценка качества планировщика.
Официальный validation не переименовываем в test. Здесь проверяется только API на диагностике.

Сохраняем хеши scenario ID и проверяем, что внутри прочитанной части нет дублей и пересечений training/validation.
Хеширование нужно для аудита разделения; хеши остаются в SampleContext и никогда не становятся входом модели.
Проверка относится к прочитанным записям, а не ко всем шардам WOMD.
""")
    add("code", """
rows, keys_by_split, first_samples = [], {}, {}
for split, path in local_files.items():
    keys = []
    for sample in iter_samples(iter_tfrecord_features(str(path), N_PER_SPLIT), split, CONFIG):
        obs, target, ctx = sample.observation, sample.target, sample.context
        keys.append(ctx.scenario_key)
        if ctx.record_index == 0:
            first_samples[split] = sample
        rows.append({"split": split, "record_index": ctx.record_index, "scenario_key": ctx.scenario_key,
                     "slots": len(obs.agents.valid), "valid_now": sum(v[-1] for v in obs.agents.valid),
                     "seen_history": sum(any(v) for v in obs.agents.valid),
                     "target_valid_5s": sum(target.valid),
                     "roadgraph_valid": sum(obs.roadgraph.valid),
                     "lights_valid_now": sum(obs.lights.valid[-1])})
    assert len(keys) == N_PER_SPLIT, "Прочитано меньше сценариев, чем запрошено"
    keys_by_split[split] = keys
    print(split, ":", len(keys), "samples; duplicate ID checks OK")
assert_disjoint_splits(keys_by_split["training"], keys_by_split["validation"])
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "sample_index.csv", index=False)
display(summary.groupby("split").agg(scenarios=("record_index", "size"),
    valid_now_min=("valid_now", "min"), valid_now_median=("valid_now", "median"),
    valid_now_max=("valid_now", "max"), target_points_min=("target_valid_5s", "min")))
print("Прочитанные training/validation scenario IDs не пересекаются.")
""")
    add("markdown", """
## 6. Реальные данные: проверяем отсутствие будущего во входе

Для первого сценария каждого split повторяем чтение и сравниваем результат.
Затем удаляем все future-поля, path/route и full-log metadata: Observation должен остаться идентичным.
Это более строгая проверка, чем поиск слова `future` в названиях полей итоговой структуры.
Target проверяется отдельно: он должен вернуться в исходные глобальные координаты только в валидных точках.
""")
    add("code", """
real_checks = {}
for split, path in local_files.items():
    raw = next(iter_tfrecord_features(str(path), 1))
    obs, frame = build_observation(raw)
    assert obs == first_samples[split].observation
    permitted = {k: v for k, v in raw.items()
                 if k.startswith("roadgraph_samples/") or k in {"state/is_sdc", "state/type"}
                 or (k.startswith(("state/past/", "state/current/",
                                    "traffic_light_state/past/", "traffic_light_state/current/")))}
    assert build_observation(permitted)[0] == obs
    mutated = {k: ([999999] * len(v) if "/future/" in k or k.startswith("path_samples/") else v)
               for k, v in raw.items()}
    assert build_observation(mutated)[0] == obs
    target = first_samples[split].target
    ego = obs.ego_index
    for t, valid in enumerate(target.valid):
        if valid:
            restored = frame.to_global(target.waypoints[t])
            expected = (raw["state/future/x"][ego * 80 + t], raw["state/future/y"][ego * 80 + t])
            assert np.allclose(restored, expected, atol=1e-6, rtol=0)
    assert obs.agents.xyz[ego][-1] == (0.0, 0.0, 0.0)
    repeated_keys = [s.context.scenario_key for s in iter_samples(
        iter_tfrecord_features(str(path), N_PER_SPLIT), split, CONFIG)]
    assert repeated_keys == keys_by_split[split]
    real_checks[split] = {"no_future_fields_needed": True, "future_mutation_invariant": True,
                          "target_roundtrip": True, "repeat_order_and_ids": True}
    print(split, ": no-future boundary, target roundtrip, repeated loader OK")
""")
    add("markdown", """
## 7. Что именно видит модель, а что остаётся целью?

Слева — только Observation первого training-сценария: текущие участники, их доступная история и карта рядом с ego.
Справа — будущая траектория ego из Target в той же локальной системе. Оранжевая линия — запись из датасета, **не прогноз**.
Стрелка показывает текущую ориентацию ego: локальная ось X направлена вперёд.
""")
    add("code", """
sample = first_samples["training"]
obs, target = sample.observation, sample.target
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
road = np.asarray(obs.roadgraph.xyz)
near = np.asarray(obs.roadgraph.valid) & (np.linalg.norm(road[:, :2], axis=1) <= 80)
axes[0].scatter(road[near, 0], road[near, 1], s=1, color="silver", label="Карта ≤80 м")
for i, mask in enumerate(obs.agents.valid):
    points = np.asarray(obs.agents.xyz[i])[:, :2].copy()
    points[~np.asarray(mask)] = np.nan
    axes[0].plot(points[:, 0], points[:, 1], color="steelblue", alpha=0.6, lw=1)
    if mask[-1]:
        axes[0].scatter(*points[-1], s=16, color="steelblue")
axes[0].scatter(0, 0, marker="*", color="black", s=120, label="Ego сейчас")
axes[0].arrow(0, 0, 10, 0, width=0.5, color="green", length_includes_head=True)
axes[0].set(xlim=(-80, 80), ylim=(-80, 80), title="Вход: только past/current + карта")
axes[0].legend(fontsize=8)
points = np.asarray(target.waypoints).copy()
points[~np.asarray(target.valid)] = np.nan
axes[1].plot(points[:, 0], points[:, 1], color="darkorange", label="Target ego 0.1…5 s (GT)")
axes[1].scatter(0, 0, marker="*", color="black", s=100, label="Ego сейчас")
axes[1].set(title=f"Цель: {sum(target.valid)}/50 валидных точек")
axes[1].legend(fontsize=8)
for ax in axes:
    ax.set(xlabel="Вперёд, м", ylabel="Влево, м")
    ax.set_aspect("equal", adjustable="datalim")
fig.tight_layout(); fig.savefig(OUT / "observation_target.png", dpi=150, bbox_inches="tight"); plt.show()
""")
    add("markdown", """
## 8. Сохраняем протокол, а не скрытые входы модели

Outputs: `protocol.json` со схемой и единицами; `sample_index.csv` с агрегатами и хешами ID;
`run_manifest.json` с источниками, checksum, версиями и проверками; `observation_target.png`.
Полные Observation/Target и исходные TFRecord в outputs не сохраняем. Артефакты держим приватными до проверки лицензии.

Следующий блокнот — CV и CTRV на одинаковых Observation/Target и общей сетке времени. Их обучение не требуется.
Этот notebook проверяет интерфейс; качество предсказаний и closed-loop пока не измеряется.
""")
    add("code", """
protocol = {
    "version": PROTOCOL_VERSION, "history_times_s": list(obs.history_times_s),
    "target_times_s": list(CONFIG.target_times_s), "coordinate_frame": "current ego: x forward, y left, z relative to ego",
    "units": {"position": "m", "velocity": "m/s", "angle": "rad", "time": "s"},
    "structures": {cls.__name__: [f.name for f in fields(cls)] for cls in
                   [Observation, AgentHistory, Roadgraph, TrafficLights, Target, Prediction, SampleContext]},
    "missing_values": "zero coordinates plus False mask; invalid map/light IDs -1",
    "prediction_status": ["ok (full horizon)", "invalid_output (all points invalid)"],
    "route": "excluded pending inference-availability review",
    "split_policy": "official training/validation; first N records per first shard; no official test/holdout yet",
}
manifest = {
    "notebook": "01_dataset_api.ipynb", "utc": datetime.now(timezone.utc).isoformat(),
    "protocol": PROTOCOL_VERSION, "config": asdict(CONFIG), "sources": source_info,
    "requested_per_split": N_PER_SPLIT, "read_per_split": {k: len(v) for k, v in keys_by_split.items()},
    "ordered_id_sha256": {k: hashlib.sha256("\\n".join(v).encode()).hexdigest() for k, v in keys_by_split.items()},
    "python": platform.python_version(),
    "versions": {name: metadata.version(name) for name in
                 ["tensorflow", "numpy", "pandas", "matplotlib", "google-cloud-storage", "google-crc32c"]},
    "synthetic_tests": {"run": test_result.testsRun, "passed": test_result.wasSuccessful()},
    "real_checks": real_checks, "observed_split_overlap": 0, "training_performed": False,
    "selection": "first N records of one shard per official split; diagnostic, not representative",
}
(OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
(OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print("Dataset API checks complete. Training performed: False")
for path in sorted(OUT.iterdir()):
    print(path.name, path.stat().st_size, "bytes")
""")
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True,
          "language": "python", "sourceType": "notebook"}}, "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks/01_dataset_api.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    build_notebook()
