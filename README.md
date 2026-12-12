# WOMD × Waymax: последовательные исследовательские блокноты

Репозиторий: https://github.com/KMI020908/womd-llm-planning

Проект исследует планирование движения SDC на структурированных данных WOMD v1.3.1.
Цели, ограничения и порядок экспериментов описаны в [едином контексте и правилах проекта](AGENTS.md).

Текущая последовательность: **CV/CTRV → EMMA-inspired zero-shot на доступных WOMD данных → сравнение**.
Обучение собственной сети или адаптера не требуется до первого zero-shot эксперимента.
Все методы должны оцениваться на одинаковых сценариях, масках и горизонте; в closed-loop
используются одинаковые controller/dynamics. Рабочая модель — Qwen2.5-14B-Instruct (NF4, frozen);
последняя версия, прошедшая dev gate (30/30 valid, ADE/FDE ≤ 1.25×CTRV) — **V7** (гибрид
speed/curvature, K=1). V8 (профиль K=5) запущен и провалил gate по покрытию — см. конец файла.

Пояснения 00–03 очищены и сохранены в Kaggle как QuickSave версии **6 / 4 / 3 / 3**,
без запуска. Исполняемые ячейки сверены с прежними версиями и не изменены; подтверждённые
результаты относятся к прежним выполненным версиям **5 / 3 / 2 / 2**.

## 00 — знакомство с датасетом

[Открыть файл блокнота](notebooks/00_womd_access_eda.ipynb).
Импортируйте его в Kaggle (**New Notebook → File → Import Notebook**), включите Internet,
выберите CPU и запустите ячейки сверху вниз. Нужен Google-аккаунт с доступом к WOMD
и работающая авторизация Kaggle `UserSecretsClient.get_gcloud_credential()`.
Для **нового** Kaggle-блокнота сначала откройте его редактор и самостоятельно
подключите Google Cloud credentials через кнопку авторизации Kaggle. При работе
через Codex он сначала даст ссылку и дождётся подтверждения этого шага, затем
проверит чтение 1 KB и запустит EDA. Передавать секреты в переписку не нужно.

Первый запуск скачивает один training-шард (~1.22 GB) на сервер Kaggle.
Параметры чтения находятся в разделе 1. Свои ключи или токены в код вставлять не нужно.

Блокнот объясняет TFRecord/TFExample, временные оси, SDC, типы участников,
valid-mask и padding, единицы измерения, карту, сигналы, BEV и ego-local координаты.
Затем показывает границу Observation/Target и агрегаты первых 30 сценариев одного шарда.
Это диагностическая выборка, а не оценка всего WOMD. Установка Waymax и сопоставление
с `SimulatorState` включаются отдельно флагом `RUN_WAYMAX`.

Сырой шард хранится в `/tmp/womd` и не входит в сохраняемые Kaggle outputs.
В проверочной редакции `RUN_WAYMAX=True`; можно отключить для основного EDA.

Результаты сохраняются в `/kaggle/working/eda_outputs/`: схема полей, агрегаты,
основные PNG-графики, manifest источника и версии окружения. После успешного запуска сохраните
их вместе с Kaggle notebook version. Проверенный Waymax commit уже закреплён в `WAYMAX_REF`.
Для точного повторения используйте Kaggle image из конфигурации проверенного окружения.

## 01 — интерфейс данных для планировщика

[Файл блокнота](notebooks/01_dataset_api.ipynb) и [приватный редактор Kaggle](https://www.kaggle.com/code/mki080902/womd-01-dataset-api/edit).
Сначала самостоятельно подключите Google Cloud credentials к новому notebook и сообщите Codex,
что авторизация готова. Затем выполняется Run All на CPU с Internet.

Блокнот формирует неизменяемые Observation, Target и Prediction, проверяет ego-local
преобразования и отсутствие зависимости входа от будущего. Читает первые 30 сценариев
первого шарда каждого официального split: training и validation. Это диагностическая
выборка для проверки API; общий dev/holdout описан отдельно ниже. Проверяет дубли ID,
пересечение прочитанных split и повторяемость порядка. Модели не запускает.

По одному сырому шарду каждого split скачиваются в `/tmp/womd` после проверки 1 KB;
используется проверка размера и CRC32C. В `/kaggle/working/dataset_api_outputs/`
сохраняются схема протокола, индекс с хешами scenario ID и агрегатами, manifest и график
Observation/Target. Полные структурированные примеры не экспортируются.

**Статус 01: Kaggle версия 3 — COMPLETE**, на 30 training и 30 validation сценариях.
Пройдены 10 встроенных тестов, проверки отсутствия future leakage, преобразований координат,
повторяемости загрузчика и отсутствия пересечения ID в прочитанных выборках.
[Результаты](results/dataset_api_v3/) и [отчёт](results/dataset_api_validation.md) сохранены локально.
23 локальных unittest прошли. Переиспользуемая реализация — `src/data/womd_dataset.py`.
После изменения модуля или его тестов пересоберите самостоятельный notebook:

```sh
python3 scripts/build_dataset_notebook.py
python3 -m unittest discover -s tests -v
```

## 02 — CV/CTRV и open-loop метрики

[Файл блокнота](notebooks/02_open_loop_baselines.ipynb) и [приватный редактор Kaggle](https://www.kaggle.com/code/mki080902/womd-02-cv-ctrv-open-loop/edit).
Подключите Google Cloud credentials в новом notebook и сообщите Codex «готово».
После подтверждения Codex выполнит Run All на CPU; запускать вручную не требуется.

CV продолжает текущий вектор скорости ego. CTRV вращает его с постоянной угловой скоростью,
оценённой по валидной истории bbox_yaw за секунду. Угол между скоростью и корпусом сохраняется;
при недостаточной истории используется и отмечается fallback к CV. Настройки не подбираются по target.

Источник и порядок фиксированы в `configs/open_loop_v0.json`: те же первые 30 training
и 30 validation сценариев, что в Dataset API. Это **диагностическая выборка**, не финальный
test/holdout. Считаются ADE, FDE @5 s, L2 @1/3/5 s, invalid output rate и CPU planner latency.
Ошибки усредняются по сценариям, публикуются denominators и парное сравнение CV/CTRV;
пропущенная конечная точка не заменяется последней доступной.

Outputs в `/kaggle/working/open_loop_outputs/`: метрики по сценариям и агрегаты CSV,
разница ADE на общих сценариях, примеры траекторий, график ошибок, конфигурация,
manifest с хешами кода и краткий отчёт. Сырые шарды остаются в `/tmp/womd`.
На этом этапе Waymax rollout не выполняется: он относится к следующему closed-loop этапу.

**Статус 02: Kaggle версия 2 — COMPLETE.** Обработаны 30 training + 30 validation сценариев,
оба метода выдали валидные прогнозы во всех случаях. [Результаты](results/open_loop_v2/)
и [отчёт с метриками и ограничениями](results/open_loop_validation.md) сохранены локально.
Все 20 встроенных синтетических тестов прошли, графики визуально проверены.
Все 34 локальных unittest прошли. Для пересборки после изменений:

```sh
python3 scripts/build_baselines_notebook.py
python3 -m unittest discover -s tests -v
```

## 03 — общий контроллер и Waymax closed-loop

[Файл блокнота](notebooks/03_waymax_closed_loop.ipynb) и [приватный редактор Kaggle](https://www.kaggle.com/code/mki080902/womd-03-waymax-closed-loop/edit).
Подключите Google Cloud credentials и сообщите Codex «готово»; после подтверждения
он сам выполнит Run All на CPU с Internet.

CV и CTRV перепланируют каждые 0.5 s по 11 уже симулированным состояниям.
Общий pure-pursuit/speed controller выдаёт ускорение и кривизну, Waymax bicycle
перемещает ego шагами 0.1 s. Горизонт rollout — 5 s. Остальные агенты следуют логу,
могут появляться в ходе сцены и не реагируют на ego. Источники и первые 30 training +
30 validation сценариев те же, что в open-loop; это диагностика, общий dev/holdout описан ниже.

Вход planner защищён от полного лога отдельным адаптером. Дополнительно отменено
штатное усреднение размеров Waymax по всем временам: история использует исходные
размеры; затем размеры/Z ego фиксируются по текущему кадру, а фон получает размеры/Z
из уже наступивших кадров. Конфигурация: `configs/closed_loop_v1.json`.

Outputs в `/kaggle/working/closed_loop_outputs/`: метрики эпизодов и шагов, агрегаты,
failure log, два GIF первого validation-сценария, два финальных BEV PNG, сравнение
путей, конфигурация и manifest. Считаются overlap/offroad/log divergence и кинематические
ограничения, coverage и completion. Завершение не означает безопасного движения.
Wrong-way и route progression отложены до проверки route/path-полей. Явное движение
назад не поддерживается контроллером и учитывается как failure, не скрытый пропуск.

**Статус 03: Kaggle версия 2 — COMPLETE.** Выполнены 120 эпизодов (CV/CTRV на 30 training +
30 validation), все завершили 50 шагов. Пройдены реальные Waymax preflight и 31 встроенная
проверка; метрики пересчитаны по 6000 шагам, PNG и GIF проверены.
[Результаты](results/closed_loop_v2/), [отчёт](results/closed_loop_validation.md),
[контроль анимаций](results/closed_loop_v2_qa/). Completion не означает отсутствие overlap/offroad.
46 локальных unittest прошли; 31 автономная проверка встроена в notebook.
Waymax preflight и rollout подтверждены последовательным Kaggle-запуском.

```sh
python3 scripts/build_closed_loop_notebook.py
python3 -m unittest discover -s tests -v
```

## 04 — EMMA-inspired zero-shot

Актуальная цепочка версий V6–V8 (Qwen2.5-14B) и их результаты описаны в конце файла; ниже —
исторический первый запуск V1 (Qwen2.5-7B).

[Новый notebook](notebooks/04_emma_zero_shot.ipynb),
[приватный редактор Kaggle](https://www.kaggle.com/code/mki080902/womd-04-emma-inspired-zero-shot/edit),
[протокол и источники](experiments/zero_shot_v1.md), [конфигурация](configs/zero_shot_v1.json).
**Kaggle версия 9 — COMPLETE:** 9 попыток на 3 общих dev ID; CV/CTRV valid 3/3, LM valid 0/3 (формат/число точек). Все 67 локальных тестов и 9 встроенных Kaggle проверок прошли. [Отчёт](results/zero_shot_validation.md), [outputs](results/zero_shot_v9/).

Qwen2.5-7B-Instruct с закреплёнными frozen 4-bit весами; доступная история/сцена в тексте,
выход — 50 ego-local XY. Это наша адаптация EMMA без камер/route и без driving fine-tuning.
Оригинальная EMMA дообучалась; её опубликованное качество не обещается в zero-shot.

Первый запуск — **те же первые 3 dev ID у CV/CTRV/LM**, девять попыток; holdout не читается.
Используйте **GPU T4 ×2 + Internet**. Credentials этого notebook уже подключены пользователем.
Порядок Run All: DNS/package/CUDA/test preflight → 1 KB probe → шард/CRC32C/ID → модель.
Потребуются примерно 15 GB для скачивания весов; cache/сырой шард остаются в `/tmp`.
Неисправный ответ LM остаётся в invalid rate, без retries/ремонта/fallback.

Outputs: metrics/paired CSV с coverage, generated responses/predictions, конфигурации,
dev manifest, GPU/версии/память/токены в `/kaggle/working/zero_shot_outputs/`.
Полный запуск занял ~10 минут. LM median planner call ≈149.8 s; peak GPU allocated≈5.97 GiB.
Перед полной оценкой 256 dev и closed-loop нужна отдельная ревизия output contract на dev; holdout закрыт.

```sh
python3 scripts/build_zero_shot_notebook.py
python3 -m unittest discover -s tests -v
```

## Общая выборка для CV/CTRV и zero-shot

[Текущий протокол](configs/evaluation_v2.json) использует фиксированный **seed 67**:
пять training-шардов `00001–00005` с выборкой 2048 train ID, один validation-шард `00001`
с выборкой 256 dev ID и один validation-шард `00002` с выборкой 256 holdout ID.
[Конфигурация источников](configs/data_protocol_v4.json) не содержит специальных исключений
для прежних 60 диагностических сценариев. Точные ID/локаторы сохранены в
[results/data_protocol_v4/](results/data_protocol_v4/); [проверка](results/data_protocol_v4_validation.md).

CV/CTRV и LM уже оценены на первых 30 ID этого dev manifest в версиях V6–V8 (см. конец файла); полный dev из 256 ID не выполнялся. Holdout не используется для подбора prompt/model/parser. Невалидные ответы
и таймауты сохраняются в attempts/failure rate; coverage метрик показывается явно.
2048 train ID на текущем zero-shot этапе не используются. Это пилот, не официальный test;
независимость по логам/географии не подтверждена.

Прежний notebook 04 с аудитом данных и планы обучения structured Transformer убраны из активного набора;
их [архив](experiments/archive/structured_pilot/README.md) и [результаты V3](results/data_protocol_validation.md)
сохранены как история исходного проверенного ID-only индекса.

```sh
python3 scripts/validate_protocol_outputs.py results/data_protocol_v4
```

## Устройство репозитория

- `notebooks/` — самостоятельные блокноты для импорта в Kaggle.
- `src/data/womd_eda.py` — небольшие функции форм массивов, координат и разделения данных.
- `src/data/womd_dataset.py` — контракт данных, маски, ego-local и потоковый train/validation loader.
- `src/models/kinematic.py` — CV и CTRV без обучения.
- `src/evaluation/open_loop.py` — общие метрики, парное сравнение и измерение planner latency.
- `src/data/waymax_observation.py` — причинный адаптер из симулированной истории в Observation.
- `src/evaluation/controller.py` — общий контроллер слежения за waypoints.
- `src/evaluation/waymax_rollout.py` — Waymax runtime, коррекция размеров и rollout.
- `src/evaluation/closed_loop_metrics.py` — coverage, failures и агрегаты closed-loop.
- `scripts/build_dataset_notebook.py` — сборка самостоятельного Dataset API notebook из исходников и тестов.
- `scripts/build_baselines_notebook.py` — сборка самостоятельного open-loop notebook.
- `scripts/build_closed_loop_notebook.py` — сборка самостоятельного Waymax closed-loop notebook.
- `tests/` — автономные проверки этих функций и синтаксиса блокнота.

Копия helper-функций встроена в блокнот, чтобы не требовать загрузки репозитория в Kaggle.
При изменении helper-функций обновляйте обе копии; тест проверяет их совпадение.

## Локальная проверка

```sh
python3 -m unittest discover -s tests -v
```

Используется только стандартная библиотека Python. Проверяются формы и оси,
ошибочные размеры, ориентация и обратимость координат, независимость Observation
от future, отсутствие общих изменяемых значений и синтаксис Python-ячеек.

**Проверено в Kaggle на CPU:** [приватный EDA notebook](https://www.kaggle.com/code/mki080902/womd-00-access-eda), **версия 5 — COMPLETE**, включая основной EDA, Waymax и финальные графики.

[Отчёт и ограничения](results/eda_validation.md), [результаты успешного запуска](results/eda_v5/), [закреплённое окружение](configs/kaggle_eda_verified.json). Полные версии distributions служат диагностикой, не installable lock-файлом. Обучение моделей не выполнялось.

Подтверждённая цепочка последних версий (Qwen2.5-14B-Instruct, seed 67, первые 30 dev ID):

- **V6 — гибрид speed/curvature (K=1):** [config](configs/zero_shot_v6.json). LLM выдаёт только
  `speed_mps`/`curvature_1pm`, детерминированный CTRV-генератор строит общие 50 XY.
  Результат: 25/30 valid, 5 `prompt_overflow` — gate провален.
  [Отчёт](results/zero_shot_v6_validation.md), [outputs](results/zero_shot_v6/).
- **V7 — то же + усечение сцены при переполнении:** [config](configs/zero_shot_v7.json),
  [prereg](experiments/input_budget_v1.md). **Dev gate пройден: 30/30 valid**,
  ADE/FDE отношения к CTRV 1.0269/1.0031. [Отчёт](results/zero_shot_v7_validation.md),
  [outputs](results/zero_shot_v7/). Это последняя версия, прошедшая gate.
- **V8 — профиль K=5 (абляция арности):** [config](configs/zero_shot_v8.json),
  [prereg](experiments/profile_kinematics_v1.md). Пять пар $(v_i,\kappa_i)$ на 1..5 s.
  Запущен 2026-11-30, **gate провален по покрытию: 26/30 valid** (1 `prompt_overflow`,
  3 инверсии знака скорости); геометрия на валидных 0.9167/0.9577×CTRV, но все 26 ответов —
  вырожденные константные профили. [Отчёт](results/zero_shot_v8_validation.md),
  [outputs](results/zero_shot_v8/).

Синтетический gate V8 (notebook05) не завершён: version23 упал на ошибке протокола
([отчёт](results/axis_profile14b_v23_validation.md)), исправленная version27 отменена.
Историческая V4 (LM 0/30: таймауты и переполнения) — [отчёт](results/zero_shot_v14_validation.md);
подготовленная V5 (compact 10 XY) отменена после провала synthetic gate
([отчёт](results/axis_compact14b_v13_validation.md)). Полный dev (256), holdout и
closed-loop не запускались; обучение не выполнялось.

```sh
python3 scripts/build_zero_shot_notebook.py
python3 scripts/build_axis_diagnostic_notebook.py axis_profile14b_v1.json
python3 -m unittest discover -s tests -v
```

Локально 121 test: 119 passed, 2 optional dependency skips.
