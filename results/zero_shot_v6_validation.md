# Hybrid Qwen14B V6 — реальный dev, version 26 COMPLETE

Notebook04 `mki080902/womd-04-emma-inspired-zero-shot`, kernel `144996499`, execution **version 26 — COMPLETE**. Ранние версии 16/18/24 падали до модели из-за проверки raw `timestamp_micros`; по явному решению пользователя проверка удалена, сценарии не удалялись и не переставлялись. Version 25 была QuickSave, version 26 — SaveAndRunAll.

## Результат

| Метрика | CV | CTRV | Hybrid |
|---|---:|---:|---:|
| Attempts | 30 | 30 | 30 |
| Valid | 30 | 30 | **25** |
| Invalid rate | 0 | 0 | **0.1667** |
| ADE, m ($n$) | 1.655997 (30) | 1.609741 (30) | 1.600530 (25) |
| FDE@5s, m ($n$) | 4.573804 (30) | 4.552637 (30) | 4.431528 (25) |
| L2@1s, m ($n$) | 0.246636 (30) | 0.220842 (30) | 0.243485 (25) |
| L2@3s, m ($n$) | 1.783845 (30) | 1.718441 (30) | 1.720567 (25) |
| Latency median, ms | 95.7 | 178.2 | 32074.6 |

На общих валидных парах hybrid против CTRV: средняя разница ADE равна $-0.052982$ m. Агрегированные отношения по валидным прогнозам:

$$\mathrm{ADE}_{LM}/\mathrm{ADE}_{CTRV}=0.994278,$$

$$\mathrm{FDE}_{LM}/\mathrm{FDE}_{CTRV}=0.973398.$$

Оба отношения формально ниже порога $1.25$, но ** acceptance gate не пройден**: требуется 30/30 valid, а получено 25/30. Пять отказов — `prompt_overflow`: prompt имел 8210–8325 input tokens при лимите 8192; generation не запускалась, output не исправлялся и не усекался. timeout, token-limit и schema failure среди отказов нет.

## Ресурсы и проверки

- Реально две Tesla T4; модель на GPU0.
- 31/31 встроенных проверок, numeric replay и hybrid tokenizer replay прошли.
- Model load 266.68 s; peak allocated 12.17 GB, reserved 12.79 GB; OOM нет.
- Generation на валидных сценариях: медиана 24 токена и 32.42 s; median latency одного planner call 32.07 s.
- `training_performed=false`, `holdout_accessed=false`, `closed_loop_performed=false`.

`python3 scripts/validate_zero_shot_outputs.py results/zero_shot_v6` прошёл: config/source hashes, seed-67 dev manifest, 90 attempts, CSV aggregates/paired metrics, raw motion-responses, replay, input audit, GPU inventory и acceptance result. Из-за округления scene до двух знаков независимый replay trajectory сравнивается с допуском 0.05 m; этот допуск не меняет сохранённые метрики.

## Граница вывода

Это первые 30 dev ID seed `67`, не полный dev и не holdout. Явное улучшение геометрии на валидных сценариях не отменяет 5 пропущенных сценариев: по заранее зафиксированному критерию **30/30 valid** результат **провален**. Holdout, полный dev, closed-loop и обучение не запускались; следующий шаг требует отдельного preregistration.

Артефакты: `results/zero_shot_v6/`, `results/zero_shot_v6_validation.json`, `results/zero_shot_v6_checksums.json`; исполненный source — `experiments/archive/zero_shot_v6/`.
