# Hybrid Qwen14B V7 — реальный dev, version 28 COMPLETE, gate пройден

Notebook04 `mki080902/womd-04-emma-inspired-zero-shot`, kernel `144996499`, **version 28 — COMPLETE**. Version 27 была QuickSave с совпадающим source. V7 отличается от V6 только детерминированным усечением дальних признаков во входной сцене при превышении лимита; модель, revision, NF4, гибридный выход, CTRV-декодер, seed `67`, первые 30 dev ID, `max_input_tokens=8192`, `max_new_tokens=2048`, `max_time_s=240` и greedy — прежние.

## Результат dev gate

| Метрика | CV | CTRV | Hybrid |
|---|---:|---:|---:|
| Attempts | 30 | 30 | 30 |
| Valid | 30 | 30 | **30** |
| Invalid rate | 0 | 0 | **0** |
| ADE, m ($n$) | 1.655997 (30) | 1.609741 (30) | 1.653116 (30) |
| FDE@5s, m ($n$) | 4.573804 (30) | 4.552637 (30) | 4.566656 (30) |
| L2@1s, m ($n$) | 0.246636 (30) | 0.220842 (30) | 0.246233 (30) |
| L2@3s, m ($n$) | 1.783845 (30) | 1.718441 (30) | 1.780744 (30) |
| Latency median, ms | 95.4 | 193.9 | 32878.4 |

Отношения к CTRV по всем 30 сценариям:

$$\mathrm{ADE}_{LM}/\mathrm{ADE}_{CTRV}=1.026945,\qquad \mathrm{FDE}_{LM}/\mathrm{FDE}_{CTRV}=1.003079.$$

Оба ниже порога $1.25$; coverage 30/30; overflow, timeout, token-limit и schema failure отсутствуют. По заранее зафиксированному правилу **dev gate пройден**. Заметка: на валидных 25 сценариях V6 был чуть лучше CTRV, но после возврата пяти пропущенных сценариев гибрид стал незначительно хуже CTRV по ADE и почти равен по FDE — это и есть честная цена устранения invalid.

## Как сработало усечение

- 25 сценариев: `input_budget_stage='full'`, сцена не изменена.
- 5 сценариев (те же, что давали overflow в V6): `input_budget_stage='map_points'`, `input_budget_value=64`, удалено по 32 точки карты (всего 160), соседи и светофоры не тронуты.
- Длины prompt этих пяти упали с $8210\ldots8325$ до $7025\ldots7134$ токенов; все стали $\le8192$, генерация выполнена.
- Ego-история, текущее движение, ID сценариев, Target и временная сетка не резались. Сценарии не удалялись, не переставлялись и не маскировались.

## Ресурсы и проверки

- Реально две Tesla T4; модель на GPU0.
- 34/34 встроенных теста (31 базовый + 3 бюджетных), numeric replay и hybrid tokenizer replay прошли без skips.
- Model load 273.55 s; peak allocated 12.17 GB, reserved 12.71 GB; OOM нет.
- Generation: медиана 24 токена и 32.8 s.
- `training_performed=false`, `holdout_accessed=false`, `closed_loop_performed=false`.

`python3 scripts/validate_zero_shot_outputs.py results/zero_shot_v7` прошёл: config/source hashes, seed-67 dev manifest, 90 attempts, CSV aggregates/paired metrics, raw motion-responses, replay, input audit, GPU inventory и acceptance result. Из 18 исходных файлов, перечисленных в `run_manifest.json`, относительно V6 изменился только `src/models/hybrid_zero_shot.py`.

## Граница вывода

Это первые 30 dev ID seed `67`, не полный dev и не holdout. Прохождение gate разрешает следующий заранее объявленный шаг, но само по себе не доказывает качество на полной выборке. Holdout, полный dev и closed-loop по-прежнему не запускались; обучение не выполнялось.

Артефакты: `results/zero_shot_v7/`, `results/zero_shot_v7_validation.json`, `results/zero_shot_v7_checksums.json`; исполненный source — `experiments/archive/zero_shot_v7/`.
