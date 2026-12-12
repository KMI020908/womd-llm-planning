# Compact Qwen14B synthetic gate — проверенный результат

Notebook05 `mki080902/womd-05-qwen-axis-diagnostic`, kernel `145243613`, execution **version 13 — COMPLETE**. Вersion 10 была отменена (`CANCEL_ACKNOWLEDGED`), version 11 завершилась `ERROR` до загрузки модели из-за двух дефектов embedded-тестов, version 12 была QuickSave, version 13 выполнена с исправленными тестами. Модель, prompt, config, budgets и decoder между 11 и 13 не менялись.

## Результат

| Проверка | Результат |
|---|---:|
| Embedded checks | **19/19**, без skips |
| Compact tokenizer replay | passed, EOS разрешён; 83/100 output tokens |
| Полные валидные ответы | **6/6** |
| Траектории в допуске ADE ≤ 0.25 m | **1/6** |
| Moving cases в допуске | **0/5** |
| Timeout/overflow/token-limit | 0 |
| Реальные T4 | 2 (`Tesla T4`), модель на GPU0 |
| Peak allocated | 10,490,768,384 bytes (10.49 GB) |
| Model load | 285.78 s |
| Generation на случай | 17.54–23.83 s |

| Случай | Ожидаемая первая → последняя точка, m | Ответ модели | ADE, m | FDE@5s, m | В допуске |
|---|---|---|---:|---:|:---:|
| stationary | (0,0) → (0,0) | (0,0) → (0,0) | 0 | 0 | да |
| forward_5 | (0.5,0) → (25,0) | (−0.5,0) → (2,0) | 13.08 | 23.00 | нет |
| forward_15 | (1.5,0) → (75,0) | (−1.5,0) → (15,0) | 35.10 | 60.00 | нет |
| left_5 | (0,0.5) → (0,25) | (−0.5,0) → (−7,0) | 13.57 | 25.96 | нет |
| right_5 | (0,−0.5) → (0,−25) | (−0.5,−0.866) → (−25,−25) | 12.82 | 25.00 | нет |
| diagonal_3_4 | (0.3,0.4) → (15,20) | (−0.3,0.4) → (7.5,38) | 9.89 | 19.50 | нет |

Средняя ADE по движущимся случаям при исходной конвенции — 16.8929 m. Восемь фиксированных перестановок/смен знаков не дают допуск ни на одном ошибочном случае; `axis_confusion_cases=[]`. Единая ошибка осей не подтверждается.

## Что показал компактный формат

- Строгий формат **решён**: все шесть ответов содержат ровно 20 чисел, parser и decoder корректно создают 50 точек; обрывов JSON нет.
- Время **решено для synthetic**: 17.5–23.8 s на ответ вместо 180 s у прежнего named t/x/y формата 14B.
- Численное планирование **не решено**: модель снова ошибается в смещении, масштабе и связности X/Y при постоянной скорости. compact output сам по себе не исправляет численную проблему.

## Gate и следующий шаг

Заранее зафиксированный gate требовал **6/6 valid и 6/6 ADE ≤ 0.25 m**. Получено 6/6 valid, но только 1/6 в допуске. Поэтому **gate не пройден**. Реальный WOMD V5 на 30 dev ID **не запускался**; holdout, closed-loop, обучение и смена модели тоже не выполнялись.

## Проверка и артефакты

`python3 scripts/validate_axis_outputs.py results/axis_compact14b_v13` passed: config/source hashes, exact synthetic messages, compact tokenizer replay, strict raw parsing, interpolation, all50 reference distances, GPU inventory и summary. Исполненный source архивирован в `experiments/archive/axis_compact14b_v1/`; все10 source hashes совпали с manifest. Outputs (6 files): `results/axis_compact14b_v13/`; проверка: `results/axis_compact14b_v13_validation.json`; SHA256: `results/axis_compact14b_v13_checksums.json`.
