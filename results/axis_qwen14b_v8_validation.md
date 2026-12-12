# Qwen2.5-14B — результат сравнения

**14B поместилась на T4 и правильно вычисляет все наблюдаемые завершённые точки, но пять из шести ответов не успели закончиться за180s.** Поэтому полноценное качество пяти движущихся траекторий при текущем протоколе ещё не установлено.

Эксперимент `axis_qwen14b_v1`, notebook `mki080902/womd-05-qwen-axis-diagnostic`, kernel145243613, Kaggle execution version8 — **COMPLETE**. Вычисления/outputs до1451.1s, полный лог с экспортом до1463.2s (24min23s). Реально две Tesla T4; модель размещена наGPU0, как7B. Peak allocated10,676,045,312bytes (10.68GB,9.94GiB), GPU0total15,636,037,632bytes. OOM не было. Model load288.82s, диск прошёл прежний32GiB guard; фактически доступно1037715042304bytes до весов.

12/12 embedded checks, pinned tokenizer replay и resource preflight прошли. Те же шесть случаев, именованные вход/выход, system/calibration messages и budgets8192/2048/180s. Все input messages, rendered prompt SHA256, canonical и named scene SHA256 **идентичны** 7B baseline `results/axis_named_input_v7/`. Менялся checkpoint/revision на Qwen2.5-14B-Instruct/NF4; tokenizer и native generation defaults совпадают.

## Формальный результат при общем лимите180s

| Случай | Статус | Полностью записанных объектов точек | Генерация,s | Последнее полностью записанное время,s |
|---|---|---:|---:|---:|
| stationary | ok, все50 точек правильны | 50 | 179.079 | 5.0 |
| forward5 | invalid_output, JSON оборван | 49 | 180.191 | 4.9 |
| forward15 | invalid_output, JSON оборван | 48 | 180.160 | 4.8 |
| left5 | invalid_output, JSON оборван | 46 | 180.145 | 4.6 |
| right5 | invalid_output, JSON оборван | 47 | 180.196 | 4.7 |
| diagonal3/4 | invalid_output, JSON оборван | 46 | 180.025 | 4.6 |

- Attempts6; valid1/6, invalid5/6. Из движущихся0/5 завершённых прогнозов. Только stationary имеет полноценные ADE/FDE=0; **геометрические метрики движущихся случаев не определены**. Нельзя сопоставлять этот ноль с общей ошибкой7B: coverage разная.
- Все пять invalid-ответов достигли мягкого max_time180s, имея922–931tokens, далеко от max_new_tokens2048. Причина наблюдаемых обрывов согласуется с временным лимитом, а не нехваткой token budget или памяти. JSON не восстанавливался, точки не дополнялись, invalid не исключались из знаменателей.
- Например, forward5 дошёл до корректной полной точки t4.9/x24.5/y0 и записал x25 для t5.0, но оборвался на ключе y. Даже такой почти завершённый ответ остаётся invalid.

## Диагностика сырого текста после запуска

Из пяти невалидных ответов отдельно прочитаны **все236 полностью записанных JSON-объектов точек**, без достраивания хвоста. Каждая точка совпадает с заданной постоянной скоростью на своём времени; число несовпадений0. Для stationary совпали все50 точек. Это дополнительная диагностика текстовых фрагментов, **не новые валидные прогнозы и не усечённые ADE/FDE**.

Начало ответов14B:

| Скорость(vx,vy),m/s | Первые три наблюдаемые XY,m |
|---|---|
| (5,0) | (0.5,0), (1,0), (1.5,0) |
| (15,0) | (1.5,0), (3,0), (4.5,0) |
| (0,5) | (0,0.5), (0,1), (0,1.5) |
| (0,−5) | (0,−0.5), (0,−1), (0,−1.5) |
| (3,4) | (0.3,0.4), (0.6,0.8), (0.9,1.2) |

В отличие от7B baseline здесь не видно10× ошибки шага времени или неверного знакаY в завершённых фрагментах. Это обнадёживает, но не устанавливает качество полной пятисекундной траектории и тем более planning наWOMD.

## Проверка и артефакты

`python3 scripts/validate_axis_outputs.py results/axis_qwen14b_v8` прошёл: config/source hashes, GPU/resource inventory,12checks,6attempts/order, exact requests/input hashes, strict parsing valid/invalid raw responses, available full scores/summary и tokenizer replay. Дополнительно проверено совпадение всех запросов с7B и все236 завершённых фрагментов по исходным временам/скоростям. Проверка фрагментов сохранена отдельно, чтобы её не принять за исправленный результат.

- Outputs6files: `results/axis_qwen14b_v8/`.
- Independent report: `results/axis_qwen14b_v8_validation.json`.
- SHA256: `results/axis_qwen14b_v8_checksums.json`.
- Fragment-only inspection: `results/axis_qwen14b_v8_partial_inspection.json`.
- Execution log: `results/axis_qwen14b_v8_execution.log`.
- Preregistration: `experiments/axis_qwen14b_v1.md`; config: `configs/axis_qwen14b_v1.json`.

Существующий config180s не менялся после результатов. Для проверки завершённых ответов14B можно предложить **отдельную** ревизию с большим временем (например240s), сохранив остальные условия; она пока не запускалась. Это будет сравнение качества с иной временной квотой, а исходный180s результат должен сохраниться.

Обучение, CoT, tools-планировщик, WOMD и holdout не использовались. Ни новый checkpoint, ни повторная генерация автоматически не запускались.
