# Hybrid speed/curvature synthetic gate — version 17 COMPLETE

Notebook05 `mki080902/womd-05-qwen-axis-diagnostic`, kernel `145243613`, execution **version 17 — COMPLETE** на двух Tesla T4. Version 15 завершилась ERROR до весов из-за Missing name в собранном ноутбуке (`named_axis_messages`, `_rotation_integrals`, `replace`); version 16 была QuickSave. Модель, prompt, config, decoder и generation budgets между 16 и 17 не менялись.

## Gate

| Проверка | Результат |
|---|---:|
| Embedded tests | **16/16**, без skips |
| Hybrid tokenizer replay | passed, EOS разрешён; 19/23 output tokens |
| Полные валидные ответы | **6/6** |
| Траектории в допуске ADE ≤ 0.25 m | **6/6** |
| Moving cases в допуске | **5/5** |
| Timeout/overflow/token-limit | 0 |
| Реальные T4 | 2, модель на GPU0 |
| Peak allocated | 10.49 GB |
| Model load | 295.22 s |
| Generation на случай | 6.52–6.81 s |

| Случай | Ожидаемая последняя точка, m | Ответ генератора, m | ADE, m |
|---|---|---|---:|
| stationary | (0, 0) | (0, 0) | 0 |
| forward_5 | (25, 0) | (25, 0) | 0 |
| forward_15 | (75, 0) | (75, 0) | около 0 |
| left_5 | (0, 25) | (0, 25) | 0 |
| right_5 | (0, −25) | (0, −25) | 0 |
| diagonal_3_4 | (15, 20) | (15, 20) | около 0 |

LLM выдала только два числа на случай; остальные 50 XY построены детерминированным интегратором. Никаких repair, fallback или подмены ответа не было. Gate **пройден**.

## Проверка и артефакты

`python3 scripts/validate_axis_outputs.py results/axis_hybrid14b_v17` прошёл: config/source hashes, точные synthetic requests, tokenizer replay, strict parsing, интеграция, все 50 точек, GPU inventory и summary. Source архивирован в `experiments/archive/axis_hybrid14b_v1/`; hashes совпали с manifest. Outputs: `results/axis_hybrid14b_v17/`; validation JSON/checksums/log рядом.

Следующий шаг — реальный V6 на первых 30 dev ID seed `67`. Он не является доказательством качества на всех 256 dev или holdout.
