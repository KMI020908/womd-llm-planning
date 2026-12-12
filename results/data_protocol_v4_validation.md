# Data protocol V4 — seed 67, без фильтра диагностических ID

2026-11-29. Пользователь зафиксировал упрощённый протокол и `selection_seed = 67`.

## Зафиксированная схема

| Роль | Источник | Полный проверенный пул | Выбрано |
|---|---|---:|---:|
| train | `training`, шарды `00001–00005` | 2432 | 2048 |
| dev | `validation`, шард `00001` | 309 | 256 |
| holdout | `validation`, шард `00002` | 306 | 256 |

Отбор детерминированный: SHA256(`67:role:scenario_key`), ascending. В активном `src/data/split_protocol.py` нет списка или фильтра прежних 60 диагностических ID. Остаются общие проверки источников, generation, количества, дублей и целостности manifests.

Новые manifests сформированы **локально из ранее проверенного `results/data_protocol_v3/scanned_index.jsonl`**. WOMD повторно не скачивался и не читался; Target и метрики holdout не открывались. Поколения, размеры и CRC32C источников наследуются от выполненного Kaggle-аудита V3 и проверены по его SHA256.

## Проверка

`python3 scripts/validate_protocol_outputs.py results/data_protocol_v4` прошёл: конфигурация и source, provenance исходного аудита, полный ID-only индекс, counts, отсутствие дублей/пересечений, независимый повторный отбор с seed 67, порядок и hashes всех manifests.

Полный локальный suite: **97 tests, 90 passed, 7 optional dependency skips**. Повторно прошли validator исторического `data_protocol_v3` и zero-shot outputs V9/V11/V13/V14. Их старая выборка и результаты не переписывались.

Manifest SHA256:

- train: `d6e04a2628372915247ece06a067a1e32c7b9ca8b0a7ece1d9bcb8ff779681c2`;
- dev: `ca25d4c288b7a2750294851a5788bc76f45e8081ace2fb9e3a37e25ee91c07ad`;
- holdout: `839f277ce35683b15169c04fde6e44ef6d8594051636ecc984ef6e09acc29cf2`.

Текущий общий протокол — `configs/evaluation_v2.json`; данные — `configs/data_protocol_v4.json` и `results/data_protocol_v4/`. Notebook04 локально пересобран с новым dev manifest, но **not executed**. Исторический V4/version14 использовал прежний seed `20261114`; его 30 ID и метрики остаются историческим результатом, а не оценкой нового seed-67 first30. Полные 256 dev/holdout не оценивались, обучения и closed-loop на новой выборке не было.

Машинная проверка: `results/data_protocol_v4_validation.json`; SHA256 файлов: `results/data_protocol_v4_checksums.json`.
