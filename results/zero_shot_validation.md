# EMMA-inspired zero-shot: проверка первого запуска

**Kaggle версия 9 — COMPLETE**, notebook `144996499`:
https://www.kaggle.com/code/mki080902/womd-04-emma-inspired-zero-shot .
Выполнено 2026-11-14. Инфраструктура работает; контракт выхода LM не выполнен в 3/3 случаях.
Это smoke на первых трёх закреплённых dev ID, не benchmark и не официальный test.

## Результат на одинаковых сценариях

| Метод | Попытки | Валидные прогнозы | ADE, m | FDE @5s, m |
|---|---:|---:|---:|---:|
| CV | 3 | 3 | 1.311822 | 3.317481 |
| CTRV | 3 | 3 | 1.408271 | 3.651017 |
| Qwen zero-shot | 3 | 0 | Не определена | Не определена |

У всех методов одни ID, source locators, Target masks и временная сетка 0.1..5 s.
Во всех трёх сценариях валидны 50 target-точек; наблюдаемых lights в радиусе входа нет. Все 9 попыток сохранены;
invalid rate LM = 3/3, geometric coverage = 0/3, парных ADE с LM нет.
Оценить геометрическое качество LM по принятому контракту пока нельзя.

## Что именно не получилось у LM

| ID, начало | Точек в ответе | Markdown fences | Причина strict parser | Время planner call |
|---|---:|---|---|---:|
| e89ef06ad2c3 | 62 | Нет | wrong_horizon | 153.614 s |
| dadd7326f5c7 | 64 | Да | JSONDecodeError | 149.779 s |
| 252d45c78762 | 11 | Да | JSONDecodeError | 33.676 s |

Требование — ровно 50 XY в одном JSON object без Markdown.
Для диагностики количества точек у двух ответов просмотрено содержимое code fences;
в scored predictions ответы остались invalid. Никаких обрезаний до 50, дополнения,
интерполяции, замены на CV или повторных генераций не было.

Prompt tokens: 7053 / 7237 / 7070 при лимите 8192.
Generated tokens: 899 / 847 / 158 при лимите 1024.
Время генерации ниже soft limit 180 s во всех случаях.
Ошибки этих ответов не вызваны переполнением prompt, лимитом output tokens или временем.
Третий ответ повторяет 11-точечную структуру, но причина поведения модели не установлена.
Не следует делать вывод, что LM принципиально не может планировать: здесь проверен один
prompt, одна quantized модель и три dev-сценария; пока не выполнен даже output contract.

## Реально измеренные ресурсы

- Полный Run All: около **10 минут** (≈606 s по логу).
- Загрузка модели: **123.866 s**; сумма трёх LM planner calls — около 337.1 s.
- Median LM planner latency: **149.779 s**. Includes serialization/tokenization/generation/decode;
  excludes data IO, model load и scoring. Это offline inference, не real-time управление.
- Выбран Kaggle **GPU T4 ×2**; текущий код размещает модель на **GPU 0**.
- Peak GPU allocated: 6,414,591,488 bytes (**5.97 GiB**); reserved: 7,203,717,120 bytes (**6.71 GiB**).
- Qwen2.5-7B-Instruct, revision `a09a35458c702b33eeacc393d103063234e8bc28`, frozen NF4,
  greedy, `prefill_chunk_size=512`, `logits_to_keep=1`. Обучения нет.
- Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, TensorFlow 2.21.0,
  transformers 4.57.1, accelerate 1.11.0, bitsandbytes 0.48.2, huggingface-hub 0.36.0.
  Версии/образ закреплены в `configs/kaggle_zero_shot_verified.json`.

## Проверка и сохранение

Все 67 локальных unittest прошли. В реальном Kaggle прошли 9 встроенных тестов,
DNS/pinned-package preflight, GCS metadata/1 KB probe/CRC32C и проверка точных ID.
9 outputs сохранены в `results/zero_shot_v9/`; hashes — `results/zero_shot_v9_checksums.json`;
лог — `results/zero_shot_v9_execution.log`, metadata — `results/zero_shot_v9_metadata.json`.

```sh
python3 scripts/validate_zero_shot_outputs.py results/zero_shot_v9
```

Локально независимо подтверждены config/source hashes, первые три ID полного dev manifest,
локаторы, общие attempts/order/target mask hashes, CSV aggregates и paired coverage,
prediction status и повторный strict parsing исходных LM responses.
Per-scenario distances заново не пересчитывались: raw Target не экспортировался.
Поле `status: not executed` в config — сохранённое preregistration, не фактическое состояние;
успешное исполнение подтверждают run manifest/лог/этот отчёт. Исполненный config не переписывать.

Для передачи outputs использован временный приватный CPU script
`mki080902/womd-output-export-temporary`, версия 1, kernel `145011121` (COMPLETE).
Это только транспорт 9 готовых файлов; raw WOMD, Target, prompts и credentials не копировались.
Пакет проверен по SHA256 `6cb8aaa5b4d8061625291c1c97e0ed7ed6c5ccc887fc8c25816360d4e496b66b`.
Script больше не нужен и может быть удалён; локальные результаты сохранятся.

## Предыдущий сбой и следующий шаг

Версия 8 реально работала на T4, загрузила данные/модель и прошла короткий warmup,
но длинный prompt упал в SDPA с NVML assertion CUDA allocator. После этого включён
штатный chunked prefill с полным KV-cache. Версия 9 завершилась без runtime-ошибок.
Prompt/модель/ID не менялись; порядок GPU вычислений может давать численные различия.
Подробности изменения — `configs/zero_shot_v1.json: runtime_amendment` и лог версии 8.

Следующий шаг — отдельная ревизия zero-shot output protocol на dev: обеспечить ровно
50 точек и чистый JSON, сохранив первоначальный результат как 3/3 invalid. Не считать
обрезание/дополнение ответов исправлением модели. До этого не расходовать бюджет на
полные 256 dev и closed-loop. Holdout не читался; обучение не проводилось.
