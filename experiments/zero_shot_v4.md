# WOMD open-loop V4: Qwen14B

Зафиксировано до запуска 2026-11-16. Статус: версия14 COMPLETE, результаты независимо проверены.

- Первые 30 ID неизменного dev manifest; CV, CTRV и LM на одних Observation/Target, одинаковых масках и горизонте 50 × 0.1s. Holdout не читается. Это ограниченная dev-оценка, не финальный benchmark.
- Qwen/Qwen2.5-14B-Instruct revision cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8, frozen NF4, GPU0 при выделении строго T4×2; минимум 32GiB свободного диска до весов.
- Именованные ego-history и t/x/y, тот же LMFE RegexParser и строгий Pydantic, что в axis_qwen14b_v1. Настоящая сцена сохраняет карту/соседей/lights; synthetic constant-velocity instruction исключена. Route/cameras отсутствуют.
- Заранее установлены input8192, output2048, soft time240s, prefill512, greedy/seed17. Время увеличено после пяти обрывов180s на синтетике; этот результат не подменяет прежний опыт и не является сравнением checkpoint при одинаковом времени.
- Один вызов на сцену; без CoT, обучения, tools, retries, ремонта, fallback. Overflow/обрывы остаются invalid и в знаменателях.
- Метрики ADE/FDE/L2 только для валидных прогнозов с явными denominators, invalid rate, coverage, latency и paired common-valid ADE. Сравнить со свежими CV/CTRV на тех же30ID, а не с прежними30validation.
- 21 автономная проверка + numeric/named tokenizer replay до весов. Каждый attempt сохраняется сразу; финальные aggregates только после всех90attempts и assert_common_attempts. Ошибка данных/инфраструктуры останавливает весь запуск без сокращения выборки.
- Локальные проверки: 87 unittest, 82 passed / 5 optional dependency skips. В Kaggle все21checks должны пройти без skips. Прежние V13 и axis14B outputs заново прошли validators после совместимого выделения hooks в FrozenTextPlanner.
- Оценка времени: до2–2.5часов с IO/моделью; не жёсткая гарантия. Квота перед запуском: 5624.2673s used из108000s, reserved0.

Конфигурация: configs/zero_shot_v4.json. Notebook04: mki080902/womd-04-emma-inspired-zero-shot, kernel144996499. Результаты появятся только после реального выполнения.

Kaggle принял единственный запуск как version14, kernel144996499. Сохранены private/Internet, GPU NvidiaTeslaT4 и закреплённый GPU image; timeout14400s. Remote source и все ячейки сверены с локальными. API-запрос versionLabel14 не поддержал поиск; использовать текущий статус без label. Не отправлять дублирующий запуск при пустом статусе/очереди.

Последующий запрос текущего статуса подтвердил **RUNNING**. Метрики ещё не получены.

Итог: LM0/30 (26timeouts240s,4prompt_overflow8192); CV/CTRV30/30. ADE/FDE CV1.856495/5.260959m, CTRV1.570411/4.664948m. 21/21checks/replays passed. См. results/zero_shot_v14_validation.md; 13outputs results/zero_shot_v14/. Новых генераций нет.
