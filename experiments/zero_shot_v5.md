# WOMD open-loop V5: Qwen14B with compact support-point output

Зафиксировано до запуска 2026-11-29. Статус: **not executed**.

- Первые30 ID dev manifest с фиксированным seed67 (`shared_evaluation_v2`); CV, CTRV и LM на одних Observation/Target, масках и горизонте50×0.1s. Это новая выборка относительно исторического V4 manifest. Holdout и closed-loop не выполняются.
- Qwen2.5-14B-Instruct revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`, frozen NF4, GPU0 при строго двух T4. Модель/revision, input8192/output2048/soft time240s, prefill512, greedy/seed17 и весь V4 scene input сохранены.
- Единственное функциональное изменение: вместо50 объектов `t/x/y` LLM выдаёт плоский массив из20 чисел — десять абсолютных XY в текущем ego frame на сетке0.5,1.0,...,5.0s. Времена не генерируются.
- Полный строго провалидированный массив детерминированно интерполируется от текущего `(0,0)` на общую сетку50×0.1s. Это заранее объявленный decoder, не исправление ответа. Неполный JSON, неверное число координат, timeout и token limit остаются invalid без retry/repair/fallback.
- Десять опорных точек выбраны до LLM-результатов: шаг0.5s совпадает существующему replanning interval и сохраняет больше деталей поворота, чем1s. Пять и десять точек дополнительно сравниваются только по representation-only ADE/FDE относительно dev Target. Target не передаётся planner; выбор после LLM-ответов не меняется.
- Prompt overflow остаётся возможным: сцены и input budget прежние, хотя более короткая system instruction может изменить полное число токенов. Ни одна сцена не удаляется и не усекается.
- Перед весами:30 автономных проверок без skips, numeric replay и compact tokenizer replay/EOS. Каждый attempt сохраняется сразу; агрегаты публикуются только после всех90attempts и общих проверок ID/masks.
- Dev acceptance gate:30/30 полных валидных прогнозов, ноль overflow/timeout/token-limit, ADE и FDE@5s не выше1.25× соответствующего среднего CTRV на тех же30 ID. Это проектный порог, не результат статьи и не финальный benchmark.
- Сохраняются coverage, ADE/FDE/L2, latency, failure reasons, representation diagnostics, acceptance result, code/config hashes и ресурсы. Новый input serializer, модель, API или budgets этой ревизией не меняются.

Конфигурация: `configs/zero_shot_v5.json`. Notebook04: `mki080902/womd-04-emma-inspired-zero-shot`, kernel144996499. Сначала синтетическая ревизия `axis_compact14b_v1`; любой фактический запуск фиксируется здесь только после подтверждения Kaggle.
