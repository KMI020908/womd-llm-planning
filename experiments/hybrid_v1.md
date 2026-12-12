# Hybrid Qwen14B speed/curvature V1 — preregistration

Зафиксировано перед реализацией и запуском 2026-11-29 по команде пользователя. Статус: **not executed**.

## Алгоритм

- Frozen Qwen2.5-14B-Instruct, прежняя revision, NF4, named scene input и greedy decoding. Модель/API/budgets не меняются.
- LLM возвращает один строгий JSON с двумя числами: `speed_mps >= 0` и знаковый `curvature_1pm`. Значения постоянны на всём пятисекундном горизонте. Никаких XY, timestamps, CoT, retry, repair или fallback.
- Детерминированный генератор получает начальную позицию и направление только из `Observation`: направление текущего вектора скорости, а при нулевой скорости — текущий heading корпуса.
- Генератор использует $\omega = v\kappa$ и существующую устойчивую CTRV-интеграцию, создавая ровно 50 ego-local XY на сетке 0.1–5.0 s. При $\kappa=0$ получается прямая; при $v=0$ — стоянка. Никакого clipping или подбора параметров по Target.
- При совпадении $v$ с текущей измеренной скоростью и $\kappa=\omega_{CTRV}/v$ генератор математически совпадает с CTRV. LLM не получает это значение как готовый ответ и не вызывает CTRV.

## Synthetic gate

Те же шесть noiseless constant-velocity случаев, что у compact14B. Промпт сообщает только правило постоянной скорости и не содержит готового численного ответа. До весов — автономные тесты и tokenizer replay полного JSON/EOS.

Gate: **6/6 valid и 6/6 ADE <= 0.25 m**, один вызов на случай. Любой invalid, timeout, token-limit или превышение допуска проваливает gate. При провале реальный WOMD не запускать. Результаты не преобразуются перестановкой осей или repair.

## Real dev после прохождения gate

- Первые 30 ID `results/data_protocol_v4/dev_manifest.jsonl`, seed 67; CV, CTRV и hybrid на одних Observation/Target и masks.
- Те же input8192/output2048/soft time240s и две T4 для реального запуска; prompt overflow остаётся invalid без truncation.
- Acceptance: **30/30 valid, ноль overflow/timeout/token-limit, ADE и FDE@5s <= 1.25 × CTRV** на тех же 30 ID.
- Все 90 attempts сохраняются. Не исключать failures из знаменателей. Holdout, обучение и closed-loop на этом этапе не выполнять.

Synthetic config: `configs/axis_hybrid14b_v1.json`. Реальный config будет `configs/zero_shot_v6.json`; он не считается выполненным до подтверждённого Kaggle COMPLETE и независимой проверки outputs.
