# Qwen14B compact-output synthetic gate

Зафиксировано до запуска 2026-11-29. Статус: **Kaggle execution version 13 COMPLETE**, gate не пройден; подробности — `results/axis_compact14b_v13_validation.md`. Версия 10 была отменена, версия 11 ERROR до модели из-за двух embedded-тестов, версия 12 QuickSave, версия 13 запущена с исправленными тестами; модель/prompt/config/decoder не менялись.

- Те же шесть искусственных случаев и точная constant-velocity calibration, что `axis_qwen14b_v1` / Kaggle version8.
- Тот же Qwen2.5-14B-Instruct exact revision, NF4, named ego input, system/calibration instruction, greedy, seed17 и budgets input8192/output2048/soft time180s.
- Меняется только выход: десять плоских XY support pairs на0.5..5.0s вместо50 объектов `t/x/y`. Полный ответ линейно декодируется в50 точек, затем прежний scorer оценивает все50 времён с допускомADE≤0.25m.
- Правильная траектория не показывается модели. Частичный ответ не интерполируется и не получает partial-horizon метрики.
- До весов:19 embedded checks без skips, pinned compact tokenizer replay/EOS, две реальные T4 и disk/resource preflight. Сохраняются все сырые ответы, время, токены, GPU memory, config/source hashes.
- Gate для перехода к реальному V5:6/6 полных валидных ответов и6/6 траекторий в прежнем допускеADE≤0.25m. При непрохождении реальный30-сценарный запуск не отправлять; сначала сообщить synthetic failure.
- Успех этой проверки не доказывает WOMD planning. Он только проверяет, может ли выбранная14B завершить компактный формат и сохранить постоянную скорость/знаки/масштаб времени.

Config: `configs/axis_compact14b_v1.json`. Notebook05: `mki080902/womd-05-qwen-axis-diagnostic`, kernel145243613. WOMD/credentials/training/holdout не используются.
