# Проверка Dataset API в Kaggle — 2026-11-12

Приватный notebook: https://www.kaggle.com/code/mki080902/womd-01-dataset-api . **Версия 3 — COMPLETE**, CPU и Internet. Версии 1–2 были QuickSave без выполнения; Run All запущен после подтверждения пользователем подключения Google Cloud credentials.

Последовательный запуск выполнил 10 встроенных синтетических тестов, авторизацию, чтение 1024 bytes из каждого split, скачивание локальных шардов с проверкой размера и CRC32C и обработку 30 training + 30 validation сценариев.

Подтверждены:

- текущий ego-local и разделение Observation/Target/Prediction/SampleContext;
- независимость Observation от удаления или изменения future/path-полей;
- возврат валидных целевых точек в исходные глобальные координаты;
- повторяемость порядка scenario ID при повторном проходе;
- отсутствие дублей и пересечения ID в прочитанных частях training/validation;
- все 23 локальных unittest также прошли.

Источник training: первый шард, 1,224,401,591 bytes. Validation: `validation_tfexample.tfrecord-00000-of-00150`, 770,274,492 bytes. Поколения и checksum записаны в manifest. Python 3.13.18, TensorFlow 2.21.0, NumPy 2.1.3; Kaggle image тот же, что в `configs/kaggle_eda_verified.json`.

В `results/dataset_api_v3/` побайтово восстановлены четыре outputs: `protocol.json`, `run_manifest.json`, `sample_index.csv`, `observation_target.png`. Контрольные суммы — `results/dataset_api_v3_checksums.json`, полный лог — `results/dataset_api_v3_execution.log`. Копирование выполнено через существующий приватный вспомогательный script `mki080902/womd-00-output-review` (версия 4); сырые WOMD и credentials не копировались.

График Observation/Target визуально проверен: подписи читаемы, текущая поза ego отмечена, будущая GT-траектория показана отдельно от входа. Matplotlib сообщает, что изменяет X-пределы ради равного масштаба осей; это не ошибка вычислений. Во входном рисунке показаны точки карты в радиусе 80 m, сам Observation хранит всю доступную карту с маской.

Выборка диагностическая: первые 30 записей первого шарда каждого официального split. Она не доказывает отсутствие пересечений во всём WOMD и не является репрезентативным benchmark. Отдельный holdout ещё не определён. Модели не запускались, метрики планирования не получены. Вводный текст сохранённой версии описывает статус подготовки до запуска; фактический итог подтверждён execution log и manifest этого отчёта.

Следующий этап — общий open-loop протокол и CV/CTRV; обучение LM пока не начинается.
