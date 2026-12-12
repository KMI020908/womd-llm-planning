# EMMA-inspired zero-shot V1

Статус: **Kaggle версия 9 COMPLETE**. Все 3 LM ответа invalid по формату/числу точек;
реальные результаты и ресурсный профиль — `results/zero_shot_validation.md`. Код/конфигурация
этого запуска сохранены без подмены результатов. 67 локальных и 9 встроенных Kaggle тестов прошли.
Обучение отсутствует. Начальный эксперимент — smoke на 3 общих dev ID, не benchmark.

## Что подтверждено источниками

- [EMMA, §2.1](https://arxiv.org/html/2410.23262): camera videos + ego history + navigation intent → текстовые координаты будущей ego trajectory. Gemini **дообучается на driving logs**. Статья не подтверждает, что произвольная готовая LM без обучения получит такие же результаты.
- [Официальная страница](https://waymo.com/research/emma/) и [описание Waymo](https://waymo.com/blog/2024/10/introducing-emma/): EMMA основана на Gemini и trained/fine-tuned для вождения. На просмотренных официальных страницах не найден готовый checkpoint/inference для скачивания. Это результат проверки этих источников, не доказательство отсутствия любого релиза в интернете.
- [OpenEMMA](https://github.com/taco-group/OpenEMMA), [статья](https://arxiv.org/html/2412.15208v1): сторонний проект, не веса Waymo. Использует готовые VLM, камеры nuScenes, intermediate speed/curvature и reasoning. В числе моделей — Qwen2-VL-7B, а не выбранная нами текстовая Qwen2.5. Код OpenEMMA не переносился; не заявляем его воспроизведение.
- [Qwen2.5-7B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct): открытая instruction-tuned текстовая модель, 7.61B параметров, structured/JSON output поддерживается как общая способность, не гарантия качества planning.
- [HF model metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct): публичная ungated модель, Apache-2.0, revision `a09a35458c702b33eeacc393d103063234e8bc28`. Проверено 2026-11-14.
- [Map types закреплённого Waymax](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/roadgraph.py) и [traffic-signal enum WOMD](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/map.proto): значения, использованные в prompt. Неизвестные типы не выдумываются.

## Что переносим и что меняем

| Компонент | EMMA | Наша первая проверка |
|---|---|---|
| Контекст | Камеры, ego history, route intent | Структурированные ego/agents/map/lights из Observation; камер и подтверждённого route нет |
| Числовой интерфейс | Числа в тексте | Числа в компактном JSON внутри prompt |
| Выход | Текст будущих координат | Строгий JSON: 50 ego-local XY, 0.1..5 s |
| Веса | Gemini после driving fine-tuning | Qwen2.5-7B-Instruct, frozen, без нашего fine-tuning/adapter |
| Reasoning | Отдельные варианты R1–R4 | Начальный direct-output вариант без CoT; это не полная EMMA |
| Управление | Waypoints → vehicle control | Наш общий уже проверенный controller; closed-loop после open-loop smoke |

Выбор Qwen — проектное решение ради открытых фиксируемых весов, отсутствия платного API
и ожидаемой выполнимости в Kaggle. Это не утверждение о лучшей LM или достаточном качестве.
Доступность и исполнение на T4 подтверждены версией 9; корректный 50-точечный выход пока не получен. NF4 меняет численное представление
весов; замороженная quantized модель не тождественна full-precision модели.

## Вход и ограничения размера

`scene_text` принимает только Observation. Scenario ID, Target, глобальная поза evaluator,
full-log metadata и route/path не передаются. Последствия изменения future/ID/route
проверены тестом. Все состояния в текущем ego-local frame; метры, m/s, радианы.

- Ego: все 11 состояний от −1 до 0 s, позиции/скорости/углы/размеры.
- Соседи: до 16 наблюдавшихся в истории слотов в радиусе 100 m, по расстоянию последнего наблюдения; tie по индексу слота. Состояния в −1/−0.5/0 s, остальные исторические точки опущены.
- Карта: до 96 ближайших валидных точек в радиусе 100 m; одна точка на 2 m ячейку для каждого feature ID/type. Направления и categorical ID сохраняются. Порядок не трактуется как connectivity.
- Светофоры: до 8 наблюдавшихся слотов в радиусе 100 m, история −1/−0.5/0 s. Lane IDs остаются time-dependent.
- Invalid states — `null`, не наблюдаемые нули. Округление до 2 знаков. Число исходных и оставленных элементов входит в диагностику.

Это lossy compression разрешённых признаков. Не обещаем сохранить всю геометрию,
особенно длинный путь на высокой скорости. Политика фиксируется до запуска, не зависит
от target/качества CV/CTRV. При prompt >8192 tokens — invalid output, без скрытого truncation.

## Генерация, оценка и первый запуск

Конфигурация: `configs/zero_shot_v1.json`; общий протокол: `configs/evaluation_v1.json`.
4-bit NF4, float16 compute, GPU 0, greedy, seed 17, max_new_tokens=1024.
`max_time=180 s` — мягкое ограничение Hugging Face, один forward может выйти за него.
Без training, trajectory demonstrations, повторов, исправления ответа и baseline fallback.
Неизвестно, входил ли публичный WOMD в pretraining выбранной модели.

Сначала тесты → GCS metadata и 1 KB probe → локальный шард/CRC32C → точные ID → модель.
TensorFlow использует CPU, GPU остаётся PyTorch. До скачивания модели проверяются CUDA
и свободное место. Пакетные версии предложены и закреплены в notebook, и совместимость
подтверждена версией 9 на T4, см. `configs/kaggle_zero_shot_verified.json`. GPU image/torch/CUDA, память и токены записываются после выполнения.

Для smoke: первые три ID неизменного dev manifest. **Все три метода получают ровно эти
три сценария с одинаковыми masks/time grid**, один и тот же sample. CV/CTRV рассчитываются
заново; исторические 30+30 aggregates не подставляются. Это 9 попыток, не 256×3.
Holdout ID/records не встроены и не читаются. Три materialized sample проверяются до LM;
ошибка source/Observation/Target прерывает весь запуск без публикации неполного сравнения.

Parser принимает только один JSON object с ключом `waypoints` и 50 парами конечных чисел.
Fences, strings, bool, NaN/Inf, дубли keys, extra fields и частичный ответ — invalid.
Выход не обрезается по допустимой геометрии: большие конечные ошибки остаются ошибками.
В attempts сохраняются invalid outputs, prompt overflow и исчерпание generation budget.
OOM/ошибки реализации прерывают запуск; они не выдаются за качество модели.

Метрики — существующие ADE/FDE/L2 и invalid rate с coverage, плюс paired differences
по общим валидным ответам с числом всех/валидных пар. Latency включает один planner call
(serialization/tokenization/generation/decode), исключает data IO, model load и scoring.
Warmup — посторонний текст, вне таймера. Старые repeated-call CPU latency несопоставимы напрямую.

Outputs в `/kaggle/working/zero_shot_outputs/`: metrics CSV, paired coverage,
сгенерированные responses/predictions, конфигурации, dev manifest и run manifest.
Raw scene prompts, Target, credentials и исходный шард не экспортируются.
Артефакты приватные; публикация требует отдельной проверки условий WOMD.

После smoke анализировать работоспособность, token coverage/parse failures и стоимость.
Перед переходом к общей оценке 256 dev зафиксировать ревизию; holdout оставить до окончательной
фиксации модели/prompt/parser. Полный dev, holdout и closed-loop ещё не выполнены.

## Уточнение исполнения после первого GPU запуска

Версия 8 подтвердила DNS, установку pins, 9 тестов, данные/ID и загрузку frozen-модели
на T4; затем SDPA длинного входа упал с NVML assertion в CUDA allocator. Warmup прошёл,
планировочная LM trajectory не получена. Лог: `results/zero_shot_v8_execution.log`.
В версии 9 применён штатный chunked prefill=512 и logits_to_keep=1, с полным KV-cache,
без сокращения входа/выхода или изменения модели/ID. Возможны численные различия
из-за порядка GPU вычислений; параметры и source закрепляются в run manifest.
Реализация проверена по [Transformers v4.57.1 generation utils](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py).
