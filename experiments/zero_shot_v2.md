# Zero-shot V2: готовый structured output

Статус: **COMPLETE, Kaggle версия 11**. Исходный V1: `results/zero_shot_v9/`, LM valid=0/3.
V2 и независимая проверка: `results/zero_shot_v11/` и `results/zero_shot_v11_validation.md`.
Цель V2 — исправить соблюдение формата готовыми средствами, без обучения и ремонта ответов.

## Минимальное изменение

1. `TrajectoryOutput` — класс Pydantic: единственный обязательный `waypoints`, ровно 100 чисел в порядке x,y для 50 точек; extras и coercion запрещены. После проверки плоский массив детерминированно собирается обратно в 50 пар для общей метрики.
2. `LM Format Enforcer 0.11.3` получает JSON Schema этого класса.
3. Его готовый `prefix_allowed_tokens_fn` передаётся прямо в существующий `Transformers.generate()`.

Модель/revision, NF4, scene input, chunked prefill=512, budgets и первые 3 dev ID
сохранены. На этих же ID снова считаются CV/CTRV. Изменены ограничение допустимых токенов
и инструкция формата выхода: вместо вложенных пар — один чередующийся список координат.
LangChain, свой decoder, retries, cropping/interpolation ответов не нужны.
Пакеты добавлены: lm-format-enforcer==0.11.3 и pydantic==2.12.3.

Tokenizer prefix tree строится один раз при загрузке модели; parser создаётся заново
на каждый прогноз. CPU preflight показал, что LMFE 0.11.3 не доходит до конца корректного
вложенного массива из 50 XY, даже при явном `maxItems`. Плоская схема из 100 чисел прошла
точный character parser и Qwen tokenizer replay. Основной inference loop, cache,
quantization и controller сохраняются.
Схема гарантирует только структуру завершённого ответа; исчерпание времени/tokens
по-прежнему даёт invalid. Физическая корректность/точность траектории схемой не обеспечивается.

## Проверки до дорогой части

В Kaggle до данных/весов выполнены 12/12 автономных тестов. Локальный zero-shot suite:
12 прошли, 2 optional runtime-проверки пропущены без Pydantic/LMFE. На CPU прошёл replay
всех 404 токенов валидного ответа через закреплённый Qwen tokenizer; EOS был разрешён.
Полный путь с реальной Qwen/4-bit/chunked prefill проверен в GPU smoke.

Оригинальные V1 source сохранены в `experiments/archive/zero_shot_v1/`; V1 config и
артефакты не переписаны. Валидатор поддерживает оба явно закреплённых эксперимента.
Holdout не используется; библиотечные гарантии проверяются до расчёта LM.

## Источники выбора

- [LM Format Enforcer: Transformers integration](https://github.com/noamgat/lm-format-enforcer/blob/v0.11.3/lmformatenforcer/integrations/transformers.py): стандартный prefix hook, без замены generation loop.
- [JSON Schema parser, minItems/maxItems](https://github.com/noamgat/lm-format-enforcer/blob/v0.11.3/lmformatenforcer/jsonschemaparser.py): проверена реализация границ длины массива.
- [Документация и пример с классом Pydantic](https://github.com/noamgat/lm-format-enforcer): готовый подход; MIT, Python 3.13 указан в [PyPI metadata](https://pypi.org/project/lm-format-enforcer/0.11.3/).

## Итог smoke

На трёх общих dev ID V2 выдал 3/3 валидных ответа: ADE=14.716192 m, FDE@5s=29.690147 m,
median planner latency=99.463 s. На тех же сценариях CV: ADE/FDE=1.311822/3.317481 m;
CTRV: 1.408271/3.651017 m. V2 исправил 0/3 format-valid V1, но его геометрические ошибки
выше обоих базовых методов. Первые две траектории — 50 раз `[0,0]`, у третьей `y=0`
на всех точках, а `x` растёт лишь от 0 до 0.98 m. Формат валиден, но эти ответы не
являются полезными планами. Smoke из трёх сценариев не является benchmark.
Валидация проверила девять attempts, общие ID/masks, агрегации, пары, raw-ответы и хеши.
Raw WOMD target локально не скачивался, поэтому расстояния отдельных сценариев заново
не вычислялись. Training, holdout и closed-loop не запускались.
