"""Build a standalone Kaggle open-loop benchmark from tested modules and fixed config."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def embedded_module(path: str) -> str:
    """Reuse notebook globals in place of repository-local imports."""
    source = (ROOT / path).read_text()
    return "\n".join(line for line in source.splitlines() if not line.startswith("from src.")) + "\n"


def build_notebook() -> None:
    """Keep data access consistent with the already executed Dataset API notebook."""
    previous = json.loads((ROOT / "notebooks/01_dataset_api.ipynb").read_text())
    cells = []

    def add(kind: str, source: str, hidden: bool = False) -> None:
        cell = {"cell_type": kind, "id": f"baseline-{len(cells):02}", "metadata": {},
                "source": source.lstrip("\n").splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if hidden:
                cell["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(cell)

    add("markdown", """
# 02 · Первые планировщики: CV и CTRV, open-loop

Dataset API уже проверен. Теперь используем его для **первых прогнозов движения ego без обучения**.
Каждый метод получает только Observation и выдаёт 50 ego-local точек на горизонте 5 s.
Сравниваем их с Target на одних и тех же сценариях и масках.

Это **open-loop**: автомобиль в симуляторе пока не перемещаем, прогноз строится один раз из текущего момента.
Waymax понадобится в следующем closed-loop этапе с общим контроллером. Здесь ошибки удобно проверить напрямую по записанной траектории WOMD.

**Перед запуском:** CPU + Internet. Подключите Google Cloud credentials кнопкой в редакторе нового Kaggle notebook и сообщите Codex, что готово.
Сначала проверяем 1 KB, затем по одному training/validation-шарду (около 2 GB суммарно) в `/tmp/womd`.
Сырые данные и credentials не сохраняются в outputs. Все функции встроены; репозиторий загружать не нужно.

Код проверен в Kaggle: **версия 2 — COMPLETE**. Результаты: `results/open_loop_v2/`. Редакционные правки пояснений не являются новым выполнением.
""")
    add("markdown", """
## 1. Какая разница между методами?

**CV (constant velocity):** сохраняем текущий вектор скорости ego. Через t секунд положение меняется на `velocity × t`.
Автомобиль продолжает двигаться прямо с той же скоростью, даже если впереди поворот или препятствие.

**CTRV (constant turn rate and velocity):** скорость по величине постоянна, а её направление поворачивается с постоянной угловой скоростью.
Угловую скорость оцениваем линейной регрессией `bbox_yaw` по валидным точкам истории от −1 до 0 s, предварительно устраняя скачки через ±π.
Используем номинальную сетку времени Dataset API. Скорость поворота не обрезаем и не подбираем по будущему.

Наша конкретная реализация вращает **текущий измеренный вектор скорости**, сохраняя его исходный угол относительно корпуса.
Это явно зафиксированный вариант CTRV: при нулевой скорости поворота он совпадает с CV, в том числе при движении назад.
Если валидных состояний для оценки угловой скорости меньше двух, используем нулевую скорость поворота и отмечаем fallback к CV.
На стоянке нулевой вектор скорости остаётся нулевым. Постоянство скорости и поворота — упрощение, не обещание физически правильного поведения.

Оба метода используют только ego. Данные соседей, карты и сигналов доступны в Observation, но эти простые baselines их пока не учитывают.
""")
    add("code", "".join(previous["cells"][2]["source"]))
    imports = "".join(previous["cells"][3]["source"])
    imports = imports.replace("asdict, fields, FrozenInstanceError", "asdict, fields, FrozenInstanceError, replace")
    imports = imports.replace("N_PER_SPLIT = 30\n", "")
    imports = imports.replace("dataset_api_outputs", "open_loop_outputs")
    imports = imports.replace('print("CPU Dataset API; Python"', 'print("CPU open-loop; Python"')
    add("code", imports)
    config = json.loads((ROOT / "configs/open_loop_v0.json").read_text())
    paths = ("src/data/womd_dataset.py", "src/models/kinematic.py", "src/evaluation/open_loop.py")
    hashes = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}
    add("code", "EXPERIMENT = json.loads(" + repr(json.dumps(config, ensure_ascii=False)) + ")\n"
        + "CODE_SHA256 = " + repr(hashes) + "\n"
        + "N_PER_SPLIT = EXPERIMENT['n_per_split']\n")
    add("markdown", """
## 2. Код и проверки до скачивания

Свёрнутые ячейки содержат тот же Dataset API, два небольших planner и общую оценку.
Тесты проверяют прямую, окружность с поворотом в обе стороны, переход угла через ±π, нулевую/малую угловую скорость,
неполную историю и ручные примеры ошибок с valid-mask. Изменение будущего не должно менять прогноз.
""")
    for path in paths:
        add("code", embedded_module(path), hidden=True)
    dataset_tests = (ROOT / "tests/test_womd_dataset.py").read_text()
    first = dataset_tests[dataset_tests.index("def example_features"):dataset_tests.index("class DatasetNotebookTests")]
    baseline_tests = (ROOT / "tests/test_open_loop.py").read_text()
    second = baseline_tests[baseline_tests.index("def motion_observation"):baseline_tests.index("class BaselineNotebookTests")]
    add("code", "api = SimpleNamespace(**globals())\n\n" + first + second + """
suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                           for cls in [ObservationTests, TargetAndLoaderTests, KinematicTests, MetricTests])
test_result = unittest.TextTestRunner(verbosity=2).run(suite)
assert test_result.wasSuccessful(), "Сначала исправьте тесты"
CONFIG = ProtocolConfig(future_steps=EXPERIMENT["future_steps"])
""", hidden=True)
    add("markdown", """
## 3. Что и на каких данных считаем?

Используем **те же первые 30 training и 30 validation сценариев**, что в проверенном Dataset API.
Поколения GCS-объектов и хеш порядка scenario ID закреплены до запуска в конфигурации.
Validation — основная диагностическая таблица, training — дополнительная проверка. Это небольшая неслучайная выборка,
которую мы уже просматривали; **она не является финальным test/holdout или репрезентативным benchmark**.
Настройки методов фиксированы без подбора по этим траекториям. Эта диагностика не заменяет сравнение с zero-shot на общей новой выборке.

| Метрика | Смысл |
|---|---|
| ADE, m | Среднее расстояние между прогнозом и Target по валидным точкам сценария |
| L2 @1/3/5 s, m | Расстояние точно в указанный момент; при invalid Target этой точки значение отсутствует |
| FDE @5 s, m | Здесь совпадает с L2 @5 s; не заменяем отсутствующую точку последней доступной |
| Invalid output rate | Доля невалидных прогнозов среди всех попыток; такие прогнозы не получают нулевую ошибку |
| Latency, ms | Только вызов planner: после 1 warmup медиана 5 вызовов; без загрузки и подготовки данных |

Сначала считаем ошибки каждого сценария, затем усредняем с одинаковым весом сценариев.
Для каждой метрики публикуем её собственное число доступных сценариев (`*_n`). Невалидные прогнозы остаются в знаменателе invalid rate;
геометрические ошибки для них отсутствуют, поэтому средние ошибки всегда читаем вместе с invalid rate.
Медиана и p95 latency по сценариям — показатели данного CPU-запуска, а не гарантия реального времени.
""")
    auth = "".join(previous["cells"][10]["source"])
    # Use exactly the pinned generation rather than whichever object is currently latest.
    start = auth.index('for split in ("training", "validation"):')
    auth = auth[:start] + """
for split, expected in EXPERIMENT["sources"].items():
    blob = storage_client.bucket(BUCKET).blob(expected["object"], generation=int(expected["generation"]))
    blob.reload()
    assert int(blob.size) == expected["bytes"] and blob.crc32c == expected["crc32c"]
    assert len(blob.download_as_bytes(start=0, end=1023)) == 1024
    blobs[split] = blob
    source_info[split] = expected.copy()
    print(split, ": pinned generation; 1024 bytes probe OK")
"""
    add("code", auth)
    add("code", "".join(previous["cells"][11]["source"]))
    add("markdown", """
## 4. Один сценарий — два прогноза и одна цель

Загрузчик потоковый: не держим весь шард или все Observation в памяти.
На каждом сценарии оба метода получают один и тот же Observation. Только evaluator обращается к Target.
Порядок методов для измерения времени чередуем; CTRV fallback и оценку угловой скорости сохраняем отдельно от метрик.
""")
    add("code", """
evaluation_start = time.perf_counter()
planners = {"cv": predict_cv, "ctrv": predict_ctrv}
rows, examples, keys_by_split = [], [], {}
for split, path in local_files.items():
    keys = []
    for sample in iter_samples(iter_tfrecord_features(str(path), N_PER_SPLIT), split, CONFIG):
        ctx, obs = sample.context, sample.observation
        keys.append(ctx.scenario_key)
        turn = estimate_turn_rate(obs)
        order = ("cv", "ctrv") if ctx.record_index % 2 == 0 else ("ctrv", "cv")
        predictions = {}
        for model_id in order:
            row, prediction = evaluate_sample(sample, model_id, planners[model_id],
                timing_repeats=EXPERIMENT["latency"]["timed_calls_per_sample_model"])
            row.update(turn_rate_rad_s=turn.radians_per_second if model_id == "ctrv" else None,
                       turn_history_points=turn.valid_history_points if model_id == "ctrv" else None,
                       fallback_to_cv=turn.fallback_to_cv if model_id == "ctrv" else False)
            rows.append(row)
            predictions[model_id] = prediction
        if split == "validation" and ctx.record_index < 3:
            examples.append((ctx.record_index, obs, sample.target, predictions))
    assert len(keys) == N_PER_SPLIT
    ordered_hash = hashlib.sha256("\\n".join(keys).encode()).hexdigest()
    assert ordered_hash == EXPERIMENT["expected_ordered_id_sha256"][split], "Выборка отличается от Dataset API"
    keys_by_split[split] = keys
    print(split, ":", len(keys), "identical paired attempts; ordered IDs match Dataset API")
assert_disjoint_splits(keys_by_split["training"], keys_by_split["validation"])
evaluation_wall_s = time.perf_counter() - evaluation_start
metrics = pd.DataFrame(rows).sort_values(["split", "record_index", "model_id"])
aggregate = pd.DataFrame(summarize_rows(rows))
paired = pd.DataFrame(paired_ade_rows(rows))
assert len(metrics) == 2 * N_PER_SPLIT * 2
metrics.to_csv(OUT / "scenario_metrics.csv", index=False)
aggregate.to_csv(OUT / "aggregate_metrics.csv", index=False)
paired.to_csv(OUT / "paired_ade.csv", index=False)
display(aggregate[["split", "model_id", "attempted_scenarios", "ade_m", "ade_m_n", "fde_5s_m", "fde_5s_m_n",
                   "l2_1s_m", "l2_3s_m", "invalid_output_rate", "latency_median_ms", "latency_p95_ms"]].round(4))
print("CTRV insufficient-history fallbacks:", int(metrics.fallback_to_cv.sum()))
print("Evaluation pipeline wall time, s (includes loading/preprocessing):", round(evaluation_wall_s, 2))
""")
    add("markdown", """
## 5. Ошибки и примеры траекторий

На столбчатом графике меньше — лучше; таблица выше содержит denominators и invalid rate.
Три примера — **первые три validation-сценария**, а не выбранные удачные случаи.
Зелёная история, чёрная записанная будущая траектория (GT), синий CV и оранжевый CTRV используют одну текущую ego-local систему координат.
Эти методы не реагируют на карту, светофоры или соседей: небольшой open-loop L2 сам по себе не доказывает безопасного поведения.
""")
    add("code", """
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_metrics = ["ade_m", "l2_1s_m", "l2_3s_m", "fde_5s_m"]
labels = ["ADE", "L2 @1 s", "L2 @3 s", "FDE @5 s"]
for ax, split in zip(axes, ["training", "validation"]):
    for j, model_id in enumerate(["cv", "ctrv"]):
        record = aggregate[(aggregate.split == split) & (aggregate.model_id == model_id)].iloc[0]
        ax.bar(np.arange(4) + (j - 0.5) * 0.35, [record[k] for k in plot_metrics], width=0.35,
               label=f"{model_id.upper()} (invalid {record.invalid_output_rate:.0%})")
    ax.set(xticks=np.arange(4), xticklabels=labels, ylabel="Ошибка, м", title=f"{split}: первые {N_PER_SPLIT} сценариев")
    ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "metric_summary.png", dpi=150, bbox_inches="tight"); plt.show()

fig, axes = plt.subplots(1, len(examples), figsize=(15, 4), squeeze=False)
for ax, (record_index, obs, target, predictions) in zip(axes[0], examples):
    history = np.asarray(obs.agents.xyz[obs.ego_index])[:, :2].copy()
    history[~np.asarray(obs.agents.valid[obs.ego_index])] = np.nan
    ax.plot(history[:, 0], history[:, 1], color="green", label="История")
    gt = np.asarray(target.waypoints).copy(); gt[~np.asarray(target.valid)] = np.nan
    ax.plot(gt[:, 0], gt[:, 1], color="black", lw=2, label="Будущее GT")
    for model_id, color in [("cv", "steelblue"), ("ctrv", "darkorange")]:
        pred = predictions[model_id]
        points = np.asarray(pred.waypoints).copy(); points[~np.asarray(pred.valid)] = np.nan
        ax.plot(points[:, 0], points[:, 1], "--", color=color, label=model_id.upper())
    ax.scatter(0, 0, marker="*", color="black", s=70)
    ax.set(xlabel="Вперёд, м", ylabel="Влево, м", title=f"Validation, запись {record_index}")
    ax.set_aspect("equal", adjustable="datalim"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "open_loop_examples.png", dpi=150, bbox_inches="tight"); plt.show()
""")
    add("markdown", """
## 6. Что сохраняем и какие выводы допустимы?

`scenario_metrics.csv` — обе попытки на каждом сценарии, ошибки, диагностика CTRV и latency;
`aggregate_metrics.csv` — средние с denominators и invalid rate;
`paired_ade.csv` — разница ADE CV−CTRV на общих сценариях (положительная разница означает меньшую ошибку CTRV).
Также сохраняются два PNG, конфигурация, manifest с версиями и хешами кода, краткий текстовый отчёт.

Числа описывают только эту диагностическую выборку. Не заявляем статистическую значимость или превосходство на WOMD в целом;
с результатами EMMA их напрямую не сравниваем. Обучения не было. Closed-loop реализован отдельно в notebook 03.
""")
    add("code", """
manifest = {
    "notebook": "02_open_loop_baselines.ipynb", "utc": datetime.now(timezone.utc).isoformat(),
    "experiment_id": EXPERIMENT["experiment_id"], "protocol": PROTOCOL_VERSION,
    "sources": source_info, "code_sha256": CODE_SHA256,
    "read_per_split": {k: len(v) for k, v in keys_by_split.items()},
    "ordered_id_sha256": {k: hashlib.sha256("\\n".join(v).encode()).hexdigest() for k, v in keys_by_split.items()},
    "python": platform.python_version(),
    "versions": {name: metadata.version(name) for name in
                 ["numpy", "pandas", "matplotlib", "tensorflow", "google-cloud-storage", "google-crc32c"]},
    "synthetic_tests": {"run": test_result.testsRun, "passed": test_result.wasSuccessful()},
    "paired_attempts_checked": True, "observed_split_overlap": 0,
    "evaluation_pipeline_wall_s": evaluation_wall_s,
    "ctrv_insufficient_history_fallbacks": int(metrics.fallback_to_cv.sum()),
    "training_performed": False, "closed_loop_performed": False,
    "limitation": EXPERIMENT["selection"],
}
(OUT / "experiment_config.json").write_text(json.dumps(EXPERIMENT, ensure_ascii=False, indent=2))
(OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
report = ["# CV / CTRV: diagnostic open-loop run", "",
          "First 30 records of one training and one validation shard; not a final benchmark or holdout.",
          "No training, no hyperparameter tuning, no closed-loop simulation.", ""]
for item in aggregate.to_dict("records"):
    report.append(f"{item['split']} / {item['model_id']}: ADE={item['ade_m']} m (n={item['ade_m_n']}), "
                  f"FDE@5s={item['fde_5s_m']} m (n={item['fde_5s_m_n']}), invalid={item['invalid_output_rate']}, "
                  f"median planner latency={item['latency_median_ms']} ms.")
report += ["", "ADE is averaged within each valid scenario, then equally across scenarios.",
           "Missing fixed-time target -> missing metric, never the last valid point.",
           "Latency excludes IO, preprocessing and scoring; CPU timings depend on the runtime.",
           "No significance claim or direct comparison with published EMMA numbers."]
(OUT / "results_summary.md").write_text("\\n".join(report) + "\\n")
print("Open-loop run complete. Files:")
for path in sorted(OUT.iterdir()):
    print(path.name, path.stat().st_size, "bytes")
""")
    nb = {"cells": cells, "metadata": previous["metadata"], "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks/02_open_loop_baselines.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    build_notebook()
