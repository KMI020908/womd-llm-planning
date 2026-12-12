"""Build the standalone Waymax controller/rollout notebook from reusable modules."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_notebook() -> None:
    """Reuse tested GCS access, embed causal boundaries, and keep results runtime-only."""
    previous = json.loads((ROOT / "notebooks/01_dataset_api.ipynb").read_text())
    config = json.loads((ROOT / "configs/closed_loop_v1.json").read_text())
    paths = ("src/data/womd_dataset.py", "src/models/kinematic.py", "src/data/waymax_observation.py",
             "src/evaluation/controller.py", "src/evaluation/closed_loop_metrics.py", "src/evaluation/waymax_rollout.py")
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
    cells = []

    def add(kind: str, source: str, hidden: bool = False) -> None:
        cell = {"cell_type": kind, "id": f"closed-loop-{len(cells):02}", "metadata": {},
                "source": source.lstrip("\n").splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if hidden:
                cell["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(cell)

    add("markdown", """
# 03 · CV и CTRV в движении: Waymax closed-loop

Теперь прогноз действительно влияет на движение ego. Цикл: **симулированная история → CV/CTRV → точки → общий контроллер → шаг Waymax → новая история**.
Шаг симуляции 0.1 s, перепланирование каждые 0.5 s, длительность rollout 5 s. Каждый новый прогноз по-прежнему содержит 50 точек на 5 s.
Это первый диагностический closed-loop; обучения моделей нет.

**Перед запуском:** CPU + Internet. В новом Kaggle notebook самостоятельно подключите Google Cloud credentials и сообщите Codex «готово».
После подтверждения Codex выполнит Run All. Сначала 1 KB probe, затем два закреплённых шарда (~2 GB) в `/tmp/womd`.
Outputs остаются приватными; сырые TFRecord и credentials не экспортируются.

Код проверен в Kaggle: **версия 2 — COMPLETE**, 120 эпизодов. Результаты: `results/closed_loop_v2/`. Редакционные правки пояснений не являются новым выполнением.
""")
    add("markdown", """
## 1. Что делает Waymax, а что делает наш код?

| Часть | Роль |
|---|---|
| CV / CTRV | Те же методы из open-loop; получают только наш Observation |
| Общий контроллер | Pure pursuit по точкам + пропорциональный контроль скорости |
| Динамика Waymax | `InvertibleBicycleModel`: ускорение (m/s²) и кривизна (1/m), без нормализации действий |
| Окружение Waymax | Управляем только SDC; остальные участники следуют записанным XY/yaw/скорости и **не реагируют на ego** |
| Оценка | Overlap, offroad, отклонение от лога, кинематические ограничения, завершение и ошибка слежения |

Контроллер одинаков для обоих методов. Параметры фиксированы в конфигурации до запуска, не подбираются по будущему:
ускорение до 2 m/s², торможение до 4 m/s², кривизна до 0.2 1/m; пределы динамики Waymax — ±6 m/s² и ±0.3 1/m.
При недостаточной истории CTRV сохраняет предусмотренный в open-loop fallback к CV.
Контроллер первой версии рассчитан на движение вперёд: явное движение назад отмечается как failure, сценарий не исчезает из числа попыток.
""")
    add("code", f'''%pip install -q google-cloud-storage==3.17.1 google-crc32c==1.9.0 "jax==0.11.1" "jaxlib==0.11.1" "git+https://github.com/waymo-research/waymax.git@{config['waymax_commit']}"\n''')
    imports = "".join(previous["cells"][3]["source"])
    imports = imports.replace("asdict, fields, FrozenInstanceError", "asdict, fields, FrozenInstanceError, replace")
    imports = imports.replace("N_PER_SPLIT = 30\n", "").replace("dataset_api_outputs", "closed_loop_outputs")
    imports = imports.replace('print("CPU Dataset API; Python"', 'print("CPU Waymax closed-loop; Python"')
    add("code", imports + "\nimport dataclasses\nimport itertools\nimport time\nfrom PIL import Image\nimport jax\nimport jax.numpy as jnp\nfrom waymax import config as waymax_config, dataloader, visualization\n")
    add("code", "EXPERIMENT = json.loads(" + repr(json.dumps(config, ensure_ascii=False)) + ")\n"
        + "CODE_SHA256 = " + repr(hashes) + "\nN_PER_SPLIT = EXPERIMENT['n_per_split']\n"
        + "direct_url = json.loads(metadata.distribution('waymo-waymax').read_text('direct_url.json'))\n"
        + "assert direct_url['vcs_info']['commit_id'] == EXPERIMENT['waymax_commit']\n"
        + "assert all(device.platform == 'cpu' for device in jax.devices())\n"
        + "print('Waymax commit:', EXPERIMENT['waymax_commit'], '; devices:', jax.devices())\n")
    add("markdown", """
## 2. Как не получить будущее через симулятор?

`SimulatorState` содержит полный лог. Планировщику его не передаём: отдельный адаптер читает только
**11 симулированных состояний до текущего шага**, статическую карту и уже наступившие сигналы светофоров.
После начала движения история ego включает его собственные действия, а не последующие GT-точки.
Будущие XY ego доступны только симулятору/оценке, например для log divergence.

Есть скрытая тонкость: стандартный Waymax loader усредняет размеры объектов по полному логу.
Здесь заменяем это исходными размерами по времени перед reset. Затем размеры и Z ego сохраняются с начального текущего кадра,
а размеры/Z фоновых участников берутся из их уже наступившего кадра записи. Вход не содержит средних по будущим размерам.
Таймстемпы для Observation номинальные 10 Hz; направление скорости вычисляется из симулированного velocity XY.
Это наше явное дополнение к стандартному Waymax pipeline, одинаковое для обоих методов.
""")
    for path in paths:
        source = "\n".join(line for line in (ROOT / path).read_text().splitlines() if not line.startswith("from src.")) + "\n"
        add("code", source, hidden=True)
    add("markdown", """
## 3. Сначала автономные проверки

Проверяем Dataset API и CV/CTRV, известную геометрию контроллера, ограничения действий, расписание перепланирования,
неподдерживаемый reverse, учёт неудачных/неполных эпизодов. Отдельные тесты меняют весь будущий хвост симуляции и сигналов:
текущий Observation должен остаться неизменным. Эти проверки не требуют WOMD.
""")
    dataset_tests = (ROOT / "tests/test_womd_dataset.py").read_text()
    first = dataset_tests[dataset_tests.index("def example_features"):dataset_tests.index("class DatasetNotebookTests")]
    baseline_tests = (ROOT / "tests/test_open_loop.py").read_text()
    second = baseline_tests[baseline_tests.index("def motion_observation"):baseline_tests.index("class BaselineNotebookTests")]
    closed_tests = (ROOT / "tests/test_closed_loop.py").read_text()
    third = closed_tests[closed_tests.index("class FakeTensor"):closed_tests.index("class ClosedLoopNotebookTests")]
    # open-loop metric tests need their small shared module as well.
    evaluation = "\n".join(line for line in (ROOT / "src/evaluation/open_loop.py").read_text().splitlines()
                           if not line.startswith("from src.")) + "\n"
    add("code", evaluation, hidden=True)
    add("code", "api = SimpleNamespace(**globals())\n\n" + first + second + third + """
suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in
    [ObservationTests, TargetAndLoaderTests, KinematicTests, MetricTests,
     ControllerTests, CausalObservationTests, ClosedLoopMetricTests])
test_result = unittest.TextTestRunner(verbosity=2).run(suite)
assert test_result.wasSuccessful()
CONTROLLER = ControllerConfig(**EXPERIMENT["controller"])
ROLLOUT = RolloutConfig(**EXPERIMENT["rollout"])
""", hidden=True)
    add("markdown", """
## 4. Авторизация и те же источники данных

Используем те же поколения GCS и порядок первых 30 training + 30 validation сценариев, что в Dataset API и open-loop.
Проверяем размер, CRC32C и хеши scenario ID. Это **диагностическая, неслучайная выборка**, уже просмотренная ранее;
она не является финальным test/holdout. Гиперпараметры по ней не подбираем.
""")
    auth = "".join(previous["cells"][10]["source"])
    auth = auth[:auth.index('for split in ("training", "validation"):')] + """
for split, expected in EXPERIMENT["sources"].items():
    blob = storage_client.bucket(BUCKET).blob(expected["object"], generation=int(expected["generation"]))
    blob.reload()
    assert int(blob.size) == expected["bytes"] and blob.crc32c == expected["crc32c"]
    assert len(blob.download_as_bytes(start=0, end=1023)) == 1024
    blobs[split] = blob
    source_info[split] = expected.copy()
    print(split, ": pinned generation; probe 1024 bytes OK")
"""
    add("code", auth)
    add("code", "".join(previous["cells"][11]["source"]))
    add("markdown", """
## 5. Проверяем настоящий Waymax перед полным rollout

На первом training-сценарии сверяем reset с исходными past/current, меняем будущее ego и проверяем неизменность входа.
Меняем даже будущие размеры: после нашей коррекции усреднения они не должны попасть в начальный Observation.
Проверяем один шаг ненулевого управления по формулам закреплённой динамики и воспроизведение фоновых участников.
Это также прогревает JIT; время этой проверки сохраняется отдельно от основного запуска.
""")
    add("code", """
def waymax_scenarios(split: str):
    base = waymax_config.WOD_1_3_1_TRAINING if split == "training" else waymax_config.WOD_1_3_1_VALIDATION
    cfg = dataclasses.replace(base, path=str(local_files[split]), batch_dims=(), repeat=1,
        shuffle_seed=None, num_shards=1, deterministic=True, max_num_objects=128, include_sdc_paths=False)
    return dataloader.simulator_state_generator(config=cfg)

preflight_started = time.perf_counter()
runtime = WaymaxRuntime(CONTROLLER)
first_raw = next(iter_tfrecord_features(str(local_files["training"]), 1))
first_loaded = next(waymax_scenarios("training"))
state0 = runtime.reset(first_loaded, first_raw)
obs0, frame0 = observation_from_simulation(state0)
raw_obs, raw_frame = build_observation(first_raw)
mask = np.asarray(raw_obs.agents.valid)
np.testing.assert_allclose(np.asarray(obs0.agents.xyz)[mask], np.asarray(raw_obs.agents.xyz)[mask], atol=5e-4, rtol=0)
np.testing.assert_allclose(np.asarray(obs0.agents.velocity_xy)[mask], np.asarray(raw_obs.agents.velocity_xy)[mask], atol=1e-5, rtol=0)
np.testing.assert_allclose(np.asarray(obs0.agents.size_lwh)[mask], np.asarray(raw_obs.agents.size_lwh)[mask], atol=1e-5, rtol=0)
assert obs0.agents.valid == raw_obs.agents.valid
changed_raw = {k: ([9999.0] * len(v) if k in {f"state/future/{f}" for f in ["length", "width", "height"]} else v)
               for k, v in first_raw.items()}
assert observation_from_simulation(runtime.reset(first_loaded, changed_raw))[0] == obs0
ego = obs0.ego_index
altered_log = jax.tree_util.tree_map(lambda a: a.at[ego, 11:].set(0), state0.log_trajectory)
altered = state0.replace(log_trajectory=altered_log)
assert observation_from_simulation(altered)[0] == obs0
probe_action = runtime.action(0.3, 0.01)
next_state = runtime.step(state0, probe_action)
altered_next = runtime.step(altered, probe_action)
assert observation_from_simulation(altered_next)[0] == observation_from_simulation(next_state)[0]
for planner in (predict_cv, predict_ctrv):
    assert planner(observation_from_simulation(altered_next)[0]) == planner(observation_from_simulation(next_state)[0])
before = runtime.motion(state0, ego)
after = runtime.motion(next_state, ego)
expected_yaw = before.yaw + 0.01 * (before.speed * 0.1 + 0.5 * 0.3 * 0.1**2)
np.testing.assert_allclose([after.x, after.y, after.velocity_x, after.velocity_y],
    [before.x + before.velocity_x * 0.1 + 0.5 * 0.3 * math.cos(before.yaw) * 0.1**2,
     before.y + before.velocity_y * 0.1 + 0.5 * 0.3 * math.sin(before.yaw) * 0.1**2,
     (before.speed + 0.3 * 0.1) * math.cos(expected_yaw),
     (before.speed + 0.3 * 0.1) * math.sin(expected_yaw)], atol=5e-4, rtol=0)
assert abs(math.atan2(math.sin(after.yaw - expected_yaw), math.cos(after.yaw - expected_yaw))) < 1e-5
background = (~np.asarray(next_state.object_metadata.is_sdc)) & np.asarray(next_state.log_trajectory.valid[:, 11])
np.testing.assert_allclose(np.asarray(next_state.sim_trajectory.x[:, 11])[background],
                           np.asarray(next_state.log_trajectory.x[:, 11])[background], atol=1e-5, rtol=0)
np.testing.assert_allclose(np.asarray(next_state.sim_trajectory.y[:, 11])[background],
                           np.asarray(next_state.log_trajectory.y[:, 11])[background], atol=1e-5, rtol=0)
runtime.read_metrics(state0, ego); runtime.read_metrics(next_state, ego)
preflight_wall_s = time.perf_counter() - preflight_started
print("Waymax preflight: raw/reset alignment, causal dimensions, future-ego invariance, bicycle step, background replay OK")
print("Preflight + JIT warmup, s:", round(preflight_wall_s, 2))
""")
    add("markdown", """
## 6. Как читать метрики?

Overlap означает пересечение bounding boxes, offroad — проверку углов bbox относительно ближайших границ дороги Waymax.
Log divergence — расстояние от симулированного ego до его записанного положения в тот же момент; это не самостоятельная мера безопасности.
Кинематическая метрика использует штатные пороги Waymax: 10.4 m/s² и кривизну 0.3 1/m.
При отсутствии валидных road-edge точек offroad отмечаем недоступным, а не нулевым.

Считаем события на 50 шагах **после** начального состояния; исходные overlap/offroad сохраняем отдельно.
После столкновения или выезда rollout продолжается для одинакового горизонта. Невалидный прогноз, reverse или численная ошибка — явный failure.
Завершённый эпизод означает, что выполнены все шаги, а не что движение безопасно.
Публикуем число попыток, completion rate, доступное покрытие метрик и полные denominators; неполные эпизоды не выдаём за эпизоды без событий.
Wrong-way и route progression пока не считаем: штатные реализации требуют непроверенные sdc_paths.
""")
    add("code", """
episode_rows, step_rows, key_sets, visual_examples = [], [], {}, {}
rollout_started = time.perf_counter()
for split, path in local_files.items():
    scenes = waymax_scenarios(split)
    keys = []
    for record_index, raw in enumerate(iter_tfrecord_features(str(path), N_PER_SPLIT)):
        scene = next(scenes)
        key = hashlib.sha256(raw["scenario/id"][0]).hexdigest()
        keys.append(key)
        valid = np.asarray(raw["state/current/valid"]) == 1
        np.testing.assert_array_equal(np.asarray(scene.log_trajectory.valid[:, 10]), valid)
        for name in ("x", "y"):
            np.testing.assert_allclose(np.asarray(getattr(scene.log_trajectory, name)[:, 10])[valid],
                np.asarray(raw[f"state/current/{name}"])[valid], atol=1e-4, rtol=0)
        order = [("cv", predict_cv), ("ctrv", predict_ctrv)]
        if record_index % 2:
            order.reverse()
        for model_id, planner in order:
            capture = split == "validation" and record_index == 0
            episode = run_waymax_episode(runtime, scene, raw, planner, model_id, key, split, record_index,
                                          ROLLOUT, capture_frames=capture)
            episode_rows.append(episode["summary"])
            step_rows.extend(episode["steps"])
            if capture:
                frames = episode["frames"]
                frames[0].save(OUT / f"{model_id}_rollout.gif", save_all=True, append_images=frames[1:],
                               duration=500, loop=0)
                visual_examples[model_id] = {"trace": episode["ego_trace"], "final_state": episode["final_state"]}
                Image.fromarray(visualization.plot_simulator_state(episode["final_state"], use_log_traj=False)).save(OUT / f"{model_id}_final_bev.png")
            if not episode["summary"]["completed"]:
                print("Recorded failure:", split, record_index, model_id, episode["summary"]["failure"])
        print(split, record_index + 1, "/", N_PER_SPLIT, "paired episodes processed")
    assert len(keys) == N_PER_SPLIT
    assert hashlib.sha256("\\n".join(keys).encode()).hexdigest() == EXPERIMENT["expected_ordered_id_sha256"][split]
    key_sets[split] = keys
assert_disjoint_splits(key_sets["training"], key_sets["validation"])
assert len(episode_rows) == 4 * N_PER_SPLIT
for split in key_sets:
    sets = [{r["scenario_key"] for r in episode_rows if r["split"] == split and r["model_id"] == method}
            for method in ("cv", "ctrv")]
    assert sets[0] == sets[1] == set(key_sets[split])
episodes = pd.DataFrame(episode_rows)
steps = pd.DataFrame(step_rows)
aggregate = pd.DataFrame(summarize_closed_loop(episode_rows))
episodes.to_csv(OUT / "episode_metrics.csv", index=False)
steps.to_csv(OUT / "step_metrics.csv", index=False)
aggregate.to_csv(OUT / "aggregate_metrics.csv", index=False)
episodes.loc[~episodes.completed].to_csv(OUT / "failure_log.csv", index=False)
rollout_wall_s = time.perf_counter() - rollout_started
display(aggregate[["split", "model_id", "attempted_scenarios", "completed_scenarios", "completion_rate",
    "overlap_full_horizon_rate", "overlap_full_horizon_n", "offroad_full_horizon_rate", "offroad_full_horizon_n",
    "mean_log_divergence_m", "final_log_divergence_m"]].round(4))
print("Rollout pipeline wall time, s:", round(rollout_wall_s, 2))
""")
    add("markdown", """
## 7. Смотрим движение

Анимации относятся к **первому validation-сценарию**, без отбора по качеству. Интервал кадров — 0.5 s.
Это движение по управлению модели; фон не реагирует. BEV показывает только уже симулированные состояния.
Чёрная линия на сравнении ниже — записанное будущее ego для reference, она не использовалась контроллером.
""")
    add("code", """
from IPython.display import Image as DisplayImage
for method in ("cv", "ctrv"):
    print(method.upper(), ": simulated rollout, first validation scenario")
    display(DisplayImage(filename=str(OUT / f"{method}_rollout.gif")))
state = visual_examples["cv"]["final_state"]
ego = int(np.flatnonzero(np.asarray(state.object_metadata.is_sdc))[0])
gt = np.asarray(state.log_trajectory.xy)[ego, 10:61].copy()
gt[~np.asarray(state.log_trajectory.valid)[ego, 10:61]] = np.nan
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(gt[:, 0], gt[:, 1], color="black", label="Записанный ego (reference)")
for method, color in [("cv", "steelblue"), ("ctrv", "darkorange")]:
    trace = np.asarray(visual_examples[method]["trace"])
    ax.plot(trace[:, 0], trace[:, 1], color=color, label=f"{method.upper()} + общий controller")
ax.scatter(*gt[0], marker="*", color="black", s=100, label="Старт")
ax.set(xlabel="X сценария, м", ylabel="Y сценария, м", title="Первый validation-сценарий: симулированный путь ego за 5 s")
ax.set_aspect("equal", adjustable="datalim"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "closed_loop_paths.png", dpi=150, bbox_inches="tight"); plt.show()
""")
    add("markdown", """
## 8. Сохранённые результаты и границы выводов

Outputs: `episode_metrics.csv`, `step_metrics.csv`, `aggregate_metrics.csv`, `failure_log.csv`,
два GIF, два финальных BEV PNG, сравнение путей ego, конфигурация и manifest.
Пустой failure_log с заголовком означает отсутствие остановленных эпизодов; это не отсутствие столкновений.

При интерпретации учитываем controller/dynamics, невзаимодействующий фон, приближённую геометрию offroad и маленькую просмотренную выборку.
Контроллер, в частности, не поддерживает явное движение назад; такие попытки остаются failures.
Прямое сравнение с опубликованными числами EMMA и заявления о безопасности здесь недопустимы.
Следующий эксперимент — EMMA-inspired zero-shot. Все методы сравниваются на общих сценариях по `configs/evaluation_v1.json`; прежние 30+30 остаются диагностикой.

Исходники интерфейсов проверены на закреплённом commit:
[окружение](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/env/planning_agent_environment.py),
[динамика](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dynamics/bicycle_model.py),
[загрузка размеров](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dataloader/womd_factories.py).
""")
    add("code", """
manifest = {
    "notebook": "03_waymax_closed_loop.ipynb", "utc": datetime.now(timezone.utc).isoformat(),
    "experiment_id": EXPERIMENT["experiment_id"], "waymax_commit": EXPERIMENT["waymax_commit"],
    "code_sha256": CODE_SHA256, "sources": source_info,
    "ordered_id_sha256": {k: hashlib.sha256("\\n".join(v).encode()).hexdigest() for k, v in key_sets.items()},
    "python": platform.python_version(), "jax_devices": [str(d) for d in jax.devices()],
    "versions": {name: metadata.version(name) for name in
                 ["numpy", "pandas", "matplotlib", "tensorflow", "jax", "jaxlib", "waymo-waymax", "google-cloud-storage", "google-crc32c"]},
    "synthetic_tests": {"run": test_result.testsRun, "passed": test_result.wasSuccessful()},
    "real_preflight": {"reset_matches_raw_past_current": True, "future_dimension_invariant": True,
        "future_ego_log_action_invariant": True, "bicycle_step_checked": True, "background_replay_checked": True},
    "attempted_episodes": len(episodes), "completed_episodes": int(episodes.completed.sum()),
    "preflight_and_jit_warmup_s": preflight_wall_s, "rollout_pipeline_wall_s": rollout_wall_s,
    "training_performed": False, "background_reactive": False,
    "selection": EXPERIMENT["selection"],
    "latency_scope": "per-episode median planner calls at replans; excludes observation, controller, JAX step, metrics, render; wall time includes these",
}
(OUT / "experiment_config.json").write_text(json.dumps(EXPERIMENT, ensure_ascii=False, indent=2))
(OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print("Closed-loop run complete. Training performed: False")
for path in sorted(OUT.iterdir()):
    print(path.name, path.stat().st_size, "bytes")
""")
    nb = {"cells": cells, "metadata": previous["metadata"], "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks/03_waymax_closed_loop.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    build_notebook()
