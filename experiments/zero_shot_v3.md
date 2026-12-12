# Zero-shot V3: interpretation of ego motion

Prepared 2026-11-15, before V3 results. Submitted as private Kaggle notebook 144996499 version 12, SaveAndRunAll on T4 ×2 with Internet. Stopped by the user on 2026-11-15; API status CANCEL_ACKNOWLEDGED. No V3 results confirmed. Quota and saved T4 configuration checked; see results/zero_shot_v12_config_audit.json. Do not restart without a new instruction.

- Goal: test whether explicit velocity labels and a clearer current-frame/time interpretation avoid V2's stationary outputs.
- One prompt revision only. Add an explanation that current position zero does not imply zero speed; first forecast is at +0.1 s; every point is absolute in the same current ego frame. Repeat observed vx/vy/speed in named fields after the unchanged serialized scene. Stopping remains allowed when supported by observations.
- Same Qwen revision/NF4, schema, greedy generation, 8192/1024 token budgets, 180 s soft time limit, chunked prefill 512 and three preselected dev IDs. Same CV/CTRV/LM attempts and target masks. No labeled trajectory demonstrations, training or fallback.
- Before weights: independently check raw past/current ego positions and velocities against local-frame Observation and serialized numbers; current zero position, velocity norm and time ordering. Export derived speed/history-displacement diagnostics only, not raw records or full prompts.
- Before weights: replay synthetic positive, negative, mixed and exponential numbers through the pinned Qwen tokenizer and the production LMFE prefix callback, including EOS. CPU utility version 13 passed all four cases. These synthetic responses are not supplied to the planning model.
- 14 in-notebook synthetic tests must pass without skips before WOMD/model use. Local full suite: 72 tests, 70 passed and 2 optional runtime tests skipped. Independent V1/V2 validators still pass against archived sources.
- Preserve V1/V2 results and configs. V2 module hashes were checked before archiving source to `experiments/archive/zero_shot_v2/`.
- Evaluate structural validity, ADE/FDE, zero trajectories and time on the same three scenarios. Report all outcomes; no automatic prompt search or follow-up prompt revisions. This is dev adaptation, not holdout evaluation.

Retry authorized by the user: Kaggle version 13 SaveAndRunAll, API RUNNING, saved machine_shape NvidiaTeslaT4, private/Internet. Added an early exactly-two-T4 runtime guard and device inventory in the manifest; prompt/config/model unchanged. No V3 results confirmed yet.

## Executed result

Kaggle version 13 COMPLETE, two Tesla T4 confirmed by runtime inventory. All 14 embedded tests, raw ego input audit and four numeric replay cases passed. Independent validator and V2/V3 paired checks passed: same scene hashes, IDs/order/masks and CV/CTRV geometric scores. V3 valid=3/3, ADE=14.606138 m, FDE@5s=29.251809 m, median planner latency=107.864 s. The moving scenario still fails to follow measured forward velocity (x=0, y=−1.55..−5 m); the stationary case remains zero and the slow case improves. No broad planning-quality conclusion from three dev examples. Full evidence: `results/zero_shot_v13_validation.md`; 11 outputs in `results/zero_shot_v13/`. No additional experiment launched.
