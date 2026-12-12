# Axis diagnostic V1 — preregistration

Prepared before inference, 2026-11-15. Submitted as Kaggle kernel 145243613, private notebook mki080902/womd-05-qwen-axis-diagnostic, version 1 SaveAndRunAll, T4 ×2 with runtime guard. Outputs not verified yet.

- Question: does the pinned Qwen V3 inference path systematically swap or negate axes, even when given only noiseless ego history and an explicit constant-velocity task?
- Six cases fixed before output: stationary, +X at 5 and 15 m/s, +Y and −Y at 5 m/s, diagonal vx=3/vy=4 m/s. Same exact one-second ego history, no other agents/map/lights. Y-only and diagonal tests are mathematical, not claims of feasible vehicle motion.
- Same Qwen revision, NF4, tokenizer, V3 prompt, output schema, greedy, chunk512 and 8192/1024 token / 180 s budgets. One fixed extra system instruction specifies continuation of constant velocity, no turns/acceleration/obstacles. Expected future trajectories/formulas are not placed in the request. No demos, training or tool-based planning.
- No WOMD/GCS/holdout access. A separate private Kaggle notebook 05 uses T4 ×2; no Cloud credential authorization is needed for synthetic data. Runtime guard requires exactly two T4s.
- Evaluation after generation: compare all fifty points against independent constant-velocity reference. Report ADE/FDE, first/last points, invalid and stationary outputs. Test identity, axis swap, sign flips and ±90-degree rotations; report all transform errors without repairing predictions.
- Per-case evidence of an axis convention error requires identity ADE>0.25 m and a nonidentity transform ADE≤0.25 m. Single-axis cases can have multiple tied transforms; diagonal and aggregate moving-case scores distinguish them. Stationary/scale/time errors are not automatically classified as axis swaps. These fixed tolerances are diagnostic choices, not safety thresholds.
- Five local and embedded tests check input history consistency, both Y signs, true swap versus time-scale error and stationary degeneracy. Exact synthetic messages and raw outputs will be retained. Compare only this controlled calibration; success cannot establish planning ability on full scenes, failure cannot uniquely identify its underlying cause.

Execution history: version 1 stayed without status/log and no quota consumption; cancelled session 369987779, cancellation acknowledged. Version 2 resubmitted with identical source/config, NvidiaTeslaT4 and the explicit GPU image used by successful V3. No second set of forecasts or prompt variants was generated.

Version 2 status confirmed RUNNING. No output or axis conclusion verified yet.

## Verified result

Kaggle execution version 2 COMPLETE in 466 s, two T4 confirmed, 5/5 embedded tests passed. Format valid 6/6, all fifty points correct within the predeclared tolerance in 2/6 (stationary and +X 15 m/s); moving cases 1/5. At +X 5 and ±Y 5 m/s the model repeats the velocity components as a single fixed position. At diagonal (3,4) it repeats (3,−7). No wrong case fits a fixed axis/sign transformation within tolerance. A universal axis swap was not supported; time evolution/velocity-to-position handling is inconsistent even with short inputs. This does not exclude contextual axis errors in WOMD. Exact messages, raw outputs, scores, hashes and independent reference-distance validation saved under results/axis_diagnostic_v2/ and results/axis_diagnostic_v2_validation.md. No additional inference launched.
