# Named-point ablation — preregistration

Prepared before model output, 2026-11-15. Not executed on GPU yet.

- One change of representation: replace flat `waypoints` containing 100 numbers with `points` containing fifty objects with named `t`, `x`, `y`. Fixed ordered times 0.1..5.0, no current-time point. The six synthetic inputs, their user messages and independent reference scorer remain identical to axis_diagnostic_v1.
- The same V3 system/calibration text is used except for the necessary output-format wording (pair→point). No coordinate demonstrations, future reference, training, repair or tool-based coordinate calculation.
- Pydantic defines point/trajectory classes and validates exact length, finite strict numbers, no extra fields and exact ordered timestamps. LM Format Enforcer 0.11.3's ready RegexParser constrains compact JSON with fixed keys/times and arbitrary JSON numbers for x/y. This avoids a custom decoder and fixes each array position's time, which the generic items schema alone does not express.
- CPU utility version 19: character parser and pinned Qwen tokenizer replay passed for zero and signed/fractional coordinates, with EOS after the full response. Named output sizes: 904 and 1044 tokens. Thus max_new_tokens is increased from 1024 to 2048 for this representation; the model/revision/NF4, greedy, max_input_tokens=8192, max_time=180 s, chunk512 remain unchanged. This budget difference must accompany any comparison; this is not an equal-token-budget experiment.
- Nine embedded checks must pass without skips before the model. Repeat the two tokenizer replays before weights on Kaggle. Exactly two T4 required. No WOMD, GCS authorization or holdout.
- Report all six attempts, valid/full-length outputs, ADE/FDE, time/failures and repeated-point patterns. Compare actual XY at identical times against the old flat experiment. Tolerance stays ADE≤0.25 m, one generation per case, no prompt search/retries after model output.
- CPU/tokenizer synthetic strings are never passed as demonstrations to the planning model.

CPU utility version 20 executed all nine embedded checks without skips. The generic JSON Schema parser accepted the named-object array, but the per-index timestamp constants in this experiment are enforced by RegexParser. A generic repeated items schema does not fix a distinct t for each index.

Submitted: Kaggle notebook 145243613, execution version 3 SaveAndRunAll, explicit verified GPU image, NvidiaTeslaT4 (two-T4 runtime guard), private/Internet. Saved source verified. No model output verified yet.

Infrastructure retry: version 3 stayed without status/log, session369995936 cancelled and cancellation acknowledged before version 4 submission. Source/config identical, no model results inspected or prompt changes. Await version 4 only.

User stopped version 4; cancellation acknowledged. At explicit user request, identical saved source/config was submitted as version 5 with the verified T4 image. API confirmed RUNNING after 45 s. No manual fallback or concurrent run started; no new inference results verified yet.

## Verified result

Kaggle execution version5 COMPLETE (736.6s), two T4, all9 embedded checks and pre-weight tokenizer replay passed. Named outputs valid6/6, all times correct; trajectories within tolerance2/6 (stationary/+X15), unchanged from flat. All moving outputs now have50 distinct points but X5/Y+5 have +5m offset, Y−5 has10× displacements, diagonal ends at(18,−35). MeanADE all6:7.3385→25.5180m; median generation:42.65→79.42s. All six scene hashes/user messages match flat. Actual named outputs946–1005tokens and78–81s, below both configured caps. Five files restored and independently validated with scripts/validate_axis_outputs.py. Evidence: results/axis_named_v5_validation.md, results/axis_named_v5_validation.json, results/axis_named_v5_checksums.json. No improvement in success count; no new inference launched.
