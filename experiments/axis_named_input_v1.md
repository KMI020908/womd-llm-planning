# Named ego input — preregistration

Prepared before inference, 2026-11-15. Not executed on GPU yet.

- Test whether naming all ego-history values helps the same frozen Qwen interpret velocity, position and time. Six pre-fixed synthetic cases remain identical to axis_named_v1: stationary, X5, X15, Y+5, Y−5, diagonal3/4.
- Change only the input representation: each of the eleven ego rows becomes a record with t/x/y/z/vx/vy/body_yaw/velocity_yaw/length/width/height. All original rounded values, masks, history times, column definitions, units, frame, route flag and other scene context remain. Format tag becomes womd_text_named_ego_v1. No new future information, summaries or formulas.
- System instruction, synthetic constant-velocity condition and the existing repeated current vx/vy/speed summary remain byte-for-byte identical to the previous named-output experiment. Only the serialized scene inside the user message changes.
- Same named t/x/y output, fixed-time LMFE RegexParser, Pydantic validation, Qwen revision/NF4, greedy, 8192/2048 token budgets, 180 s soft generation limit, chunk512, seed17 and one generation per case. No CoT, examples, training, correction or calculation of coordinates on behalf of the model.
- Local tests roundtrip all eleven named rows for all six cases to the exact original arrays, verify unchanged system/suffix and reject non-Observation/future containers. Twelve embedded tests must run without skips before weights; existing named tokenizer replay repeats before model loading.
- Old experiment modules are preserved in experiments/archive/axis_named_v1/. The named generation function only adds an optional message-builder hook; its default behavior and output decoding are unchanged. Independent validator still validates both previous flat and named runs against their original source hashes.
- Compare all six outputs against the same fixed future reference and tolerance ADE≤0.25 m. Keep invalid attempts and raw requests/outputs. Report success count, per-case ADE/FDE and time, plus repeated points/offset/scale patterns. No automatic prompt search or extra model attempts.
- Only T4×2 with actual-device guard, no WOMD/GCS/holdout access. No Google Cloud Add-ons needed.

Submitted: Kaggle notebook145243613 execution version6 SaveAndRunAll, explicit verified GPU image/NvidiaTeslaT4/private/Internet. Saved source checked. No model output verified yet.

At explicit user request: version6 cancelled by user, API CANCEL_ACKNOWLEDGED; identical saved source/config resubmitted as version7, same verified T4 image. No outputs inspected or prompt/model changes between submissions.

## Verified result — 2026-11-16

Kaggle execution version7 COMPLETE in685.8s, actual twoT4,12/12embedded checks and both named tokenizer replays passed. Format/timegrid valid6/6, trajectories within tolerance2/6:stationary/X5 (previous named output stationary/X15). MeanADE all6:25.5180→81.9587m; median generation79.42→78.99s. X5 improved to exact CV, X15/Y+5 have10× displacements, Y−5 is stationary, diagonal has wrongY sign and residual offset. Exact stored named rows reconstruct all baseline numeric arrays; system messages/canonicalscene hashes equal. No caps exhausted. Five outputs restored, SHA256 checked, independent validator passed:results/axis_named_input_v7/,results/axis_named_input_v7_validation.md. Source archived under experiments/archive/axis_named_input_v1/. No new inference/training/CoT/tools/WOMD/holdout.
