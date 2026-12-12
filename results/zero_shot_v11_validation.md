# Structured zero-shot V2 — validation

## Run

- Kaggle notebook `mki080902/womd-04-emma-inspired-zero-shot`, version 11, T4, Internet, private.
- COMPLETE in 571 s. Qwen2.5-7B-Instruct revision `a09a35458c702b33eeacc393d103063234e8bc28`, frozen NF4 4-bit.
- 12/12 in-notebook synthetic checks passed before WOMD/model use.
- CPU preflight: LM Format Enforcer 0.11.3 accepts the 100-coordinate JSON; replay of the 404 output tokens through the pinned Qwen tokenizer passed and EOS was allowed.
- Three first IDs from the fixed dev manifest. Same scenario order and target masks for CV, CTRV and LM. No training, holdout or closed-loop.

## Results

| Method | Valid forecasts | ADE (m) | FDE at 5 s (m) | Median planner latency |
|---|---:|---:|---:|---:|
| CV | 3/3 | 1.311822 | 3.317481 | 0.088 ms |
| CTRV | 3/3 | 1.408271 | 3.651017 | 0.124 ms |
| Qwen structured zero-shot | 3/3 | 14.716192 | 29.690147 | 99.463 s |

The output contract fixed V1's format failures (0/3 valid in V1 to 3/3 in V2). It did not improve planning accuracy in this smoke: V2 ADE/FDE are much larger than CV/CTRV. Three scenarios do not support broader performance claims. LM calls took 91.91, 101.27 and 99.44 s; none exhausted token or time limits.

The predictions are degenerate: on the first two scenarios all 50 points are `[0, 0]`; on the third, `y` remains 0 and `x` grows only from 0 to 0.98 m. The output shape is valid, but these are not useful 5-second plans.

## Artifacts and checks

- Outputs: `results/zero_shot_v11/`.
- Independent check: `python3 scripts/validate_zero_shot_outputs.py results/zero_shot_v11` — passed. It checked the 9 attempts, common IDs, masks, aggregates, paired metrics, raw structured responses, saved predictions, source/config hashes and no holdout/training flags.
- SHA256 list: `results/zero_shot_v11_checksums.json`.
- Kaggle execution log: `results/zero_shot_v11_execution.log`.
- GPU: Tesla T4; peak allocated 6.38 GB, reserved 7.20 GB. Model load 142.36 s. Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, Transformers 4.57.1, LM Format Enforcer 0.11.3, Pydantic 2.12.3.
- Per-scenario geometric distances were not recomputed locally because raw WOMD targets were not exported. No raw WOMD was downloaded to the local workspace.
