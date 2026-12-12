# Qwen2.5-14B-Instruct — checkpoint comparison

Preregistered 2026-11-16 before GPU forecasts. Status: execution version8 COMPLETE; independently validated.

- Replace only Qwen2.5-7B-Instruct with **Qwen/Qwen2.5-14B-Instruct**, revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`. Same Qwen2 model family, 14.7B parameters, public Apache-2.0, not gated. Native tokenizer included; CPU check found identical vocabulary, chat template and special-token mapping to the pinned 7B baseline.
- Comparator: `results/axis_named_input_v7/`. Same six artificial cases, identical named ego input and system/calibration messages, same named t/x/y output and fixed-time regex. No CoT, trajectory demonstrations, training, repair, tool calculations, WOMD or holdout.
- NF4 double quantization/float16 compute, greedy, seed17, input8192/output2048, soft max_time180s, chunk512 unchanged. One attempt per case. Keep incomplete outputs invalid; do not raise budgets after seeing failures. A larger checkpoint may be slower; failures under the common time budget must be reported as such.
- Exact Transformers4.57.1/accelerate1.11.0/bitsandbytes0.48.2/huggingface-hub0.36.0/LMFE0.11.3/Pydantic2.12.3 remain. The loader uses GPU0 as before, while the allocation must be exactly two T4. Estimated NF4 footprint about10–12GB for these short prompts is an estimate, not a measured result. Record actual peak after inference; abort on resource/load failure rather than silently moving to CPU/another GPU type.
- CPU utility version25 verified repository SHA, nongated license, Qwen2 architecture/context32768, tokenizer equality and named tokenizer replay/EOS (904/1044 output tokens). Weights before quantization total29,540,134,000bytes. Evidence: `results/qwen14b_model_preflight.json` and log.
- Before weights:12 embedded checks without skips, pinned-tokenizer replay, actual two-T4 guard and disk-resource inventory. Require at least32GiB free in /tmp for the roughly29.5GB weights and overhead. Model weights/cache stay under /tmp; only derived/synthetic outputs are exported.
- Report all six attempts, valid/full-length predictions, same ADE/FDE/reference tolerance0.25m, per-case time, peak GPU memory, budget failures and repeated/offset/scale patterns. No automatic checkpoint sweep or prompt revision.
- Qwen2.5-Math-7B-Instruct was considered but not selected: its official model card targets CoT/TIR math problems and does not recommend general tasks. Choosing it would mix a different intended reasoning protocol into this direct-coordinate test. No weights from it were loaded.

Sources inspected:

- https://huggingface.co/Qwen/Qwen2.5-14B-Instruct
- https://huggingface.co/api/models/Qwen/Qwen2.5-14B-Instruct
- https://huggingface.co/Qwen/Qwen2.5-Math-7B-Instruct

This test does not establish driving capability or reproduce original EMMA; it measures direct numeric trajectory consistency on six synthetic examples.

Submitted: Kaggle notebook145243613 execution version8 SaveAndRunAll, verified GPU image, NvidiaTeslaT4/two-T4 guard, private/Internet, timeout3600s. Saved source verified. Completed in1463.2s; actual two T4, model onGPU0, peak allocated10,676,045,312bytes; no OOM.

12/12 embedded checks and tokenizer replay passed. Formal valid1/6: stationary correct; five moving answers truncated at180s (922–931tokens) remain invalid. All236 fully emitted moving point objects match their constant-velocity reference exactly in a separate post-run fragment inspection; no repair or partial-horizon scoring. Full moving ADE/FDE unavailable. Exact requests and prompt/input hashes match7B. Outputs: `results/axis_qwen14b_v8/`; independent validator passed. Full report: `results/axis_qwen14b_v8_validation.md`. The executed180s config is unchanged. A separate240s revision is only proposed; no further run submitted.

Pinned generation_config.json files were also inspected for both checkpoints: identical native defaults, including repetition_penalty=1.05, temperature0.7/top_p0.8/top_k20 and token IDs. The existing pipeline overrides do_sample=False, num_beams=1 and EOS/pad exactly as in the 7B baseline. No native-default decoding difference was found.
