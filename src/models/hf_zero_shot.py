"""Lazy GPU-only Hugging Face inference with frozen weights and bounded generation."""
from dataclasses import dataclass
import hashlib
import json
import time

from src.data.womd_dataset import Observation, Prediction, ProtocolConfig
from src.models.zero_shot import SceneTextConfig, invalid_prediction, parse_trajectory, planning_messages
from src.models.trajectory_output import trajectory_output_model


@dataclass(frozen=True)
class GenerationConfig:
    """Pinned model and generation budget; defaults are project choices, not EMMA."""

    model_id: str = "Qwen/Qwen3.5-9B"
    revision: str = "a09a35458c702b33eeacc393d103063234e8bc28"
    max_input_tokens: int = 8192
    max_new_tokens: int = 1024
    max_time_s: float = 180.0
    prefill_chunk_size: int = 512
    enforce_output_schema: bool = False
    load_in_4bit: bool = True
    device_map: str = "single"
    prompt_revision: str = "v2"

    def __post_init__(self) -> None:
        if len(self.revision) != 40 or any(c not in "0123456789abcdef" for c in self.revision):
            raise ValueError("An exact model revision is required")
        if any(type(v) is not int or v <= 0 for v in
               (self.max_input_tokens, self.max_new_tokens, self.prefill_chunk_size)):
            raise ValueError("Token budgets must be positive integers")
        if not 0 < self.max_time_s < float('inf'):
            raise ValueError("Invalid generation time budget")
        if type(self.enforce_output_schema) is not bool:
            raise ValueError("enforce_output_schema must be bool")
        if type(self.load_in_4bit) is not bool:
            raise ValueError("load_in_4bit must be bool")
        if self.device_map not in {"single", "auto"}:
            raise ValueError("device_map must be 'single' or 'auto'")
        if self.prompt_revision not in {"v2", "motion_v3"}:
            raise ValueError("Unknown prompt revision")


class FrozenTextPlanner:
    """Load once; generate once per attempt, returning failures without retries."""

    def __init__(self, generation: GenerationConfig = GenerationConfig(),
                 scene: SceneTextConfig = SceneTextConfig()) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required; do not silently run this model on CPU")
        self.torch, self.generation, self.scene = torch, generation, scene
        self.tokenizer = AutoTokenizer.from_pretrained(generation.model_id, revision=generation.revision,
                                                       trust_remote_code=False)
        import transformers
        # fp16 everywhere: T4 (sm75) has no bf16 hardware; bf16 CUDA ops abort the
        # kernel silently on the new hybrid layers.
        dtype_kwarg = ('dtype' if int(transformers.__version__.split('.')[0]) >= 5
                       else 'torch_dtype')
        load_kwargs = {'revision': generation.revision, 'trust_remote_code': False,
                       'low_cpu_mem_usage': True, 'attn_implementation': 'sdpa',
                       dtype_kwarg: torch.float16}
        if generation.load_in_4bit:
            quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_use_double_quant=True,
                                              bnb_4bit_compute_dtype=torch.float16)
            load_kwargs.update(quantization_config=quantization,
                               device_map={"": 0} if generation.device_map == "single" else "auto")
        else:
            load_kwargs['device_map'] = 'auto'  # fp16 spread over both T4s; bnb-free diagnostic
        self.model = AutoModelForCausalLM.from_pretrained(generation.model_id, **load_kwargs)
        self.model.eval()
        self.model.requires_grad_(False)
        actual_hash = getattr(self.model.config, '_commit_hash', None)
        if actual_hash != generation.revision:
            # warning, not fatal: HEAD sha and the resolved config hash can differ
            print(f'revision mismatch: configured {generation.revision[:12]}, '
                  f'resolved {str(actual_hash)[:12]}', flush=True)
        context_size = self.model.config.max_position_embeddings
        if generation.max_input_tokens + generation.max_new_tokens > context_size:
            raise ValueError("Configured generation exceeds model context")
        self.last_metadata = {}
        self.output_schema = None
        if generation.enforce_output_schema:
            from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
            self.output_schema = trajectory_output_model().model_json_schema()
            self.tokenizer_data = build_token_enforcer_tokenizer_data(self.tokenizer)

    def warmup(self) -> None:
        """Prime kernels using unrelated text, without any trajectory example."""
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": "Say ready."}],
                                                  tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            self.model.generate(**inputs, max_new_tokens=8, do_sample=False,
                                pad_token_id=self.tokenizer.eos_token_id)
        self.torch.cuda.synchronize()

    def build_messages(self, observation: Observation) -> tuple[list[dict], dict]:
        """Build the configured causal planning request."""
        return planning_messages(observation, self.scene,
                                 flat_waypoints=self.generation.enforce_output_schema,
                                 prompt_revision=self.generation.prompt_revision)

    def output_constraint(self) -> dict:
        """Create a fresh ready-made parser for each answer."""
        if self.output_schema is None:
            return {}
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        self.last_metadata['output_schema_sha256'] = hashlib.sha256(
            json.dumps(self.output_schema, sort_keys=True).encode()).hexdigest()
        return {'prefix_allowed_tokens_fn': build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer_data, JsonSchemaParser(self.output_schema))}

    def parse_output(self, text: str, config: ProtocolConfig) -> tuple[Prediction, str | None]:
        """Validate without repairing the generated trajectory."""
        if self.output_schema is None:
            return parse_trajectory(text, config)
        try:
            parsed = trajectory_output_model().model_validate_json(text)
            points = [parsed.waypoints[i:i + 2] for i in range(0, 100, 2)]
            return parse_trajectory(json.dumps({"waypoints": points}), config)
        except ValueError:
            return invalid_prediction(config), "schema_validation_failed"

    def __call__(self, observation: Observation, config: ProtocolConfig = ProtocolConfig()) -> Prediction:
        if config.future_steps != 50:
            raise ValueError("This prompt fixes the common fifty-step horizon")
        torch, generation = self.torch, self.generation
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.last_metadata = {}
        messages, diagnostics = self.build_messages(observation)
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(rendered, return_tensors="pt", truncation=False)
        input_tokens = inputs.input_ids.shape[1]
        self.last_metadata = {**diagnostics, "prompt_tokens": input_tokens,
                              "prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                              "prefill_chunk_size": generation.prefill_chunk_size,
                              "generated_tokens": 0, "raw_response": "", "failure_reason": None,
                              "input_messages": messages}
        if input_tokens > generation.max_input_tokens:
            self.last_metadata.update(failure_reason="prompt_overflow", planner_elapsed_s=time.perf_counter() - start)
            return invalid_prediction(config)
        inputs = inputs.to("cuda:0")
        constraints = self.output_constraint()
        generation_start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=generation.max_new_tokens,
                max_time=generation.max_time_s, use_cache=True,
                prefill_chunk_size=generation.prefill_chunk_size, logits_to_keep=1,
                **constraints,
                pad_token_id=self.tokenizer.eos_token_id, eos_token_id=self.tokenizer.eos_token_id)
        tokens = output[0, input_tokens:]
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        generation_elapsed = time.perf_counter() - generation_start
        prediction, reason = self.parse_output(text, config)
        hit_limit = len(tokens) >= generation.max_new_tokens and int(tokens[-1]) != self.tokenizer.eos_token_id
        if hit_limit:
            prediction, reason = invalid_prediction(config), "output_token_limit"
        elif prediction.status != "ok" and generation_elapsed >= generation.max_time_s:
            reason = "generation_time_budget"
        self.last_metadata.update(raw_response=text, generated_tokens=len(tokens), failure_reason=reason,
                                  planner_elapsed_s=elapsed, generation_elapsed_s=generation_elapsed, time_budget_exceeded=generation_elapsed >= generation.max_time_s)
        return prediction
