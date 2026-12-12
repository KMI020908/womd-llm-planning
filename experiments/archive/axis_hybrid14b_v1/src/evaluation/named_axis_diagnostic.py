"""One named-point output ablation for the existing synthetic axis cases."""
import hashlib
import json
import re
import time
from typing import Callable

from src.models.zero_shot import FLAT_OUTPUT_INSTRUCTION, scene_text
from src.evaluation.axis_diagnostic import axis_messages, make_axis_observation, score_axis_points


NAMED_OUTPUT_INSTRUCTION = '''Return ONLY a compact JSON object with the single key "points" and exactly 50 point objects.
Each point has keys "t", "x", "y" in that order. The time t is in seconds and fixed by point index:
0.1,0.2,...,5.0. Each x,y is the absolute position in meters within the SAME CURRENT ego frame,
not a displacement between consecutive steps. Use two decimal places for x and y.
No markdown, explanation, extra keys, or missing points. No current-time point.'''


def named_output_model() -> type:
    """Validate fifty named points, finite coordinates and the exact ordered time grid."""
    from typing import Annotated
    from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

    class Point(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        t: FiniteFloat
        x: FiniteFloat
        y: FiniteFloat

    class NamedTrajectory(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        points: Annotated[list[Point], Field(min_length=50, max_length=50)]

        @model_validator(mode='after')
        def check_time_grid(self):
            if any(point.t != (i + 1) / 10 for i, point in enumerate(self.points)):
                raise ValueError('Incorrect point timestamps or order')
            return self

    return NamedTrajectory


def named_output_pattern() -> str:
    """Use LMFE's ready RegexParser to fix field order and each timestamp exactly."""
    number = r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
    points = []
    for i in range(1, 51):
        prefix = '{"t":' + f'{i / 10:.1f}' + ',"x":'
        points.append(re.escape(prefix) + number + re.escape(',"y":') + number + re.escape('}'))
    return re.escape('{"points":[') + re.escape(',').join(points) + re.escape(']}')


def named_axis_messages(observation: object, scene: object, revision: str) -> tuple[list[dict], dict]:
    """Change only the output-format wording of the frozen calibration request."""
    messages, diagnostics = axis_messages(observation, scene, revision)
    assert FLAT_OUTPUT_INSTRUCTION in messages[0]['content']
    messages[0]['content'] = messages[0]['content'].replace(FLAT_OUTPUT_INSTRUCTION, NAMED_OUTPUT_INSTRUCTION)
    messages[0]['content'] = messages[0]['content'].replace('The first output pair', 'The first output point')
    messages[0]['content'] = messages[0]['content'].replace('then one pair every', 'then one point every')
    messages[0]['content'] = messages[0]['content'].replace('Every pair uses', 'Every point uses')
    return messages, diagnostics


def check_named_tokenizer(tokenizer: object) -> dict:
    """Replay finite diverse numbers with the pinned Qwen tokenizer and fixed times."""
    import torch
    from lmformatenforcer import RegexParser
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn

    data = build_token_enforcer_tokenizer_data(tokenizer)
    cases = {'zero': (0.0, 0.0), 'signed': (1.23, -0.45)}
    counts = {}
    for name, (x, y) in cases.items():
        text = json.dumps({'points': [{'t': i / 10, 'x': round(x * i, 2), 'y': round(y * i, 2)}
                                     for i in range(1, 51)]}, separators=(',', ':'))
        assert len(named_output_model().model_validate_json(text).points) == 50
        callback = build_transformers_prefix_allowed_tokens_fn(data, RegexParser(named_output_pattern()))
        sequence = tokenizer('Synthetic format check:', add_special_tokens=False).input_ids
        tokens = tokenizer(text, add_special_tokens=False).input_ids
        allowed = callback(0, torch.tensor(sequence))
        for index, token in enumerate(tokens):
            assert token in allowed, (name, index, tokenizer.decode([token]))
            sequence.append(token)
            allowed = callback(0, torch.tensor(sequence))
        assert tokenizer.eos_token_id in allowed
        counts[name] = len(tokens)
    return {'passed': True, 'output_token_counts': counts,
            'pattern_sha256': hashlib.sha256(named_output_pattern().encode()).hexdigest()}


def run_named_axis_case(planner: object, name: str, vx: float, vy: float,
                        message_builder: Callable | None = None) -> dict:
    """Generate named points once, then score their XY with the unchanged scorer."""
    from lmformatenforcer import RegexParser
    from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

    observation = make_axis_observation(vx, vy)
    message_builder = message_builder or named_axis_messages
    messages, _ = message_builder(observation, planner.scene, planner.generation.prompt_revision)
    rendered = planner.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = planner.tokenizer(rendered, return_tensors='pt', truncation=False)
    input_tokens = inputs.input_ids.shape[1]
    assert input_tokens <= planner.generation.max_input_tokens
    callback = build_transformers_prefix_allowed_tokens_fn(planner.tokenizer_data, RegexParser(named_output_pattern()))
    inputs = inputs.to('cuda:0')
    planner.torch.cuda.synchronize()
    start = time.perf_counter()
    with planner.torch.inference_mode():
        output = planner.model.generate(
            **inputs, do_sample=False, num_beams=1, max_new_tokens=planner.generation.max_new_tokens,
            max_time=planner.generation.max_time_s, use_cache=True,
            prefill_chunk_size=planner.generation.prefill_chunk_size, logits_to_keep=1,
            prefix_allowed_tokens_fn=callback,
            pad_token_id=planner.tokenizer.eos_token_id, eos_token_id=planner.tokenizer.eos_token_id)
    tokens = output[0, input_tokens:]
    raw = planner.tokenizer.decode(tokens, skip_special_tokens=True)
    planner.torch.cuda.synchronize()
    record = {'case': name, 'vx_mps': vx, 'vy_mps': vy, 'raw_response': raw, 'input_messages': messages,
              'prompt_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
              'scene_sha256': hashlib.sha256(scene_text(observation, planner.scene)[0].encode()).hexdigest(),
              'prompt_tokens': input_tokens, 'generated_tokens': len(tokens),
              'generation_elapsed_s': time.perf_counter() - start,
              'status': 'invalid_output', 'failure_reason': None}
    try:
        output_points = named_output_model().model_validate_json(raw).points
        if len(tokens) >= planner.generation.max_new_tokens and int(tokens[-1]) != planner.tokenizer.eos_token_id:
            raise ValueError('output_token_limit')
        points = [[p.x, p.y] for p in output_points]
        record.update(status='ok', points=points, scores=score_axis_points(points, vx, vy))
    except ValueError:
        record['failure_reason'] = 'invalid_or_incomplete_output'
    return record
