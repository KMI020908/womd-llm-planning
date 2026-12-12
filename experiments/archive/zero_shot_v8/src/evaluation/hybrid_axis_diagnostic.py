"""Synthetic constant-velocity checks for hybrid speed/curvature generation."""
import hashlib
import json
import time

from src.data.womd_dataset import ProtocolConfig
from src.models.zero_shot import SceneTextConfig, invalid_prediction, scene_text
from src.models.hybrid_zero_shot import hybrid_output_model, hybrid_output_pattern, with_hybrid_output
from src.evaluation.axis_diagnostic import make_axis_observation, score_axis_points
from src.evaluation.named_input_diagnostic import named_input_axis_messages, named_ego_scene_text


def hybrid_axis_messages(observation: object, scene: SceneTextConfig,
                         revision: str) -> tuple[list[dict], dict]:
    """Preserve the named-input request, replacing only output and calibration wording."""
    messages, diagnostics = named_input_axis_messages(observation, scene, revision)
    messages = with_hybrid_output(messages)
    replacements = {
        'Return the required future positions in the declared current ego frame and time grid.':
            'Return the constant scalar speed and zero path curvature; the generator computes future positions.',
        'Do not include the current position as the first future point.':
            'Do not output positions or per-step motion parameters.',
    }
    for old, new in replacements.items():
        assert messages[0]['content'].count(old) == 1, old
        messages[0]['content'] = messages[0]['content'].replace(old, new)
    return messages, diagnostics


def check_hybrid_tokenizer(tokenizer: object) -> dict:
    """Replay complete motion answers through the pinned tokenizer and LMFE parser."""
    import torch
    from lmformatenforcer import RegexParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn)

    data = build_token_enforcer_tokenizer_data(tokenizer)
    cases = {
        'zero': {'speed_mps': 0.00, 'curvature_1pm': 0.0000},
        'signed': {'speed_mps': 5.25, 'curvature_1pm': -0.0123},
    }
    counts = {}
    for name, payload in cases.items():
        text = json.dumps(payload, separators=(',', ':'))
        hybrid_output_model().model_validate_json(text)
        callback = build_transformers_prefix_allowed_tokens_fn(
            data, RegexParser(hybrid_output_pattern()))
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
            'pattern_sha256': hashlib.sha256(hybrid_output_pattern().encode()).hexdigest()}


def run_hybrid_axis_case(planner: object, name: str, vx: float, vy: float) -> dict:
    """Generate two motion parameters once, integrate fifty points and score every step."""
    observation = make_axis_observation(vx, vy)
    messages, _ = hybrid_axis_messages(observation, planner.scene, planner.generation.prompt_revision)
    rendered = planner.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = planner.tokenizer(rendered, return_tensors='pt', truncation=False)
    input_tokens = inputs.input_ids.shape[1]
    assert input_tokens <= planner.generation.max_input_tokens
    planner.last_metadata = {}
    constraints = planner.output_constraint()
    output_pattern_sha256 = planner.last_metadata['output_pattern_sha256']
    inputs = inputs.to('cuda:0')
    planner.torch.cuda.synchronize()
    start = time.perf_counter()
    with planner.torch.inference_mode():
        output = planner.model.generate(
            **inputs, do_sample=False, num_beams=1,
            max_new_tokens=planner.generation.max_new_tokens,
            max_time=planner.generation.max_time_s, use_cache=True,
            prefill_chunk_size=planner.generation.prefill_chunk_size, logits_to_keep=1,
            **constraints, pad_token_id=planner.tokenizer.eos_token_id,
            eos_token_id=planner.tokenizer.eos_token_id)
    tokens = output[0, input_tokens:]
    raw = planner.tokenizer.decode(tokens, skip_special_tokens=True)
    planner.torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    planner._motion_observation = observation
    prediction, reason = planner.parse_output(raw, ProtocolConfig())
    if len(tokens) >= planner.generation.max_new_tokens and int(tokens[-1]) != planner.tokenizer.eos_token_id:
        prediction = invalid_prediction(ProtocolConfig())
        reason = 'output_token_limit'
    elif prediction.status != 'ok' and elapsed >= planner.generation.max_time_s:
        reason = 'generation_time_budget'
    record = {
        'case': name, 'vx_mps': vx, 'vy_mps': vy, 'raw_response': raw,
        'input_messages': messages,
        'prompt_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
        'scene_sha256': hashlib.sha256(scene_text(observation, planner.scene)[0].encode()).hexdigest(),
        'input_scene_sha256': hashlib.sha256(
            named_ego_scene_text(observation, planner.scene)[0].encode()).hexdigest(),
        'input_representation': 'womd_text_named_ego_v1',
        'output_representation': 'speed_curvature_v1',
        'waypoint_decoder': 'constant_speed_curvature_ctrv_0.1s',
        'output_pattern_sha256': output_pattern_sha256,
        'prompt_tokens': input_tokens, 'generated_tokens': len(tokens),
        'generation_elapsed_s': elapsed, 'status': prediction.status,
        'failure_reason': reason}
    if prediction.status == 'ok':
        points = [list(point) for point in prediction.waypoints]
        record.update(points=points, scores=score_axis_points(points, vx, vy))
    return record
