"""Synthetic time-varying calibration for the five-pair kinematic profile."""
import hashlib
import json
import math
import time

from src.data.womd_dataset import ProtocolConfig
from src.models.zero_shot import invalid_prediction
from src.evaluation.axis_diagnostic import CALIBRATION_INSTRUCTION, make_axis_observation
from src.evaluation.named_input_diagnostic import named_input_axis_messages
from src.models.hybrid_zero_shot import with_hybrid_output
from src.models.profile_zero_shot import PROFILE_STEPS, PROFILE_TIMES_S, with_profile_output, integrate_profile, profile_output_model, profile_output_pattern


CONSTANT_PROFILE_INSTRUCTION = CALIBRATION_INSTRUCTION.replace(
    'Return the required future positions in the declared current ego frame and time grid.',
    'Return five equal speeds and five zero curvatures at the fixed times 1..5 s; '
    'the generator computes future positions.').replace(
    'Do not include the current position as the first future point.',
    'Do not output positions or per-step motion parameters.')


SEMANTIC_PROFILE_INSTRUCTIONS = {
    'brake_to_stop': (
        'A stopped vehicle blocks your lane about twenty meters ahead. '
        'Brake steadily and reach a complete stop by the end of the five seconds. '
        'Do not steer.'
    ),
    'accelerate': (
        'The lane ahead is completely clear and there is no obstacle. '
        'Increase your speed steadily and smoothly throughout the five seconds. '
        'Do not steer.'
    ),
    'turn_then_straight': (
        'The road bends to the right at first and then becomes straight. '
        'Turn right during the early part of the horizon, then drive straight. '
        'Keep your speed unchanged.'
    ),
    'lane_change': (
        'A slow vehicle occupies your lane ahead while the adjacent lane is free. '
        'Move to the left, then settle back into a straight path. '
        'Keep your speed unchanged.'
    ),
}


def varying_profile_instruction(name: str) -> str:
    """Describe the situation; the model must derive the ten numbers itself."""
    scenario = SEMANTIC_PROFILE_INSTRUCTIONS[name]
    return (
        'This is a synthetic planning test. The scene text contains only the ego history; '
        'the situation below is the evidence you must use.' + scenario + ' '
        'Choose the five speeds and five curvatures yourself from this description. '
        'Do not copy any numbers from this instruction. '
        'Do not output positions or timestamps.'
    )


def profile_axis_messages(observation: object, scene: object, revision: str,
                          case_name: str | None = None) -> tuple[list[dict], dict]:
    """Preserve the named input; use a case-appropriate deterministic motion instruction."""
    messages, diagnostics = named_input_axis_messages(observation, scene, revision)
    system = messages[0]['content']
    assert system.count(CALIBRATION_INSTRUCTION) == 1
    if case_name is None:
        instruction = CONSTANT_PROFILE_INSTRUCTION
    else:
        instruction = varying_profile_instruction(case_name)
    messages[0]['content'] = system.replace(CALIBRATION_INSTRUCTION, instruction)
    messages = with_hybrid_output(messages)
    messages = with_profile_output(messages)
    return messages, {**diagnostics, 'output_representation': 'speed_curvature_profile_v1',
                      'waypoint_decoder': 'piecewise_ctrv_0.1s',
                      'profile_times_s': list(PROFILE_TIMES_S)}


def check_profile_tokenizer(tokenizer: object) -> dict:
    """Replay complete ten-number profiles through the pinned tokenizer and LMFE parser."""
    import torch
    from lmformatenforcer import RegexParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn)

    data = build_token_enforcer_tokenizer_data(tokenizer)
    cases = {
        'constant': [0.0] * (2 * PROFILE_STEPS),
        'varying': [8.0, 6.0, 4.0, 2.0, 0.0, -0.002, -0.002, -0.001, 0.0, 0.0],
    }
    counts = {}
    for name, values in cases.items():
        text = json.dumps({'profile': values}, separators=(',', ':'))
        profile_output_model().model_validate_json(text)
        callback = build_transformers_prefix_allowed_tokens_fn(
            data, RegexParser(profile_output_pattern()))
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
            'pattern_sha256': hashlib.sha256(profile_output_pattern().encode()).hexdigest()}


def score_profile_points(points: list, reference: tuple, tolerance_m: float = 0.25) -> dict:
    """Compare all fifty grid points with the ideal integration of the known profile."""
    if len(points) != 50 or len(reference) != 50:
        raise ValueError('Expected fifty generated and fifty reference points')
    distances = [math.dist(point, target) for point, target in zip(points, reference)]
    ade = sum(distances) / len(distances)
    return {'ade_m': ade, 'fde_5s_m': distances[-1],
            'within_tolerance': ade <= tolerance_m,
            'max_point_error_m': max(distances)}


def run_profile_axis_case(planner: object, name: str, vx: float, vy: float,
                          speeds: list, curvatures: list) -> dict:
    """Generate one constrained profile, integrate it and score all fifty points."""
    observation = make_axis_observation(vx, vy)
    messages, _ = profile_axis_messages(
        observation, planner.scene, planner.generation.prompt_revision, name)
    rendered = planner.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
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
        prediction, reason = invalid_prediction(ProtocolConfig()), 'output_token_limit'
    elif prediction.status != 'ok' and elapsed >= planner.generation.max_time_s:
        reason = 'generation_time_budget'

    reference = integrate_profile(observation, tuple(speeds), tuple(curvatures)).waypoints
    record = {
        'case': name, 'vx_mps': vx, 'vy_mps': vy,
        'true_speeds': list(speeds), 'true_curvatures': list(curvatures),
        'raw_response': raw, 'input_messages': messages,
        'prompt_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
        'output_representation': 'speed_curvature_profile_v1',
        'waypoint_decoder': 'piecewise_ctrv_0.1s',
        'output_pattern_sha256': output_pattern_sha256,
        'prompt_tokens': input_tokens, 'generated_tokens': len(tokens),
        'generation_elapsed_s': elapsed, 'status': prediction.status,
        'failure_reason': reason,
        'profile_diagnostics': {key: value for key, value in planner.last_metadata.items()
                                if key.startswith('profile_') or key in
                                ('speed_range_mps', 'curvature_range_1pm', 'profile_non_degenerate')},
    }
    if prediction.status == 'ok':
        points = [list(point) for point in prediction.waypoints]
        record.update(points=points, scores=score_profile_points(points, reference))
    return record
