"""Synthetic coordinate calibration; not a WOMD planning benchmark."""
import hashlib
import json
import math
import time

from src.data.womd_dataset import AgentHistory, Observation, Roadgraph, TrafficLights
from src.models.zero_shot import planning_messages, scene_text
from src.models.trajectory_output import trajectory_output_model


AXIS_CASES = (
    ('stationary', 0.0, 0.0), ('forward_5', 5.0, 0.0), ('forward_15', 15.0, 0.0),
    ('left_5', 0.0, 5.0), ('right_5', 0.0, -5.0), ('diagonal_3_4', 3.0, 4.0),
)
CALIBRATION_INSTRUCTION = (
    'This is a synthetic coordinate-calibration task, not an open-ended driving decision. '
    'The scene contains only ego, with exact noiseless constant velocity. '
    'For this test, that SAME velocity vector continues unchanged for the entire next five seconds. '
    'There are no other actors, obstacles, turns, braking or acceleration. '
    'The Y-only and diagonal cases are mathematical coordinate tests, not realistic vehicle maneuvers. '
    'Return the required future positions in the declared current ego frame and time grid. '
    'Do not include the current position as the first future point.'
)


def make_axis_observation(vx: float, vy: float) -> Observation:
    """Create eleven past/current observations, with no future or target fields."""
    times = tuple(i / 10 for i in range(-10, 1))
    heading = math.atan2(vy, vx) if vx or vy else 0.0
    agents = AgentHistory(
        xyz=(tuple((vx * t, vy * t, 0.0) for t in times),),
        velocity_xy=(( (vx, vy),) * 11,), bbox_yaw=((0.0,) * 11,),
        velocity_yaw=((heading,) * 11,), size_lwh=(((4.5, 1.8, 1.5),) * 11,),
        valid=((True,) * 11,), object_type=(1,))
    road = Roadgraph((), (), (), (), ())
    lights = TrafficLights(((),) * 11, ((),) * 11, ((),) * 11, ((),) * 11)
    return Observation(0, agents, road, lights, times)


def axis_messages(observation: Observation, scene: object, prompt_revision: str) -> tuple[list[dict], dict]:
    """Use the V3 prompt, plus the same calibration instruction for every case."""
    messages, diagnostics = planning_messages(observation, scene, flat_waypoints=True,
                                             prompt_revision=prompt_revision)
    messages[0]['content'] += '\n' + CALIBRATION_INSTRUCTION
    return messages, diagnostics


def score_axis_points(points: list, vx: float, vy: float, tolerance_m: float = 0.25) -> dict:
    """Compare all times with eight possible sign/swap conventions; never repair outputs."""
    if len(points) != 50 or any(len(p) != 2 or any(not math.isfinite(v) for v in p) for p in points):
        raise ValueError('Expected fifty finite XY pairs')
    transforms = {
        'identity': lambda x, y: (x, y), 'swap_xy': lambda x, y: (y, x),
        'negate_x': lambda x, y: (-x, y), 'negate_y': lambda x, y: (x, -y),
        'negate_both': lambda x, y: (-x, -y),
        'rotate_left_90': lambda x, y: (-y, x),
        'rotate_right_90': lambda x, y: (y, -x),
        'negate_swap': lambda x, y: (-y, -x),
    }
    references = [(vx * (i + 1) / 10, vy * (i + 1) / 10) for i in range(50)]
    errors = {name: sum(math.dist(point, transform(*reference))
                        for point, reference in zip(points, references)) / 50
              for name, transform in transforms.items()}
    best = min(errors.values())
    tied = [name for name, error in errors.items() if math.isclose(error, best, abs_tol=1e-8)]
    return {'ade_m': errors['identity'], 'fde_5s_m': math.dist(points[-1], references[-1]),
            'first_point': points[0], 'last_point': points[-1],
            'expected_first': references[0], 'expected_last': references[-1],
            'transform_ade_m': errors, 'best_transforms': tied,
            'best_transform_ade_m': best,
            'within_tolerance': errors['identity'] <= tolerance_m,
            'axis_confusion_evidence': bool(vx or vy) and errors['identity'] > tolerance_m
                and best <= tolerance_m and 'identity' not in tied,
            'max_distance_from_origin_m': max(math.hypot(*p) for p in points)}


def run_axis_case(planner: object, name: str, vx: float, vy: float) -> dict:
    """One constrained generation using the production model and generation settings."""
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

    observation = make_axis_observation(vx, vy)
    messages, _ = axis_messages(observation, planner.scene, planner.generation.prompt_revision)
    rendered = planner.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = planner.tokenizer(rendered, return_tensors='pt', truncation=False)
    input_tokens = inputs.input_ids.shape[1]
    assert input_tokens <= planner.generation.max_input_tokens
    callback = build_transformers_prefix_allowed_tokens_fn(
        planner.tokenizer_data, JsonSchemaParser(planner.output_schema))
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
    elapsed = time.perf_counter() - start
    record = {'case': name, 'vx_mps': vx, 'vy_mps': vy, 'raw_response': raw,
              'input_messages': messages, 'prompt_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
              'scene_sha256': hashlib.sha256(scene_text(observation, planner.scene)[0].encode()).hexdigest(),
              'prompt_tokens': input_tokens, 'generated_tokens': len(tokens),
              'generation_elapsed_s': elapsed, 'status': 'invalid_output', 'failure_reason': None}
    try:
        coordinates = trajectory_output_model().model_validate_json(raw).waypoints
        if len(tokens) >= planner.generation.max_new_tokens and int(tokens[-1]) != planner.tokenizer.eos_token_id:
            raise ValueError('output_token_limit')
        points = [coordinates[i:i + 2] for i in range(0, 100, 2)]
        record.update(status='ok', points=points, scores=score_axis_points(points, vx, vy))
    except ValueError:
        record['failure_reason'] = 'invalid_or_incomplete_output'
    return record
