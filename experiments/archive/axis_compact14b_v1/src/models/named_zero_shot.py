"""Use the diagnosed named input/output on real scenes without calibration hints."""
import hashlib

from src.data.womd_dataset import Observation, Prediction, ProtocolConfig
from src.models.hf_zero_shot import FrozenTextPlanner
from src.models.zero_shot import FLAT_OUTPUT_INSTRUCTION, invalid_prediction, parse_trajectory, planning_messages, scene_text
from src.evaluation.named_axis_diagnostic import NAMED_OUTPUT_INSTRUCTION, named_output_model, named_output_pattern
from src.evaluation.named_input_diagnostic import named_ego_scene_text


class NamedTextPlanner(FrozenTextPlanner):
    """Keep standard Transformers generation and the validated named point format."""

    def build_messages(self, observation: Observation) -> tuple[list[dict], dict]:
        """Supply actual context; never add the synthetic constant-velocity task."""
        messages, diagnostics = planning_messages(
            observation, self.scene, flat_waypoints=True,
            prompt_revision=self.generation.prompt_revision)
        messages[0]['content'] = messages[0]['content'].replace(
            FLAT_OUTPUT_INSTRUCTION, NAMED_OUTPUT_INSTRUCTION)
        for old, new in [('The first output pair', 'The first output point'),
                         ('then one pair every', 'then one point every'),
                         ('Every pair uses', 'Every point uses')]:
            messages[0]['content'] = messages[0]['content'].replace(old, new)
        original, _ = scene_text(observation, self.scene)
        named, _ = named_ego_scene_text(observation, self.scene)
        assert messages[1]['content'].count(original) == 1
        messages[1]['content'] = messages[1]['content'].replace(original, named, 1)
        return messages, {**diagnostics, 'input_representation': 'womd_text_named_ego_v1',
                          'input_scene_sha256': hashlib.sha256(named.encode()).hexdigest()}

    def output_constraint(self) -> dict:
        """Use the exact fixed-time regex already checked with Qwen14B."""
        from lmformatenforcer import RegexParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        pattern = named_output_pattern()
        self.last_metadata['output_pattern_sha256'] = hashlib.sha256(pattern.encode()).hexdigest()
        return {'prefix_allowed_tokens_fn': build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer_data, RegexParser(pattern))}

    def parse_output(self, text: str, config: ProtocolConfig) -> tuple[Prediction, str | None]:
        """Reject incomplete JSON; pass only full validated XY to the evaluator."""
        import json
        try:
            parsed = named_output_model().model_validate_json(text)
            return parse_trajectory(json.dumps({'waypoints': [[p.x, p.y] for p in parsed.points]}), config)
        except ValueError:
            return invalid_prediction(config), 'schema_validation_failed'
