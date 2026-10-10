"""Reproduce and prevent model-default overrides in pinned Transformers."""
import json
from pathlib import Path
from types import SimpleNamespace
from transformers import GenerationConfig
from transformers.generation.utils import GenerationMixin

root = Path('/content/icips-rl')
metadata = json.loads((root/'smoke-v1/metadata.json').read_text())
model_stub = SimpleNamespace(generation_config=GenerationConfig.from_dict(metadata['model_generation_defaults']))
requested = GenerationConfig.from_dict(metadata['effective_generation_config'])
before, _ = GenerationMixin._prepare_generation_config(model_stub, requested)
after, _ = GenerationMixin._prepare_generation_config(model_stub, requested, use_model_defaults=False)
fields = ['temperature', 'top_p', 'top_k', 'repetition_penalty', 'do_sample']
old = {k: getattr(before, k) for k in fields}
fixed = {k: getattr(after, k) for k in fields}
assert old['temperature'] == .6 and old['top_p'] == .95
assert fixed == dict(temperature=1., top_p=1., top_k=0, repetition_penalty=1., do_sample=True)
report = {'role': 'policy_sampling_configuration_diagnostic', 'before': old, 'after': fixed,
          'cause': 'Default-valued GenerationConfig fields inherit model defaults unless use_model_defaults=False.',
          'quarantined_run': 'smoke-v1'}
(root/'generation-config-diagnostic.json').write_text(json.dumps(report, indent=2))
(root/'smoke-v1/invalidated.json').write_text(json.dumps({'reason': report['cause'],
    'optimizer_eligible': False, 'completed_samples': len((root/'smoke-v1/samples.jsonl').read_text().splitlines())}, indent=2))
print(json.dumps(report))
