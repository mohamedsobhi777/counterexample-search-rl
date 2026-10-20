"""Sample one scheduled training round from a merged copy of the current RLOO adapter (local GPU).

Mirrors scripts/colab/sample_training_groups.py: full-softmax sampling, one request at a time
with the request's own seed, and the same sample/metadata/complete layout so the unchanged
semantic reward judge can score it. Merging only speeds up generation.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--rollouts', type=Path, required=True)
p.add_argument('--adapter', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((a.rollouts/'manifest.json').read_text()); config = manifest['config']
requests = json.loads((a.rollouts/'requests.json').read_text())
if digest(a.rollouts/'requests.json') != manifest['requests_sha256'] or digest(a.adapter/'adapter_model.safetensors') != config['adapter_sha256']:
    raise ValueError('Rollout export or adapter changed')
a.output.mkdir(parents=True, exist_ok=False)
tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'], token=False)
model = AutoModelForCausalLM.from_pretrained(config['model'], revision=config['revision'], token=False,
    torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa')
model = PeftModel.from_pretrained(model, str(a.adapter)).merge_and_unload(); model.eval()
generation = GenerationConfig(do_sample=True, max_new_tokens=config['max_new_tokens'], temperature=1., top_p=1., top_k=0,
    repetition_penalty=1., eos_token_id=model.generation_config.eos_token_id,
    bos_token_id=model.generation_config.bos_token_id, pad_token_id=tokenizer.eos_token_id)
effective, _ = model._prepare_generation_config(generation, use_model_defaults=False)
if (effective.temperature, effective.top_p, effective.top_k, effective.repetition_penalty, effective.do_sample) != (1., 1., 0, 1., True):
    raise ValueError('Effective sampling distribution differs from rollout protocol')
metadata = {'role': 'training_policy_rollout_samples', 'manifest_sha256': digest(a.rollouts/'manifest.json'),
    'requests_sha256': manifest['requests_sha256'], 'config': config, 'model_generation_defaults': model.generation_config.to_dict(),
    'effective_generation_config': effective.to_dict(), 'use_model_defaults': False, 'merged_adapter': True,
    'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__}
(a.output/'metadata.json').write_text(json.dumps(metadata, indent=2))
groups = set()
with (a.output/'samples.jsonl').open('x') as stream:
    for index, request in enumerate(requests):
        groups.add(request['group_id'])
        text = tokenizer.apply_chat_template(request['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        batch = tokenizer(text, return_tensors='pt').to('cuda')
        prompt_ids = batch['input_ids'][0].tolist()
        row = {k: request[k] for k in ['id', 'source_sha256', 'split', 'group_id', 'sample_index', 'seed', 'request_sha256']}
        row.update(prompt_ids=prompt_ids, completion_ids=[], prompt_tokens=len(prompt_ids), generated_tokens=0, seconds=0., response='', truncated=False)
        if len(prompt_ids)+config['max_new_tokens'] > config['max_context_tokens']:
            row['status'] = 'context_limit'
        else:
            set_seed(request['seed']); torch.cuda.synchronize(); started = time.monotonic()
            with torch.inference_mode():
                result = model.generate(**batch, generation_config=generation, use_model_defaults=False)
            torch.cuda.synchronize(); elapsed = time.monotonic()-started
            completion = result[0, len(prompt_ids):].tolist()
            row.update(status='generated', completion_ids=completion, generated_tokens=len(completion), seconds=elapsed,
                       response=tokenizer.decode(completion, skip_special_tokens=True), truncated=len(completion) == config['max_new_tokens'])
        stream.write(json.dumps(row)+'\n'); stream.flush()
        print(index+1, '/', len(requests), request['id'], request['sample_index'], row['status'], row['generated_tokens'], flush=True)
(a.output/'complete.json').write_text(json.dumps({'requests': len(requests), 'groups': len(groups),
    'samples_sha256': digest(a.output/'samples.jsonl')}, indent=2))
