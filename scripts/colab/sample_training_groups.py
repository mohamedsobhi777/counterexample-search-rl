"""Standalone grouped training-policy sampling. No judge or optimizer runs here."""
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

root = Path('/content/icips-rl')
manifest = json.loads((root/'manifest.json').read_text())
requests = json.loads((root/'requests.json').read_text())
run = json.loads((root/'run.json').read_text())
config = manifest['config']
if manifest['role'] != 'training_policy_rollout_export' or config['role'] != 'training_policy_rollout_protocol':
    raise ValueError('Training-only rollout artifact required')
if hashlib.sha256((root/'requests.json').read_bytes()).hexdigest() != manifest['requests_sha256']:
    raise ValueError('Training request artifact changed')
if len(requests) != manifest['requests']: raise ValueError('Request count differs')
if config['enable_thinking'] or (config['temperature'], config['top_p'], config['top_k']) != (1., 1., 0):
    raise ValueError('Initial policy sampling requires the frozen full-softmax distribution')
groups = defaultdict(list)
for request in requests:
    if set(request) != {'id', 'source_sha256', 'split', 'group_id', 'sample_index', 'seed', 'messages', 'request_sha256'}:
        raise ValueError('Unexpected request fields')
    payload = {k: v for k, v in request.items() if k != 'request_sha256'}
    if hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() != request['request_sha256']:
        raise ValueError('Training request hash mismatch')
    if request['split'] != 'train' or len(request['messages']) != 1 or request['messages'][0]['role'] != 'user':
        raise ValueError('Held-out split or target-bearing conversation')
    groups[request['group_id']].append(request)
if len(groups) != manifest['groups']: raise ValueError('Group count differs')
for group in groups.values():
    if sorted(r['sample_index'] for r in group) != list(range(config['samples_per_source'])):
        raise ValueError('Incomplete or duplicated sample group')
    if any((r['id'], r['source_sha256'], r['messages']) !=
           (group[0]['id'], group[0]['source_sha256'], group[0]['messages']) for r in group):
        raise ValueError('Group mixes different prompts or candidates')
adapter = Path(run['adapter_path'])
if hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest() != config['adapter_sha256']:
    raise ValueError('Wrong rollout-policy adapter')
if Path(run['output_name']).name != run['output_name']: raise ValueError('Unsafe output name')
output = root/run['output_name']; output.mkdir(exist_ok=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
    'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, set_seed
from peft import PeftModel

tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'], token=False)
model = AutoModelForCausalLM.from_pretrained(config['model'], revision=config['revision'], token=False,
    torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa')
model = PeftModel.from_pretrained(model, str(adapter)); model.eval()
policy_generation = GenerationConfig(do_sample=True, max_new_tokens=config['max_new_tokens'],
    temperature=1., top_p=1., top_k=0, repetition_penalty=1.,
    eos_token_id=model.generation_config.eos_token_id,
    bos_token_id=model.generation_config.bos_token_id, pad_token_id=tokenizer.eos_token_id)
effective, _ = model._prepare_generation_config(policy_generation, use_model_defaults=False)
if (effective.temperature, effective.top_p, effective.top_k, effective.repetition_penalty,
        effective.do_sample) != (1., 1., 0, 1., True):
    raise ValueError('Effective sampling distribution differs from rollout protocol')
print('Verified full-softmax sampling: temperature=1, top_p=1, top_k=0', flush=True)
metadata = {'role': 'training_policy_rollout_samples',
    'manifest_sha256': hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
    'requests_sha256': manifest['requests_sha256'], 'config': config,
    'model_generation_defaults': model.generation_config.to_dict(),
    'effective_generation_config': effective.to_dict(), 'use_model_defaults': False,
    'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
    'packages': {'transformers': '4.57.1', 'peft': '0.17.1', 'accelerate': '1.10.1'}}
(output/'metadata.json').write_text(json.dumps(metadata, indent=2))
with (output/'samples.jsonl').open('x') as stream:
    for index, request in enumerate(requests):
        text = tokenizer.apply_chat_template(request['messages'], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        batch = tokenizer(text, return_tensors='pt').to(model.device)
        prompt_ids = batch['input_ids'][0].tolist()
        row = {k: request[k] for k in ['id', 'source_sha256', 'split', 'group_id', 'sample_index', 'seed', 'request_sha256']}
        row.update(prompt_ids=prompt_ids, completion_ids=[], prompt_tokens=len(prompt_ids),
                   generated_tokens=0, seconds=0., response='', truncated=False)
        if len(prompt_ids)+config['max_new_tokens'] > config['max_context_tokens']:
            row['status'] = 'context_limit'
        else:
            set_seed(request['seed']); torch.cuda.synchronize(); started = time.monotonic()
            with torch.inference_mode():
                result = model.generate(**batch, generation_config=policy_generation, use_model_defaults=False)
            torch.cuda.synchronize(); elapsed = time.monotonic()-started
            completion = result[0, len(prompt_ids):].tolist()
            row.update(status='generated', completion_ids=completion, generated_tokens=len(completion),
                seconds=elapsed, response=tokenizer.decode(completion, skip_special_tokens=True),
                truncated=len(completion)==config['max_new_tokens'])
        stream.write(json.dumps(row)+'\n'); stream.flush()
        print(index+1, '/', len(requests), request['id'], request['sample_index'], row['status'],
              row['generated_tokens'], flush=True)
(output/'complete.json').write_text(json.dumps({'requests': len(requests), 'groups': len(groups),
    'samples_sha256': hashlib.sha256((output/'samples.jsonl').read_bytes()).hexdigest()}, indent=2))
print('Training-policy samples saved. Local rewards and policy updates have not run.', flush=True)
