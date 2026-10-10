"""Frozen one-attempt untrained reasoning baseline; preserves every generated token."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
    'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, set_seed

root = Path('/content/icips-reasoning')
manifest = json.loads((root/'manifest.json').read_text())
run = json.loads((root/'run.json').read_text())
requests = json.loads((root/'requests.json').read_text())
if manifest['role'] != 'validation_episode_round' or len(requests) != manifest['active']:
    raise ValueError('Wrong or incomplete episode requests')
if hashlib.sha256((root/'requests.json').read_bytes()).hexdigest() != manifest['requests_sha256']:
    raise ValueError('Request artifact changed')
params = manifest['generation_config']
for name, key in [('runner.py','runner_sha256'), ('reasoning.py','boundary_helper_sha256'), ('config.json','reasoning_protocol_sha256')]:
    if hashlib.sha256((root/name).read_bytes()).hexdigest() != manifest[key]:
        raise ValueError('Frozen reasoning bundle changed: '+name)
config = json.loads((root/'config.json').read_text())
if config['role'] != 'reasoning_validation_protocol' or not params['enable_thinking']:
    raise ValueError('Wrong reasoning protocol')
if manifest['adapter_sha256'] is not None or manifest['round_index'] != 0 or manifest['mode'] != 'independent':
    raise ValueError('Only the untrained first independent attempt is supported')
if len(requests) != config['expected_candidates']:
    raise ValueError('Reasoning candidate coverage changed')
for key in ['model','revision','enable_thinking','temperature','top_p','top_k','min_p','max_context_tokens']:
    if params[key] != config[key]: raise ValueError('Reasoning parameters changed: '+key)
if params['max_new_tokens'] != config['per_attempt_tokens'] or manifest['seed'] != config['seed']:
    raise ValueError('Reasoning budget or seed changed')
sys.path.insert(0, str(root))
from reasoning import final_answer_tokens
output_name = run['output_name']
if Path(output_name).name != output_name: raise ValueError('Unsafe output name')
if run.get('adapter_path'): raise ValueError('Reasoning baseline must use the untrained checkpoint')
output = root/output_name; output.mkdir(exist_ok=False)
tokenizer = AutoTokenizer.from_pretrained(params['model'], revision=params['revision'], token=False)
model = AutoModelForCausalLM.from_pretrained(params['model'], revision=params['revision'],
    torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa', token=False)
model.eval()
end_think_id = tokenizer.convert_tokens_to_ids('</think>')
if tokenizer.encode('</think>', add_special_tokens=False) != [end_think_id]:
    raise ValueError('End-of-thinking boundary is not one tokenizer token')
generation = GenerationConfig(do_sample=True, max_new_tokens=params['max_new_tokens'],
    temperature=params['temperature'], top_p=params['top_p'], top_k=params['top_k'],
    min_p=params['min_p'], repetition_penalty=1.,
    eos_token_id=model.generation_config.eos_token_id,
    bos_token_id=model.generation_config.bos_token_id, pad_token_id=tokenizer.eos_token_id)
effective, _ = model._prepare_generation_config(generation, use_model_defaults=False)
for key in ['temperature','top_p','top_k','min_p','max_new_tokens']:
    if getattr(effective,key) != params[key]: raise ValueError('Effective decoding changed: '+key)
if not effective.do_sample or effective.repetition_penalty != 1.:
    raise ValueError('Unexpected sampling or repetition policy')
metadata = {'role': 'episode_round_inference', 'requests_sha256': manifest['requests_sha256'],
    'manifest_sha256': hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
    'adapter_sha256': None, 'parameters': params, 'round_index': manifest['round_index'],
    'effective_generation_config': effective.to_dict(), 'use_model_defaults': False,
    'seed': manifest['seed'], 'runner_sha256': manifest['runner_sha256'],
    'boundary_helper_sha256': manifest['boundary_helper_sha256'],
    'reasoning_protocol_sha256': manifest['reasoning_protocol_sha256'], 'end_think_id': end_think_id, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__}
(output/'metadata.json').write_text(json.dumps(metadata, indent=2))
seen = set()
with (output/'predictions.jsonl').open('x') as stream:
    for index, request in enumerate(requests):
        if set(request) != {'id', 'source_sha256', 'split', 'attempt', 'mode', 'max_new_tokens', 'messages', 'request_sha256'}:
            raise ValueError('Unexpected request fields')
        payload = {k: v for k, v in request.items() if k != 'request_sha256'}
        if hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() != request['request_sha256']:
            raise ValueError('Conversation hash mismatch')
        key = request['id'], request['source_sha256']
        if key in seen or request['split'] != 'validation' or request['attempt'] != manifest['round_index']:
            raise ValueError('Duplicate, held-out, or wrong-round request')
        seen.add(key)
        if request['max_new_tokens'] != params['max_new_tokens'] or request['mode'] != 'independent':
            raise ValueError('Action budget or mode differs from the one-attempt protocol')
        if len(request['messages']) != 1 or request['messages'][0]['role'] != 'user':
            raise ValueError('Reasoning baseline received unexpected history')
        text = tokenizer.apply_chat_template(request['messages'], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        batch = tokenizer(text, return_tensors='pt').to(model.device)
        prompt_tokens = batch['input_ids'].shape[1]
        seed = (manifest['seed']+int(hashlib.sha256((''.join(key)).encode()).hexdigest()[:8],16)
                +request['attempt']*1_000_003) % 2**32
        row = {k: request[k] for k in ['id', 'source_sha256', 'attempt', 'request_sha256']}
        row.update(prompt_tokens=prompt_tokens, generated_tokens=0, seconds=0.0, response='', seed=seed)
        if prompt_tokens+request['max_new_tokens'] > params['max_context_tokens']:
            row.update(status='context_limit', generated_ids=[], raw_response='',
                **{k:v for k,v in final_answer_tokens([], end_think_id).items() if k != 'answer_ids'})
        else:
            set_seed(seed); torch.cuda.synchronize(); started = time.monotonic()
            with torch.inference_mode():
                result = model.generate(**batch, generation_config=generation, use_model_defaults=False)
            torch.cuda.synchronize(); ids = result[0, prompt_tokens:].tolist()
            boundary = final_answer_tokens(ids, end_think_id)
            row.update(status='generated', seconds=time.monotonic()-started,
                response=tokenizer.decode(boundary['answer_ids'], skip_special_tokens=True),
                raw_response=tokenizer.decode(ids, skip_special_tokens=True), generated_ids=ids,
                truncated=len(ids)==request['max_new_tokens'],
                **{k:v for k,v in boundary.items() if k != 'answer_ids'})
        stream.write(json.dumps(row)+'\n'); stream.flush()
        print(index+1, '/', len(requests), request['id'], row['status'], row['generated_tokens'], flush=True)
(output/'complete.json').write_text(json.dumps({'examples': len(requests),
    'predictions_sha256': hashlib.sha256((output/'predictions.jsonl').read_bytes()).hexdigest()}, indent=2))
print('Round inference complete; local independent judging remains required.', flush=True)
