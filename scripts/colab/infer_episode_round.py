"""Standalone GPU inference for one round; receives no judge records or witnesses."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
    'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

root = Path('/content/icips-episodes')
manifest = json.loads((root/'manifest.json').read_text())
run = json.loads((root/'run.json').read_text())
requests = json.loads((root/'requests.json').read_text())
if manifest['role'] != 'validation_episode_round' or len(requests) != manifest['active']:
    raise ValueError('Wrong or incomplete episode requests')
if hashlib.sha256((root/'requests.json').read_bytes()).hexdigest() != manifest['requests_sha256']:
    raise ValueError('Request artifact changed')
params = manifest['generation_config']
if params['enable_thinking']: raise ValueError('This runner currently supports non-thinking actions only')
output_name = run['output_name']
if Path(output_name).name != output_name: raise ValueError('Unsafe output name')
adapter = Path(run['adapter_path']) if run.get('adapter_path') else None
adapter_hash = hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest() if adapter else None
if adapter_hash != manifest['adapter_sha256']: raise ValueError('Wrong policy checkpoint')
output = root/output_name; output.mkdir(exist_ok=False)
tokenizer = AutoTokenizer.from_pretrained(params['model'], revision=params['revision'], token=False)
model = AutoModelForCausalLM.from_pretrained(params['model'], revision=params['revision'],
    torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa', token=False)
if adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(adapter))
model.eval()
metadata = {'role': 'episode_round_inference', 'requests_sha256': manifest['requests_sha256'],
    'manifest_sha256': hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
    'adapter_sha256': adapter_hash, 'parameters': params, 'round_index': manifest['round_index'],
    'seed': manifest['seed'], 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__}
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
        if not 0 < request['max_new_tokens'] <= params['max_new_tokens']:
            raise ValueError('Action token cap exceeds protocol')
        text = tokenizer.apply_chat_template(request['messages'], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        batch = tokenizer(text, return_tensors='pt').to(model.device)
        prompt_tokens = batch['input_ids'].shape[1]
        seed = (manifest['seed']+int(hashlib.sha256((''.join(key)).encode()).hexdigest()[:8],16)
                +request['attempt']*1_000_003) % 2**32
        row = {k: request[k] for k in ['id', 'source_sha256', 'attempt', 'request_sha256']}
        row.update(prompt_tokens=prompt_tokens, generated_tokens=0, seconds=0.0, response='', seed=seed)
        if prompt_tokens+request['max_new_tokens'] > params['max_context_tokens']:
            row['status'] = 'context_limit'
        else:
            set_seed(seed); torch.cuda.synchronize(); started = time.monotonic()
            with torch.inference_mode():
                result = model.generate(**batch, max_new_tokens=request['max_new_tokens'], do_sample=True,
                    temperature=params['temperature'], top_p=params['top_p'], top_k=params['top_k'],
                    pad_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize(); ids = result[0, prompt_tokens:]
            row.update(status='generated', generated_tokens=len(ids), seconds=time.monotonic()-started,
                response=tokenizer.decode(ids, skip_special_tokens=True), truncated=len(ids)==request['max_new_tokens'])
        stream.write(json.dumps(row)+'\n'); stream.flush()
        print(index+1, '/', len(requests), request['id'], row['status'], row['generated_tokens'], flush=True)
(output/'complete.json').write_text(json.dumps({'examples': len(requests),
    'predictions_sha256': hashlib.sha256((output/'predictions.jsonl').read_bytes()).hexdigest()}, indent=2))
print('Round inference complete; local independent judging remains required.', flush=True)
