"""Standalone one-attempt validation inference. No contestant programs execute here."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
                'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

root = Path('/content/icips-validation')
manifest = json.loads((root/'manifest.json').read_text())
inference = root/'inference.json'
if hashlib.sha256(inference.read_bytes()).hexdigest() != manifest['inference_sha256']:
    raise ValueError('Inference export hash mismatch')
items = json.loads(inference.read_text())
if manifest['role'] != 'validation_inference_export' or len(items) != manifest['examples']:
    raise ValueError('Export metadata mismatch')
params = manifest['config']['inference']
run_config = json.loads((root/'run.json').read_text()) if (root/'run.json').exists() else {}
output_name = run_config.get('output_name', 'result')
if Path(output_name).name != output_name:
    raise ValueError('Output name must be a plain directory name')
output = root/output_name
output.mkdir(exist_ok=False)
tokenizer = AutoTokenizer.from_pretrained(params['model'], revision=params['revision'], token=False)
model = AutoModelForCausalLM.from_pretrained(params['model'], revision=params['revision'],
    torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa', token=False)
adapter = Path(run_config.get('adapter_path', str(root/'adapter')))
if run_config.get('base_only') and 'adapter_path' in run_config:
    raise ValueError('Conflicting base-only and adapter settings')
if 'adapter_path' in run_config and not adapter.exists():
    raise ValueError('Requested adapter is missing')
use_adapter = not run_config.get('base_only', False) and adapter.exists()
if use_adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(adapter))
model.eval()
metadata = {'role': 'validation_inference', 'model': params['model'], 'revision': params['revision'],
    'parameters': params, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
    'inference_sha256': manifest['inference_sha256'], 'adapter': use_adapter,
    'prompt_variant': manifest['config'].get('prompt_variant', 'original'),
    'adapter_sha256': hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest() if use_adapter else None}
(output/'metadata.json').write_text(json.dumps(metadata, indent=2))
with (output/'predictions.jsonl').open('x') as stream:
    for index, item in enumerate(items):
        if set(item) != {'id', 'source_sha256', 'split', 'prompt'} or item['split'] != 'validation':
            raise ValueError('Unexpected fields or partition in inference export')
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': item['prompt']}],
            tokenize=False, add_generation_prompt=True, enable_thinking=params['enable_thinking'])
        batch = tokenizer(text, return_tensors='pt').to(model.device)
        prompt_tokens = batch['input_ids'].shape[1]
        seed = (20261010 + int(hashlib.sha256((item['id']+item['source_sha256']).encode()).hexdigest()[:8], 16)) % 2**32
        row = {'id': item['id'], 'source_sha256': item['source_sha256'], 'seed': seed,
            'prompt_sha256': hashlib.sha256(item['prompt'].encode()).hexdigest(),
            'prompt_tokens': prompt_tokens, 'generated_tokens': 0, 'seconds': 0.0, 'response': ''}
        if prompt_tokens + params['max_new_tokens'] > params['max_context_tokens']:
            row['status'] = 'context_limit'
        else:
            set_seed(seed)
            torch.cuda.synchronize(); started = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**batch, max_new_tokens=params['max_new_tokens'], do_sample=True,
                    temperature=params['temperature'], top_p=params['top_p'], top_k=params['top_k'],
                    pad_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            ids = generated[0, prompt_tokens:]
            row.update(status='generated', response=tokenizer.decode(ids, skip_special_tokens=True),
                generated_tokens=len(ids), seconds=time.monotonic()-started,
                truncated=len(ids) == params['max_new_tokens'])
        stream.write(json.dumps(row)+'\n'); stream.flush()
        print(index+1, '/', len(items), item['id'], row['status'], row['generated_tokens'], flush=True)
(output/'complete.json').write_text(json.dumps({'examples': len(items),
    'predictions_sha256': hashlib.sha256((output/'predictions.jsonl').read_bytes()).hexdigest()}, indent=2))
print('Inference complete; local independent judging still required.', flush=True)
