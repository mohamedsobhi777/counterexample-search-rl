"""Standalone Colab SFT development run. Upload data/config before executing.

Only completion tokens receive loss. Overlength examples are excluded and logged,
never truncated. This initial run checks training mechanics, not generalization.
"""
import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
                'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

root = Path('/content/icips-sft')
config = json.loads((root / 'config.json').read_text())
manifest = json.loads((root / 'manifest.json').read_text())
dataset_path = root / 'train.jsonl'
dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
if dataset_hash != manifest['dataset_sha256']:
    raise ValueError('Training dataset hash mismatch')
if config.get('expected_dataset_sha256', dataset_hash) != dataset_hash:
    raise ValueError('Recipe refers to a different training dataset')
manifest_hash = hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
if config.get('expected_manifest_sha256', manifest_hash) != manifest_hash:
    raise ValueError('Recipe refers to a different export manifest')
if manifest['role'] != 'supervised_training_export':
    raise ValueError('Not a supervised training export')
output = root / 'result'
output.mkdir(exist_ok=False)
set_seed(config['seed'])
tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'], token=False)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
rows = []; audit = []
for line in dataset_path.read_text().splitlines():
    record = json.loads(line)
    if record['split'] != 'train':
        raise ValueError('Refusing held-out data')
    messages = record['messages']
    prefix = tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError('Chat-template prefix mismatch or empty completion')
    keep = len(full) <= config['max_length']
    audit.append({'id': record['id'], 'source_sha256': record['source_sha256'],
                  'prompt_tokens': len(prefix), 'target_tokens': len(full)-len(prefix),
                  'total_tokens': len(full), 'included': keep})
    if keep:
        rows.append({'input_ids': full, 'attention_mask': [1]*len(full),
                     'labels': [-100]*len(prefix)+full[len(prefix):]})
(output / 'token-audit.json').write_text(json.dumps(audit, indent=2))
if len(audit) != manifest['examples']:
    raise ValueError('Manifest example count mismatch')
if not rows:
    raise ValueError('No examples fit the configured context')
if 'expected_included_examples' in config and len(rows) != config['expected_included_examples']:
    raise ValueError('Context filtering changed the frozen training condition')
if 'expected_excluded_examples' in config and len(audit)-len(rows) != config['expected_excluded_examples']:
    raise ValueError('Unexpected context exclusions')
print('Token audit:', len(rows), 'included;', len(audit)-len(rows), 'excluded;',
      'max tokens', max(r['total_tokens'] for r in audit), flush=True)

def collate(batch):
    size = max(len(r['input_ids']) for r in batch)
    return {key: torch.tensor([r[key]+[pad]*(size-len(r[key])) for r in batch], dtype=torch.long)
            for key, pad in [('input_ids', tokenizer.pad_token_id), ('attention_mask', 0), ('labels', -100)]}

model = AutoModelForCausalLM.from_pretrained(config['model'], revision=config['revision'],
    torch_dtype=torch.bfloat16, attn_implementation='sdpa', token=False)
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=config['lora_rank'], lora_alpha=config['lora_alpha'],
    lora_dropout=0.05, target_modules='all-linear', bias='none', task_type='CAUSAL_LM'))
trainable, total = model.get_nb_trainable_parameters()
args = TrainingArguments(output_dir=str(output / 'checkpoints'),
    per_device_train_batch_size=1, gradient_accumulation_steps=config['gradient_accumulation'],
    learning_rate=config['learning_rate'], max_steps=config['max_steps'],
    num_train_epochs=config['epochs'], warmup_ratio=0.05, lr_scheduler_type='cosine',
    bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
    logging_steps=1, save_strategy=config.get('save_strategy', 'no'), save_total_limit=3,
    report_to='none', seed=config['seed'], data_seed=config['seed'],
    dataloader_num_workers=0, remove_unused_columns=False, optim='adamw_torch',
    label_names=['labels'])
trainer = Trainer(model=model, args=args, train_dataset=rows, data_collator=collate)
exposure = dict(forwards=0, examples=0, input_tokens=0, target_tokens=0)
def count_training_forward(module, positional, keywords):
    if not module.training or 'labels' not in keywords: return
    exposure['forwards'] += 1
    exposure['examples'] += int(keywords['input_ids'].shape[0])
    exposure['input_tokens'] += int(keywords['attention_mask'].sum())
    exposure['target_tokens'] += int((keywords['labels'] != -100).sum())
exposure_hook = model.register_forward_pre_hook(count_training_forward, with_kwargs=True)
torch.cuda.reset_peak_memory_stats()
started = time.monotonic()
result = trainer.train()
exposure_hook.remove()
if 'expected_training_exposure' in config and exposure != config['expected_training_exposure']:
    raise RuntimeError('Measured training exposure differs from the frozen condition')
if not math.isfinite(result.metrics['train_loss']):
    raise RuntimeError('Nonfinite training loss')
if not all(torch.isfinite(param).all() for param in model.parameters() if param.requires_grad):
    raise RuntimeError('Nonfinite adapter weights')
model.save_pretrained(output / 'adapter')
tokenizer.save_pretrained(output / 'adapter')
adapter_norms = {name: float(param.detach().float().norm().cpu())
                 for name, param in model.named_parameters() if 'lora_B' in name}
if not adapter_norms or not any(value > 0 for value in adapter_norms.values()):
    raise RuntimeError('Adapter weights did not update')
report = {'role': config['role'], 'config': config, 'dataset_sha256': dataset_hash,
    'manifest': manifest, 'included_examples': len(rows), 'excluded_examples': len(audit)-len(rows),
    'included_problems': len({r['id'] for r in audit if r['included']}),
    'trainable_parameters': trainable, 'total_parameters': total,
    'training_exposure': exposure,
    'metrics': result.metrics, 'seconds': time.monotonic()-started,
    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
    'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
    'packages': {name: importlib.metadata.version(name) for name in ['transformers', 'peft', 'accelerate']},
    'adapter_B_nonzero_tensors': sum(value > 0 for value in adapter_norms.values()),
    'limitations': ['This report contains training metrics only; independent validation is required for any learned-improvement claim.']}
(output / 'report.json').write_text(json.dumps(report, indent=2))
(output / 'training-log.json').write_text(json.dumps(trainer.state.log_history, indent=2))
(output / 'complete.json').write_text(json.dumps({
    'adapter_sha256': hashlib.sha256((output/'adapter'/'adapter_model.safetensors').read_bytes()).hexdigest(),
    'report_sha256': hashlib.sha256((output/'report.json').read_bytes()).hexdigest(),
    'history_sha256': hashlib.sha256((output/'training-log.json').read_bytes()).hexdigest(),
    'optimizer_steps': trainer.state.global_step, 'epoch': trainer.state.epoch}, indent=2))
print(json.dumps({key: report[key] for key in ['role', 'included_examples', 'metrics', 'seconds', 'peak_allocated_bytes']}), flush=True)
