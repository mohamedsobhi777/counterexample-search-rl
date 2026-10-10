"""One frozen RLOO or matched-success NLL update from the same initial adapter."""
import hashlib
import importlib.metadata
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

root = Path('/content/icips-rloo')
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((root/'manifest.json').read_text())
run = json.loads((root/'run.json').read_text())
control = manifest['role'] == 'successful_trajectory_update_request'
if manifest['role'] not in ('rloo_update_request', 'successful_trajectory_update_request'): raise ValueError('Wrong optimizer artifact role')
for name, expected in manifest['files_sha256'].items():
    if Path(name).name != name or digest(root/name) != expected:
        raise ValueError('Optimizer input changed: '+name)
config = json.loads((root/'config.json').read_text())
reward_manifest = json.loads((root/'reward-manifest.json').read_text())
reward_complete = json.loads((root/'reward-complete.json').read_text())
if reward_manifest['role'] != 'training_policy_reward_batch' or reward_complete['manifest_sha256'] != digest(root/'reward-manifest.json'):
    raise ValueError('Incomplete training rewards')
policy = reward_manifest['config']
expected_protocol = ('successful_trajectory_single_update_protocol', 'successful_sequence_nll') if control else ('rloo_single_update_smoke_protocol', 'sequence_reinforce_leave_one_out')
if (config['role'], config['objective']) != expected_protocol:
    raise ValueError('Unsupported policy objective')
if config['optimizer_steps'] != 1 or config['optimizer'] != 'AdamW' or config['weight_decay'] != 0:
    raise ValueError('Only one on-policy AdamW step with zero decay is supported')
if config['kl_beta'] != 0 or any(config[k] for k in ['reward_standardization', 'sequence_length_normalization', 'dropout_during_update']):
    raise ValueError('Unsupported objective modification')
adapter = Path(run['adapter_path'])
initial_hash = digest(adapter/'adapter_model.safetensors')
if initial_hash != config['initial_adapter_sha256'] or initial_hash != policy['adapter_sha256'] or initial_hash != manifest['initial_adapter_sha256']:
    raise ValueError('Initial weights differ from sampled policy')
if digest(adapter/'adapter_config.json') != manifest['initial_adapter_config_sha256']:
    raise ValueError('Adapter configuration changed')
diagnostic = json.loads((root/'numerical-check.json').read_text())
if diagnostic['helper_sha256'] != digest(root/'policy_gradient.py'):
    raise ValueError('Loss helper differs from numerical check')
for key in ['categorical_gradient_signs', 'unused_final_prediction_masked', 'prompt_prediction_positions_masked',
            'qwen3_tail_logits_match_full_forward', 'model_gradients_finite_nonzero']:
    if diagnostic[key] is not True: raise ValueError('Missing numerical check: '+key)
sys.path.insert(0, str(root))
from policy_gradient import leave_one_out_advantages, sequence_policy_loss, completion_log_probabilities
rows = [json.loads(line) for line in (root/'eligible.jsonl').read_text().splitlines()]
selection = json.loads((root/'selection.json').read_text())
if len(rows) != selection['eligible_sequences']: raise ValueError('Optimizer row count differs')
groups = defaultdict(list); seen = set()
for row in rows:
    key = row['group_id'], row['sample_index']
    if key in seen or row['split'] != 'train' or row['group_eligible_for_update'] is not True:
        raise ValueError('Duplicate, held-out, or excluded optimizer input')
    seen.add(key); groups[row['group_id']].append(row)
for group in groups.values():
    group.sort(key=lambda r: r['sample_index'])
    if [r['sample_index'] for r in group] != list(range(policy['samples_per_source'])):
        raise ValueError('Incomplete optimizer group')
    if any((r['id'], r['source_sha256'], r['prompt_ids']) !=
           (group[0]['id'], group[0]['source_sha256'], group[0]['prompt_ids']) for r in group):
        raise ValueError('Optimizer group mixes contexts')
    if not control:
        for row, advantage in zip(group, leave_one_out_advantages([r['reward'] for r in group])):
            row['advantage'] = advantage
if control:
    from success_control import select_success_control
    positives = [json.loads(line) for line in (root/'matched-successes.jsonl').read_text().splitlines()]
    rows = select_success_control(rows, positives)
    if len(rows) != selection['successful_sequences']: raise ValueError('Success count differs')
if Path(run['output_name']).name != run['output_name']: raise ValueError('Unsafe output name')
output = root/run['output_name']; output.mkdir(exist_ok=False)
if not any(row['advantage'] for row in rows):
    report = {'role': 'success_control_no_update' if control else 'rloo_smoke_no_update', 'optimizer_steps': 0,
        'reason': 'No eligible successful trajectories' if control else 'No eligible reward variation', 'selection': selection, 'config': config,
        'request_manifest_sha256': digest(root/'manifest.json')}
    (output/'report.json').write_text(json.dumps(report, indent=2))
    (output/'complete.json').write_text(json.dumps({'optimizer_steps': 0, 'report_sha256': digest(output/'report.json')}))
    print('No nonzero objective weights: no optimizer step performed.', flush=True)
    sys.exit(0)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
    'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import PeftModel

set_seed(config['seed'])
tokenizer = AutoTokenizer.from_pretrained(policy['model'], revision=policy['revision'], token=False)
for row in rows:
    if len(row['prompt_ids'])+len(row['completion_ids']) > policy['max_context_tokens'] or not row['completion_ids']:
        raise ValueError('Invalid optimizer sequence length')
    if tokenizer.decode(row['completion_ids'], skip_special_tokens=True) != row['response']:
        raise ValueError('Optimizer completion differs from rewarded response')
model = AutoModelForCausalLM.from_pretrained(policy['model'], revision=policy['revision'], token=False,
    torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='auto')
model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
model.config.use_cache = False
if model.config.attention_dropout != 0: raise ValueError('Unexpected functional attention dropout')
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads()
model.train()
for module in model.modules():
    if isinstance(module, torch.nn.Dropout): module.eval()
parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
if not parameters or any('lora_' not in name for name in parameters):
    raise ValueError('Only existing LoRA weights may be updated')
if sum(p.numel() for p in parameters.values()) != 33030144:
    raise ValueError('Unexpected trainable parameter count')
before = {name: p.detach().float().cpu().clone() for name, p in parameters.items()}
optimizer = torch.optim.AdamW(list(parameters.values()), lr=config['learning_rate'],
    betas=tuple(config['betas']), eps=config['epsilon'], weight_decay=0.)
optimizer.zero_grad(set_to_none=True)
random.Random(config['seed']).shuffle(rows)
torch.cuda.reset_peak_memory_stats(); started = time.monotonic(); loss_sum = 0.; gradient_sequences = 0
with (output/'pre-update-log-probabilities.jsonl').open('x') as stream:
    for index, row in enumerate(rows):
        ids = torch.tensor([row['prompt_ids']+row['completion_ids']], dtype=torch.long, device=model.device)
        target = torch.tensor(row['completion_ids'], dtype=torch.long, device=model.device)
        with torch.set_grad_enabled(row['advantage'] != 0):
            result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                           logits_to_keep=len(target)+1)
            logp = completion_log_probabilities(result.logits, target)
            if not torch.isfinite(logp).all(): raise RuntimeError('Nonfinite policy log probabilities')
            loss = sequence_policy_loss(logp.sum(), row['advantage'], len(rows))
            loss_sum += float(loss.detach())
            if row['advantage'] != 0:
                loss.backward(); gradient_sequences += 1
        stream.write(json.dumps({'group_id': row['group_id'], 'sample_index': row['sample_index'],
            'reward': row['reward'], 'advantage': row['advantage'],
            'token_log_probabilities': logp.detach().cpu().tolist()})+'\n'); stream.flush()
        del result, logp, loss, ids, target
        print(index+1, '/', len(rows), row['id'], 'advantage', row['advantage'], flush=True)
# All gradients above were accumulated at the initial sampled policy. There is
# exactly one optimizer step, outside the loop, and no replay of this batch.
norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()), config['max_grad_norm'], error_if_nonfinite=True)
if not math.isfinite(float(norm)) or float(norm) == 0:
    raise RuntimeError('No finite nonzero policy gradient; optimizer was not stepped')
optimizer.step()
if any(not torch.isfinite(p).all() for p in parameters.values()): raise RuntimeError('Nonfinite updated adapter')
delta_squared = sum(float((p.detach().float().cpu()-before[name]).square().sum()) for name, p in parameters.items())
if not math.isfinite(delta_squared) or delta_squared <= 0: raise RuntimeError('Adapter did not change')
model.save_pretrained(output/'adapter'); tokenizer.save_pretrained(output/'adapter')
torch.save(optimizer.state_dict(), output/'optimizer.pt')
report = {'role': 'successful_trajectory_single_update_result' if control else 'rloo_single_update_smoke_result', 'optimizer_steps': 1, 'config': config,
    'request_manifest_sha256': digest(root/'manifest.json'), 'initial_adapter_sha256': initial_hash,
    'initial_adapter_config_sha256': manifest['initial_adapter_config_sha256'],
    'selection': selection, 'gradient_sequences': gradient_sequences, 'sequence_denominator': len(rows),
    'pre_update_surrogate_loss': loss_sum, 'gradient_norm_before_clipping': float(norm),
    'adapter_parameter_delta_l2': math.sqrt(delta_squared), 'seconds': time.monotonic()-started,
    'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'gpu': torch.cuda.get_device_name(),
    'torch': torch.__version__, 'packages': {k: importlib.metadata.version(k) for k in ['transformers', 'peft', 'accelerate']},
    'note': 'One training-only update under the recorded objective. Matched starting weights, rollout batch and step count do not imply matched optimizer tokens. Fresh evaluation is required; no validation improvement is established.'}
(output/'report.json').write_text(json.dumps(report, indent=2))
(output/'complete.json').write_text(json.dumps({'optimizer_steps': 1,
    'adapter_sha256': digest(output/'adapter/adapter_model.safetensors'),
    'report_sha256': digest(output/'report.json'), 'optimizer_sha256': digest(output/'optimizer.pt'),
    'pre_update_log_probabilities_sha256': digest(output/'pre-update-log-probabilities.jsonl')}, indent=2))
print(json.dumps({k: report[k] for k in ['optimizer_steps', 'gradient_sequences', 'adapter_parameter_delta_l2', 'seconds']}), flush=True)
