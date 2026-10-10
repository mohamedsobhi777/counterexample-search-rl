"""Execute one frozen fresh-data online round with branch-specific AdamW state."""
import hashlib
import importlib.metadata
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

root = Path('/content/icips-online-update')
def read(path): return json.loads(path.read_text())
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value, indent=2)+'\n')

request = read(root/'request.json')
if request['role'] != 'online_policy_update_request':
    raise ValueError('Wrong online update request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or digest(root/name) != expected:
        raise ValueError('Frozen update input changed: '+name)
required = {'protocol.json', 'schedule-manifest.json', 'rollout-manifest.json',
    'requests.json', 'reward-manifest.json', 'reward-complete.json', 'rewards.jsonl',
    'groups.json', 'sequence_update.py', 'policy_gradient.py', 'optimizer_resume.py',
    'update_selection.py', 'success_control.py', 'trainer.py', 'numerical-check.json', 'qwen-resume-check.json'}
if not required <= request['files_sha256'].keys():
    raise ValueError('Unbound required update input')
protocol = read(root/'protocol.json'); protocol_hash = digest(root/'protocol.json')
if protocol['role'] != 'fresh_round_rloo_development_protocol' or protocol_hash != request['protocol_sha256']:
    raise ValueError('Wrong frozen online protocol')
branch, index = request['branch'], request['round_index']
if branch not in {'rloo', 'success_nll'} or type(index) is not int or not 0 <= index < protocol['rounds']:
    raise ValueError('Invalid branch or scheduled round')
opt = protocol['optimizer']
if opt != dict(name='AdamW', learning_rate=1e-6, betas=[.9, .999], epsilon=1e-8,
    weight_decay=0., max_grad_norm=1., kl_beta=0., dropout=False,
    sequence_length_normalization=False, reward_standardization=False, preserve_moments=True):
    raise ValueError('Unsupported optimizer protocol')
schedule = read(root/'schedule-manifest.json')
rollout = read(root/'rollout-manifest.json')
rewards_manifest = read(root/'reward-manifest.json')
if schedule['role'] != 'prepared_fresh_rloo_training_schedule' or schedule['config_sha256'] != protocol_hash or schedule['config'] != protocol:
    raise ValueError('Wrong frozen schedule')
if digest(root/'requests.json') != schedule['requests_sha256'][f'round-{index:03d}-requests.json']:
    raise ValueError('Wrong scheduled requests')
if (rollout['role'] != 'training_policy_rollout_export' or rollout['round_index'] != index
    or rollout['online_protocol_sha256'] != protocol_hash
    or rollout['online_schedule_sha256'] != digest(root/'schedule-manifest.json')
    or rollout['requests_sha256'] != digest(root/'requests.json')):
    raise ValueError('Rollout is not bound to this scheduled round')
if (rewards_manifest['role'] != 'training_policy_reward_batch'
    or rewards_manifest['rollout_manifest_sha256'] != digest(root/'rollout-manifest.json')
    or read(root/'reward-complete.json')['manifest_sha256'] != digest(root/'reward-manifest.json')):
    raise ValueError('Wrong completed reward batch')
for name, field in [('rewards.jsonl', 'rewards_sha256'), ('groups.json', 'groups_sha256')]:
    if digest(root/name) != rewards_manifest[field]:
        raise ValueError('Reward input changed: '+name)
policy = rollout['config']
if policy != rewards_manifest['config']:
    raise ValueError('Sampler and judge policies differ')
for key in ['model', 'revision', 'samples_per_source', 'max_new_tokens',
            'max_context_tokens', 'temperature', 'top_p', 'top_k', 'enable_thinking']:
    if policy[key] != protocol[key]:
        raise ValueError('Sampling protocol changed: '+key)
adapter = Path(request['adapter_path'])
parent_hash = digest(adapter/'adapter_model.safetensors')
if parent_hash != request['parent_adapter_sha256'] or digest(adapter/'adapter_config.json') != request['parent_adapter_config_sha256']:
    raise ValueError('Parent adapter changed')
if branch == 'rloo' and parent_hash != policy['adapter_sha256']:
    raise ValueError('RLOO must update the policy that sampled this fresh batch')
if index == 0 and (parent_hash != protocol['initial_adapter_sha256'] or policy['adapter_sha256'] != parent_hash):
    raise ValueError('Both branches must start from the original repaired SFT')
# Later success-NLL rounds deliberately use their own evolving adapter while
# consuming the RLOO branch's newly sampled successes.
check = read(root/'numerical-check.json')
if check['role'] != 'sequence_update_resume_numerical_check':
    raise ValueError('Missing sequence-update numerical check')
for name, expected in check['source_sha256'].items():
    if digest(root/name) != expected:
        raise ValueError('Numerical check helper changed: '+name)
for field in ['independent_full_logits_update_exact', 'eos_and_prompt_alignment_checked',
    'zero_advantage_groups_retained_in_denominator', 'no_signal_preserves_weights_and_moments',
    'no_signal_does_not_call_optimizer', 'empty_batch_does_not_call_optimizer',
    'resumed_sequence_updates_exact', 'matched_success_denominator_includes_all_one_groups']:
    if check[field] is not True:
        raise ValueError('Failed numerical check: '+field)
qwen_check = read(root/'qwen-resume-check.json')
if qwen_check['role'] != 'qwen_lora_online_resume_integration_check' or qwen_check['initial_adapter_sha256'] != protocol['initial_adapter_sha256']:
    raise ValueError('Missing full-model resume integration check')
for name, expected in qwen_check['source_sha256'].items():
    if digest(root/name) != expected:
        raise ValueError('Full-model check helper changed: '+name)
for field in ['saved_adapter_reload_exact','skipped_round_weights_and_moments_exact',
    'restored_moments_exact','resumed_weights_exact','resumed_moments_exact',
    'resumed_preupdate_log_probabilities_exact']:
    if qwen_check[field] is not True:
        raise ValueError('Failed full-model integration check: '+field)
sys.path.insert(0, str(root))
from update_selection import select_update_data
from success_control import select_success_control
from policy_gradient import leave_one_out_advantages
from sequence_update import apply_sequence_update
from optimizer_resume import parameter_signature, restore_adamw

all_rows = [json.loads(line) for line in (root/'rewards.jsonl').read_text().splitlines()]
requests = read(root/'requests.json')
requested = {(r['group_id'], r['sample_index']): r for r in requests}
actual = {(r['group_id'], r['sample_index']): r for r in all_rows}
if len(requested) != len(requests) or len(actual) != len(all_rows) or requested.keys() != actual.keys():
    raise ValueError('Reward/request coverage differs')
for key, row in actual.items():
    for field in ['id', 'source_sha256', 'split', 'seed', 'request_sha256']:
        if row[field] != requested[key][field]:
            raise ValueError('Reward request identity changed: '+field)
eligible, positives, selection = select_update_data(all_rows, read(root/'groups.json'), protocol['samples_per_source'])
if len(requests) != protocol['groups_per_round']*protocol['samples_per_source'] or selection['groups'] != protocol['groups_per_round']:
    raise ValueError('Incomplete scheduled reward batch')
if branch == 'success_nll':
    rows = select_success_control(eligible, positives)
else:
    grouped = defaultdict(list)
    for row in eligible: grouped[row['group_id']].append(row)
    rows = []
    for group in grouped.values():
        group.sort(key=lambda row: row['sample_index'])
        rows.extend(dict(row, advantage=adv) for row, adv in zip(group, leave_one_out_advantages([r['reward'] for r in group])))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import PeftModel
for package, version in {'transformers': '4.57.1', 'accelerate': '1.10.1', 'peft': '0.17.1'}.items():
    if importlib.metadata.version(package) != version:
        raise ValueError('Install the pinned environment before training: '+package)
seed = protocol['seed']+index
set_seed(seed)
tokenizer = AutoTokenizer.from_pretrained(protocol['model'], revision=protocol['revision'], token=False)
for row in eligible:
    source = requested[row['group_id'], row['sample_index']]
    prompt = tokenizer.apply_chat_template(source['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if tokenizer(prompt)['input_ids'] != row['prompt_ids'] or tokenizer.decode(row['completion_ids'], skip_special_tokens=True) != row['response']:
        raise ValueError('Rewarded text differs from update tokens')
    if len(row['prompt_ids'])+len(row['completion_ids']) > protocol['max_context_tokens']:
        raise ValueError('Update exceeds context limit')
output = root/'result'; output.mkdir(exist_ok=False)
model = AutoModelForCausalLM.from_pretrained(protocol['model'], revision=protocol['revision'], token=False,
    torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='auto')
model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
model.config.use_cache = False
if model.config.attention_dropout != 0: raise ValueError('Unexpected functional attention dropout')
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads(); model.train()
for module in model.modules():
    if isinstance(module, torch.nn.Dropout): module.eval()
pairs = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
if not pairs or any('lora_' not in name for name, _ in pairs) or sum(p.numel() for _, p in pairs) != 33030144:
    raise ValueError('Unexpected trainable LoRA parameter set')
optimizer = torch.optim.AdamW([p for _, p in pairs], lr=opt['learning_rate'], betas=tuple(opt['betas']), eps=opt['epsilon'], weight_decay=0.)
parent_steps = request['parent_total_steps']
if type(parent_steps) is not int or not 0 <= parent_steps <= index:
    raise ValueError('Invalid parent optimizer counter')
if index:
    receipt_path = root/'parent-receipt.json'
    if receipt_path.name not in request['files_sha256']:
        raise ValueError('Unbound parent optimizer receipt')
    restore_adamw(optimizer, pairs, Path(request['parent_optimizer_path']), read(receipt_path),
        branch=branch, completed_round=index-1, total_steps=parent_steps,
        protocol_sha256=protocol_hash, adapter_sha256=parent_hash)
elif parent_steps or request.get('parent_optimizer_path') is not None:
    raise ValueError('Round zero requires a fresh optimizer')
before = {name: p.detach().float().cpu().clone() for name, p in pairs}
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); started = time.monotonic()
stats, logps = apply_sequence_update(model, optimizer, rows, seed=seed, max_grad_norm=opt['max_grad_norm'])
torch.cuda.synchronize(); seconds = time.monotonic()-started
delta = sum(float((p.detach().float().cpu()-before[name]).square().sum()) for name, p in pairs)
if not math.isfinite(delta) or (stats['optimizer_steps'] == 0 and delta != 0) or (stats['optimizer_steps'] == 1 and delta <= 0):
    raise RuntimeError('Unexpected adapter change')
if stats['optimizer_steps']:
    model.save_pretrained(output/'adapter'); tokenizer.save_pretrained(output/'adapter')
else:
    shutil.copytree(adapter, output/'adapter')
if index and not stats['optimizer_steps']:
    shutil.copyfile(request['parent_optimizer_path'], output/'optimizer.pt')
else:
    torch.save(optimizer.state_dict(), output/'optimizer.pt')
with (output/'pre-update-log-probabilities.jsonl').open('x') as stream:
    for row in logps: stream.write(json.dumps(row)+'\n')
receipt = dict(role='online_adamw_state', branch=branch, completed_round=index,
    total_steps=parent_steps+stats['optimizer_steps'], protocol_sha256=protocol_hash,
    adapter_sha256=digest(output/'adapter/adapter_model.safetensors'),
    optimizer_sha256=digest(output/'optimizer.pt'), parameter_signature=parameter_signature(pairs))
write(output/'optimizer-receipt.json', receipt)
report = dict(role='online_policy_round_result', branch=branch, round_index=index,
    request_sha256=digest(root/'request.json'), protocol_sha256=protocol_hash,
    parent_adapter_sha256=parent_hash, sampling_adapter_sha256=policy['adapter_sha256'],
    reward_manifest_sha256=digest(root/'reward-manifest.json'), selection=selection,
    update=stats, total_optimizer_steps=receipt['total_steps'], adapter_parameter_delta_l2=math.sqrt(delta),
    update_seconds=seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    gpu=torch.cuda.get_device_name(), torch=torch.__version__,
    packages={p:importlib.metadata.version(p) for p in ['transformers','accelerate','peft']},
    note='One scheduled training-only round; no validation or efficacy claim. Successful-output control consumes the RL stream using its own optimizer and weights.')
write(output/'report.json', report)
write(output/'complete.json', dict(role='online_policy_round_complete',
    files_sha256={str(p.relative_to(output)):digest(p) for p in sorted(output.rglob('*')) if p.is_file()}))
print(json.dumps(report), flush=True)
