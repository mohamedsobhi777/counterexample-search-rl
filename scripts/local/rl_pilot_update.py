"""One pilot optimizer round (RLOO or success-NLL) on the local GPU at the pilot learning rate.

Same objective code as scripts/colab/train_online_round.py (select_update_data,
leave_one_out_advantages, select_success_control, apply_sequence_update); only the
learning rate differs, and AdamW state is restored with load_state_dict after checking
the ordered trainable parameter names and shapes.
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
from cexsearch.policy_gradient import leave_one_out_advantages
from cexsearch.sequence_update import apply_sequence_update
from cexsearch.success_control import select_success_control
from cexsearch.update_selection import select_update_data

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--rewards', type=Path, required=True)
p.add_argument('--branch', choices=['rloo', 'success_nll'], required=True)
p.add_argument('--adapter', type=Path, required=True)
p.add_argument('--optimizer', type=Path)
p.add_argument('--learning-rate', type=float, required=True)
p.add_argument('--round-index', type=int, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
protocol = json.loads(Path('configs/online-rloo-semantic-v2.json').read_text()); opt = protocol['optimizer']
pilot = json.loads(Path('configs/online-rloo-lr-pilot-v1.json').read_text())
if a.learning_rate not in pilot['learning_rates'] or not 0 <= a.round_index < pilot['rounds']:
    raise ValueError('Not a frozen pilot setting')
rows = [json.loads(line) for line in (a.rewards/'rewards.jsonl').read_text().splitlines()]
eligible, positives, selection = select_update_data(rows, json.loads((a.rewards/'groups.json').read_text()), protocol['samples_per_source'])
if a.branch == 'success_nll':
    update_rows = select_success_control(eligible, positives)
else:
    grouped = defaultdict(list)
    for row in eligible:
        grouped[row['group_id']].append(row)
    update_rows = []
    for group in grouped.values():
        group.sort(key=lambda r: r['sample_index'])
        update_rows += [dict(r, advantage=v) for r, v in zip(group, leave_one_out_advantages([r['reward'] for r in group]))]
set_seed(protocol['seed']+a.round_index)
model = AutoModelForCausalLM.from_pretrained(protocol['model'], revision=protocol['revision'], token=False,
    torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='cuda')
model = PeftModel.from_pretrained(model, str(a.adapter), is_trainable=True)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads(); model.train()
for module in model.modules():
    if isinstance(module, torch.nn.Dropout):
        module.eval()
pairs = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
if any('lora_' not in n for n, _ in pairs) or sum(q.numel() for _, q in pairs) != 33030144:
    raise ValueError('Unexpected trainable LoRA parameter set')
optimizer = torch.optim.AdamW([q for _, q in pairs], lr=a.learning_rate, betas=tuple(opt['betas']), eps=opt['epsilon'], weight_decay=0.)
signature = [[n, list(q.shape)] for n, q in pairs]
if a.optimizer:
    saved = torch.load(a.optimizer, weights_only=False)
    if saved['signature'] != signature:
        raise ValueError('Optimizer parameter order or shapes differ')
    optimizer.load_state_dict(saved['state'])
    for group in optimizer.param_groups:
        if group['lr'] != a.learning_rate:
            raise ValueError('Restored optimizer has a different learning rate')
before = {n: q.detach().float().cpu().clone() for n, q in pairs}
a.output.mkdir(parents=True, exist_ok=False)
torch.cuda.reset_peak_memory_stats(); started = time.monotonic()
stats, logps = apply_sequence_update(model, optimizer, update_rows, seed=protocol['seed']+a.round_index, max_grad_norm=opt['max_grad_norm'])
seconds = time.monotonic()-started
delta = math.sqrt(sum(float((q.detach().float().cpu()-before[n]).square().sum()) for n, q in pairs))
norm = math.sqrt(sum(float(v.square().sum()) for v in before.values()))
if stats['optimizer_steps']:
    model.save_pretrained(a.output/'adapter')
else:
    shutil.copytree(a.adapter, a.output/'adapter')
torch.save({'signature': signature, 'state': optimizer.state_dict()}, a.output/'optimizer.pt')
with (a.output/'pre-update-log-probabilities.jsonl').open('x') as stream:
    for row in logps:
        stream.write(json.dumps(row)+'\n')
report = dict(role='rloo_lr_pilot_round', branch=a.branch, round_index=a.round_index, learning_rate=a.learning_rate,
    parent_adapter_sha256=digest(a.adapter/'adapter_model.safetensors'), adapter_sha256=digest(a.output/'adapter/adapter_model.safetensors'),
    rewards_manifest_sha256=digest(a.rewards/'manifest.json'), selection=selection, update=stats,
    adapter_delta_l2=delta, adapter_relative_delta=delta/norm if norm else None, seconds=seconds,
    peak_allocated_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
    updater_sha256=digest(Path(__file__)))
(a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k: report[k] for k in ['branch', 'round_index', 'learning_rate', 'adapter_delta_l2', 'adapter_relative_delta', 'seconds']}), flush=True)
