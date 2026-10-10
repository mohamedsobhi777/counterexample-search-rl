"""Isolated Qwen/LoRA save-reload check on synthetic, non-study trajectories."""
import gc
import hashlib
import json
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import PeftModel

root = Path('/content/qwen-online-resume-check-v1')
sys.path.insert(0, str(root))
from sequence_update import apply_sequence_update
from optimizer_resume import parameter_signature, restore_adamw

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value, indent=2)+'\n')
protocol = json.loads((root/'protocol.json').read_text())
adapter = Path(json.loads((root/'run.json').read_text())['adapter_path'])
if digest(adapter/'adapter_model.safetensors') != protocol['initial_adapter_sha256']:
    raise ValueError('Diagnostic must load the original repaired SFT')
output = root/'result'; output.mkdir(exist_ok=False)
set_seed(20261012)
tokenizer = AutoTokenizer.from_pretrained(protocol['model'], revision=protocol['revision'], token=False)
prompt = tokenizer.apply_chat_template([dict(role='user', content='Return one integer.')],
    tokenize=True, add_generation_prompt=True, enable_thinking=False)
rows = [dict(group_id='synthetic-integration-only', sample_index=i, split='train',
    group_eligible_for_update=True, reward=int(i==0), advantage=1. if i==0 else -1/3,
    prompt_ids=prompt, completion_ids=tokenizer.encode(str(i+1), add_special_tokens=False)+[tokenizer.eos_token_id])
    for i in range(4)]

def load(path):
    model = AutoModelForCausalLM.from_pretrained(protocol['model'], revision=protocol['revision'],
        token=False, torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='auto')
    model = PeftModel.from_pretrained(model, str(path), is_trainable=True)
    model.config.use_cache=False
    if model.config.attention_dropout != 0: raise ValueError('Unexpected attention dropout')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads(); model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout): module.eval()
    pairs = [(name,p) for name,p in model.named_parameters() if p.requires_grad]
    if sum(p.numel() for _,p in pairs) != 33030144 or any('lora_' not in n for n,_ in pairs):
        raise ValueError('Unexpected LoRA parameter set')
    opt = torch.optim.AdamW([p for _,p in pairs], lr=1e-6, betas=(.9,.999), eps=1e-8, weight_decay=0.)
    return model,pairs,opt


def state_cpu(optimizer):
    return {index:{key:value.detach().cpu().clone() for key,value in state.items()}
        for index,state in optimizer.state_dict()['state'].items()}


def same_state(a,b):
    return a.keys()==b.keys() and all(a[i].keys()==b[i].keys() and all(torch.equal(a[i][k],b[i][k]) for k in a[i]) for i in a)

model,pairs,optimizer = load(adapter)
first,_ = apply_sequence_update(model,optimizer,rows,seed=10)
model.save_pretrained(output/'parent-adapter'); tokenizer.save_pretrained(output/'parent-adapter')
torch.save(optimizer.state_dict(), output/'parent-optimizer.pt')
parent_weights = {n:p.detach().cpu().clone() for n,p in pairs}
parent_moments = state_cpu(optimizer)
skipped,_ = apply_sequence_update(model,optimizer,[dict(r,advantage=0.) for r in rows],seed=11)
assert skipped['optimizer_steps']==0 and all(torch.equal(p.detach().cpu(),parent_weights[n]) for n,p in pairs)
assert same_state(parent_moments,state_cpu(optimizer))
receipt = dict(role='online_adamw_state',branch='rloo',completed_round=1,total_steps=1,
    protocol_sha256=digest(root/'protocol.json'),adapter_sha256=digest(output/'parent-adapter/adapter_model.safetensors'),
    optimizer_sha256=digest(output/'parent-optimizer.pt'),parameter_signature=parameter_signature(pairs))
write(output/'parent-receipt.json',receipt)
second,continuous_logp = apply_sequence_update(model,optimizer,rows,seed=12)
expected_weights = {n:p.detach().cpu().clone() for n,p in pairs}
expected_moments = state_cpu(optimizer)
del model,pairs,optimizer
# Avoid keeping the last loop variable as a reference into the deleted model.
gc.collect();torch.cuda.empty_cache()
model,pairs,optimizer = load(output/'parent-adapter')
assert all(torch.equal(p.detach().cpu(),parent_weights[n]) for n,p in pairs)
restore_adamw(optimizer,pairs,output/'parent-optimizer.pt',receipt,branch='rloo',
    completed_round=1,total_steps=1,protocol_sha256=digest(root/'protocol.json'),
    adapter_sha256=digest(output/'parent-adapter/adapter_model.safetensors'))
assert same_state(parent_moments,state_cpu(optimizer))
resumed,resumed_logp = apply_sequence_update(model,optimizer,rows,seed=12)
exact_weights = all(torch.equal(p.detach().cpu(),expected_weights[n]) for n,p in pairs)
exact_moments = same_state(expected_moments,state_cpu(optimizer))
exact_logp = continuous_logp==resumed_logp
report = dict(role='qwen_lora_online_resume_integration_check',gpu=torch.cuda.get_device_name(),torch=torch.__version__,
    initial_adapter_sha256=protocol['initial_adapter_sha256'], saved_adapter_reload_exact=True,
    skipped_round_weights_and_moments_exact=True, restored_moments_exact=True,
    resumed_weights_exact=exact_weights,resumed_moments_exact=exact_moments,
    resumed_preupdate_log_probabilities_exact=exact_logp,first_update=first,second_update=second,resumed_update=resumed,
    maximum_parameter_absolute_difference=max(float((p.detach().cpu()-expected_weights[n]).abs().max()) for n,p in pairs),
    source_sha256={n:digest(root/n) for n in ['sequence_update.py','policy_gradient.py','optimizer_resume.py']},
    check_script_sha256=digest(root/'check_qwen_online_resume.py'),
    limitation='Synthetic short sequences on the actual Qwen/LoRA stack. Not a scheduled research update, reward batch, efficacy result or end-to-end trainer packaging test.')
write(output/'report.json',report)
print(json.dumps(report),flush=True)
if not (exact_weights and exact_moments and exact_logp):
    raise RuntimeError('Qwen/LoRA resume differs; preserve report and investigate before research execution')
write(output/'complete.json',dict(report_sha256=digest(output/'report.json')))
