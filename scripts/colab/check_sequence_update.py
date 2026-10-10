"""Check the actual sequence-update loop and optimizer resume on a tiny CPU LM."""
import copy
import hashlib
import json
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from optimizer_resume import parameter_signature, restore_adamw
from policy_gradient import leave_one_out_advantages
from sequence_update import apply_sequence_update

torch.set_num_threads(1)
torch.manual_seed(7)
root = Path('/content/sequence-update-check-v1')
report_path = root/'report.json'
if report_path.exists(): raise ValueError('Refusing to overwrite numerical check')
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(7, 4)
        self.output = torch.nn.Linear(4, 7)
    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=None):
        logits = self.output(self.embedding(input_ids))
        return SimpleNamespace(logits=logits if logits_to_keep is None else logits[:, -logits_to_keep:])

class CountingAdamW(torch.optim.AdamW):
    def __init__(self, model):
        super().__init__(model.parameters(), lr=1e-6, weight_decay=0.)
        self.calls = 0
    def step(self, *args, **kwargs):
        self.calls += 1
        return super().step(*args, **kwargs)

def same_state(a, b):
    left, right = a.state_dict(), b.state_dict()
    return (left['param_groups'] == right['param_groups'] and left['state'].keys() == right['state'].keys()
            and all(torch.equal(left['state'][k][field], right['state'][k][field])
                    for k in left['state'] for field in left['state'][k]))

rows = []
for group, rewards in [('mixed', [1,0,0,0]), ('constant', [1,1,1,1])]:
    for i, advantage in enumerate(leave_one_out_advantages(rewards)):
        rows.append(dict(group_id=group, sample_index=i, split='train',
            group_eligible_for_update=True, reward=rewards[i], advantage=advantage,
            prompt_ids=[0, i%3+1], completion_ids=[(i+2)%6, 6]))

model = TinyLM(); reference = copy.deepcopy(model)
opt = CountingAdamW(model); ref_opt = CountingAdamW(reference)
stats, records = apply_sequence_update(model, opt, rows, seed=101)
assert (stats['sequence_denominator'], stats['forwarded_sequences'], stats['gradient_sequences']) == (8,8,4)
assert (stats['forward_input_tokens'], stats['forward_completion_tokens'], stats['gradient_completion_tokens']) == (32,16,8)
assert opt.calls == 1 and len(records) == 8 and all(len(r['token_log_probabilities']) == 2 for r in records)

# Independent full-logit causal alignment, with no tail-logit helper.
ordered = copy.deepcopy(rows); random.Random(101).shuffle(ordered)
ref_opt.zero_grad(set_to_none=True); reference_loss = 0.0
for row in ordered:
    ids = torch.tensor([row['prompt_ids']+row['completion_ids']])
    logits = reference(ids).logits
    begin = len(row['prompt_ids'])-1
    predictions = logits[0, begin:begin+len(row['completion_ids'])]
    logp = torch.log_softmax(predictions.float(), -1).gather(1, torch.tensor(row['completion_ids'])[:,None]).sum()
    loss = -row['advantage']*logp/len(rows)
    reference_loss += float(loss.detach())
    if row['advantage'] != 0: loss.backward()
torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
ref_opt.step()
assert abs(stats['pre_update_surrogate_loss']-reference_loss) < 1e-6
assert all(torch.equal(a,b) for a,b in zip(model.parameters(), reference.parameters()))
assert same_state(opt, ref_opt)

with tempfile.TemporaryDirectory(prefix='sequence-resume-') as temporary:
    temporary = Path(temporary)
    weight_path = temporary/'model.pt'; state_path = temporary/'optimizer.pt'
    torch.save(model.state_dict(), weight_path); torch.save(opt.state_dict(), state_path)
    before = [p.detach().clone() for p in model.parameters()]
    no_signal = [r for r in rows if r['group_id'] == 'constant']
    skipped, skipped_records = apply_sequence_update(model, opt, no_signal, seed=102)
    assert skipped['optimizer_steps'] == 0 and skipped['forwarded_sequences'] == 0 and not skipped_records
    assert opt.calls == 1 and all(torch.equal(a,b) for a,b in zip(model.parameters(), before))
    assert same_state(opt, ref_opt)
    empty, empty_records = apply_sequence_update(model, opt, [], seed=102)
    assert empty['optimizer_steps'] == 0 and not empty_records and opt.calls == 1
    receipt = dict(role='online_adamw_state', branch='rloo', completed_round=1,
        total_steps=1, protocol_sha256='f'*64, adapter_sha256=digest(weight_path),
        optimizer_sha256=digest(state_path), parameter_signature=parameter_signature(model.named_parameters()))
    resumed = TinyLM(); resumed.load_state_dict(torch.load(weight_path, weights_only=True))
    resumed_opt = CountingAdamW(resumed)
    restore_adamw(resumed_opt, list(resumed.named_parameters()), state_path, receipt,
        branch='rloo', completed_round=1, total_steps=1,
        protocol_sha256='f'*64, adapter_sha256=digest(weight_path))
    next_rows = copy.deepcopy(rows)
    for row in next_rows:
        row['group_id'] += '-fresh'
    apply_sequence_update(model, opt, next_rows, seed=103)
    apply_sequence_update(resumed, resumed_opt, next_rows, seed=103)
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(), resumed.parameters()))
    assert same_state(opt, resumed_opt)

control = copy.deepcopy(reference); control_opt = CountingAdamW(control)
positives = [dict(r, advantage=1.0) for r in rows if r['reward'] == 1]
control_stats, _ = apply_sequence_update(control, control_opt, positives, seed=104)
assert control_stats['sequence_denominator'] == 5 and control_stats['gradient_sequences'] == 5
assert control_opt.calls == 1

failures = []
for label, bad in [('duplicate', rows+[rows[0]]),
                   ('held_out', [dict(rows[0], split='validation')]),
                   ('excluded', [dict(rows[0], group_eligible_for_update=False)]),
                   ('nonfinite_weight', [dict(rows[0], advantage=float('nan'))]),
                   ('empty_completion', [dict(rows[0], completion_ids=[])])]:
    calls = opt.calls
    try: apply_sequence_update(model, opt, bad, seed=105)
    except ValueError: failures.append(label)
    else: raise AssertionError('Invalid update accepted: '+label)
    assert opt.calls == calls

report = dict(role='sequence_update_resume_numerical_check', torch=torch.__version__, device='cpu',
    independent_full_logits_update_exact=True, eos_and_prompt_alignment_checked=True,
    zero_advantage_groups_retained_in_denominator=True, no_signal_preserves_weights_and_moments=True,
    no_signal_does_not_call_optimizer=True, empty_batch_does_not_call_optimizer=True,
    resumed_sequence_updates_exact=True, matched_success_denominator_includes_all_one_groups=True,
    rejected_cases=failures, rloo_stats=stats, success_control_stats=control_stats,
    source_sha256={name:digest(root/name) for name in ['sequence_update.py','optimizer_resume.py','policy_gradient.py']},
    check_script_sha256=digest(Path(__file__)),
    limitation='Tiny CPU causal-LM numerical integration check; not an end-to-end Qwen/LoRA or GPU run.')
report_path.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
