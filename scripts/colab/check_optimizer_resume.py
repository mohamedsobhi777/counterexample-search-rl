"""CPU-only numerical resume check; may run alongside a GPU job in a shell."""
import copy
import hashlib
import json
import tempfile
from pathlib import Path
import torch
from optimizer_resume import parameter_signature, restore_adamw

torch.set_num_threads(1)
root = Path('/content/optimizer-resume-check-v1')
report_path = root/'report.json'
if report_path.exists(): raise ValueError('Refusing to overwrite numerical check')
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

def parameters():
    return [('a', torch.nn.Parameter(torch.tensor([.1, -.2], dtype=torch.float64))),
            ('b', torch.nn.Parameter(torch.tensor([.3, -.4], dtype=torch.float64)))]

def optimizer(pairs, lr=1e-6):
    return torch.optim.AdamW([p for _,p in pairs], lr=lr, weight_decay=0.)

def step(pairs, opt, index):
    opt.zero_grad(set_to_none=True)
    for j, (_, p) in enumerate(pairs):
        p.grad = torch.tensor([(-1.)**index*(index+1), .25-index], dtype=p.dtype)*(j+1)
    opt.step()

def moments_equal(left, right):
    a, b = left.state_dict(), right.state_dict()
    return (a['param_groups'] == b['param_groups'] and a['state'].keys() == b['state'].keys()
            and all(torch.equal(a['state'][k][field], b['state'][k][field])
                    for k in a['state'] for field in a['state'][k]))

with tempfile.TemporaryDirectory(prefix='adamw-resume-') as temporary:
    state_path = Path(temporary)/'optimizer.pt'
    original = parameters(); reference = optimizer(original)
    step(original, reference, 0); step(original, reference, 1)
    torch.save(reference.state_dict(), state_path)
    kwargs = dict(branch='rloo', completed_round=2, total_steps=2,
                  protocol_sha256='a'*64, adapter_sha256='b'*64)
    receipt = dict(role='online_adamw_state', **kwargs, optimizer_sha256=digest(state_path),
                   parameter_signature=parameter_signature(original))
    resumed = parameters()
    with torch.no_grad():
        for (_, p), (_, q) in zip(resumed, original): p.copy_(q)
    restored = optimizer(resumed)
    restore_adamw(restored, resumed, state_path, receipt, **kwargs)
    assert moments_equal(reference, restored)
    # An explicitly skipped round advances the round ledger, not AdamW steps.
    skipped_receipt = dict(receipt, completed_round=3)
    skipped = optimizer(resumed)
    restore_adamw(skipped, resumed, state_path, skipped_receipt, **dict(kwargs, completed_round=3))
    assert moments_equal(reference, skipped)
    reset_pairs = parameters()
    with torch.no_grad():
        for (_, p), (_, q) in zip(reset_pairs, original): p.copy_(q)
    reset = optimizer(reset_pairs)
    step(original, reference, 2); step(resumed, skipped, 2); step(reset_pairs, reset, 2)
    assert all(torch.equal(p, q) for (_,p),(_,q) in zip(original, resumed))
    assert moments_equal(reference, skipped)
    assert any(not torch.equal(p, q) for (_,p),(_,q) in zip(original, reset_pairs))

    failures = []
    def rejected(label, saved, changed_receipt=None, changed_kwargs=None, reverse=False, lr=1e-6):
        torch.save(saved, state_path)
        pairs = parameters()
        if reverse: pairs.reverse()
        opt = optimizer(pairs, lr=lr)
        rec = dict(receipt, optimizer_sha256=digest(state_path))
        rec.update(changed_receipt or {})
        try:
            restore_adamw(opt, pairs, state_path, rec, **dict(kwargs, **(changed_kwargs or {})))
        except ValueError:
            assert not opt.state
            failures.append(label)
        else:
            raise AssertionError('Invalid state accepted: '+label)

    baseline = copy.deepcopy(restored.state_dict())
    rejected('wrong_branch', baseline, changed_kwargs={'branch':'success_nll'})
    rejected('wrong_adapter', baseline, changed_kwargs={'adapter_sha256':'c'*64})
    rejected('wrong_round', baseline, changed_kwargs={'completed_round':1})
    rejected('wrong_protocol', baseline, changed_kwargs={'protocol_sha256':'d'*64})
    rejected('wrong_file_hash', baseline, changed_receipt={'optimizer_sha256':'e'*64})
    rejected('reordered_named_parameters', baseline, reverse=True)
    rejected('changed_learning_rate', baseline, lr=1e-5)
    bad = copy.deepcopy(baseline); bad['state'][0]['step'] += 1
    rejected('wrong_step_counter', bad)
    bad = copy.deepcopy(baseline); bad['state'][0]['exp_avg'][0] = float('nan')
    rejected('nonfinite_moment', bad)
    bad = copy.deepcopy(baseline); bad['state'][0]['exp_avg_sq'][0] = -1
    rejected('negative_second_moment', bad)
    bad = copy.deepcopy(baseline); bad['state'][0]['exp_avg'] = torch.zeros(3, dtype=torch.float64)
    rejected('wrong_moment_shape', bad)
    bad = copy.deepcopy(baseline); del bad['state'][1]
    rejected('missing_parameter_state', bad)

report = dict(role='online_adamw_resume_numerical_check', torch=torch.__version__, device='cpu',
    exact_resumed_weights=True, exact_resumed_moments=True,
    skipped_round_preserves_step_count=True, reset_optimizer_negative_control_differs=True,
    rejected_cases=failures, helper_sha256=digest(root/'optimizer_resume.py'),
    check_script_sha256=digest(Path(__file__)),
    limitation='Tiny CPU float64 AdamW test, not an end-to-end Qwen/LoRA or GPU training result.')
report_path.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report), flush=True)
