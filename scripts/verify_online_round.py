"""Verify a downloaded scheduled-round checkpoint against its exact request."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from cexsearch.optimizer_resume import validate_parent_receipt
from cexsearch.provenance import sha256_file, write_json
from cexsearch.update_selection import select_update_data
from cexsearch.policy_gradient import leave_one_out_advantages

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--request', type=Path, required=True)
p.add_argument('--result', type=Path, required=True)
p.add_argument('--parent-adapter', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists(): raise ValueError('Refusing to overwrite a verification report')
read = lambda path: json.loads(path.read_text())
request = read(a.request/'request.json'); complete = read(a.result/'complete.json')
if request['role'] != 'online_policy_update_request' or complete['role'] != 'online_policy_round_complete':
    raise ValueError('Wrong update artifact role')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or sha256_file(a.request/name) != expected:
        raise ValueError('Prepared update input changed: '+name)
actual_files = {str(path.relative_to(a.result)) for path in a.result.rglob('*') if path.is_file() and path != a.result/'complete.json'}
if set(complete['files_sha256']) != actual_files:
    raise ValueError('Completion file coverage differs')
required = {'adapter/adapter_model.safetensors','adapter/adapter_config.json','optimizer.pt',
    'optimizer-receipt.json','report.json','pre-update-log-probabilities.jsonl'}
if not required <= actual_files: raise ValueError('Incomplete round checkpoint')
for name, expected in complete['files_sha256'].items():
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or sha256_file(a.result/path) != expected:
        raise ValueError('Downloaded checkpoint changed: '+name)
protocol = read(a.request/'protocol.json'); report = read(a.result/'report.json')
receipt = read(a.result/'optimizer-receipt.json')
if sha256_file(a.parent_adapter/'adapter_model.safetensors') != request['parent_adapter_sha256']:
    raise ValueError('Wrong parent adapter')
if sha256_file(a.parent_adapter/'adapter_config.json') != request['parent_adapter_config_sha256']:
    raise ValueError('Wrong parent adapter configuration')
for field, expected in dict(role='online_policy_round_result', branch=request['branch'],
    round_index=request['round_index'], request_sha256=sha256_file(a.request/'request.json'),
    protocol_sha256=sha256_file(a.request/'protocol.json'), parent_adapter_sha256=request['parent_adapter_sha256'],
    sampling_adapter_sha256=read(a.request/'rollout-manifest.json')['config']['adapter_sha256'],
    reward_manifest_sha256=sha256_file(a.request/'reward-manifest.json')).items():
    if report.get(field) != expected: raise ValueError('Result identity differs: '+field)
if not math.isfinite(report['update_seconds']) or report['update_seconds'] < 0 or type(report['peak_allocated_bytes']) is not int or report['peak_allocated_bytes'] < 0:
    raise ValueError('Invalid recorded update cost')
rows = list(map(json.loads,(a.request/'rewards.jsonl').read_text().splitlines()))
groups = read(a.request/'groups.json')
eligible, positives, selection = select_update_data(rows, groups, protocol['samples_per_source'])
if report['selection'] != selection: raise ValueError('Update selection differs')
weights = {}
for group in groups:
    if not group['eligible_for_update']: continue
    for index, advantage in enumerate(leave_one_out_advantages(group['rewards'])):
        weights[group['group_id'],index] = advantage
if request['branch'] == 'success_nll':
    selected = positives; weights = {(row['group_id'],row['sample_index']):1. for row in positives}
else:
    selected = eligible
signal = any(weights.values()); stats = report['update']
step = int(signal)
expected = dict(optimizer_steps=step, sequence_denominator=len(selected),
    forwarded_sequences=len(selected) if signal else 0,
    gradient_sequences=sum(weights[r['group_id'],r['sample_index']] != 0 for r in selected) if signal else 0,
    forward_input_tokens=sum(len(r['prompt_ids'])+len(r['completion_ids']) for r in selected) if signal else 0,
    forward_completion_tokens=sum(len(r['completion_ids']) for r in selected) if signal else 0,
    gradient_completion_tokens=sum(len(r['completion_ids']) for r in selected if weights[r['group_id'],r['sample_index']] != 0) if signal else 0,
    status='updated' if signal else 'skipped_no_objective_signal')
for field,value in expected.items():
    if stats.get(field) != value: raise ValueError('Objective accounting differs: '+field)
if report['total_optimizer_steps'] != request['parent_total_steps']+step:
    raise ValueError('Optimizer step ledger differs')
validate_parent_receipt(receipt, branch=request['branch'], completed_round=request['round_index'],
    total_steps=report['total_optimizer_steps'], protocol_sha256=sha256_file(a.request/'protocol.json'),
    adapter_sha256=sha256_file(a.result/'adapter/adapter_model.safetensors'),
    optimizer_sha256=sha256_file(a.result/'optimizer.pt'), signature=receipt['parameter_signature'])
logps = list(map(json.loads,(a.result/'pre-update-log-probabilities.jsonl').read_text().splitlines()))
indexed = {(r['group_id'],r['sample_index']):r for r in logps}
expected_rows = {(r['group_id'],r['sample_index']):r for r in selected} if signal else {}
if len(indexed) != len(logps) or indexed.keys() != expected_rows.keys():
    raise ValueError('Pre-update probability coverage differs')
for key,row in indexed.items():
    if row['reward'] != expected_rows[key]['reward'] or row['advantage'] != weights[key]:
        raise ValueError('Pre-update objective weight differs')
    values = row['token_log_probabilities']
    if len(values) != len(expected_rows[key]['completion_ids']) or any(not math.isfinite(x) or x > 0 for x in values):
        raise ValueError('Invalid completion log probabilities')
reconstructed_loss = None
if signal:
    terms = [-sum(row['token_log_probabilities'])*weights[key]/len(selected) for key,row in indexed.items()]
    reconstructed_loss = sum(terms)
    # The GPU sums float32 token values before weighting each sequence; the
    # independent CPU reconstruction uses Python doubles. Bound cancellation
    # error using the sum of absolute contributions rather than the final loss.
    tolerance = 5e-6*max(1.,sum(abs(value) for value in terms))
    if not math.isfinite(stats['pre_update_surrogate_loss']) or abs(reconstructed_loss-stats['pre_update_surrogate_loss']) > tolerance:
        raise ValueError('Reported objective differs from saved token probabilities')
parent = load_file(a.parent_adapter/'adapter_model.safetensors')
result = load_file(a.result/'adapter/adapter_model.safetensors')
if parent.keys() != result.keys() or len(result) != 504:
    raise ValueError('LoRA tensor set differs')
signature = receipt['parameter_signature']
by_name = {row['name']:row for row in signature}
expected_signature = {}
for name,tensor in result.items():
    if not any(marker in name for marker in ['.lora_A.weight','.lora_B.weight']):
        raise ValueError('Unexpected adapter parameter name')
    trainable_name = name.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight')
    expected_signature[trainable_name] = dict(name=trainable_name,shape=list(tensor.shape),dtype='torch.'+str(tensor.dtype))
if len(by_name) != len(signature) or by_name != expected_signature:
    raise ValueError('Receipt parameter signature differs from saved adapter')
if request['round_index'] and signature != read(a.request/'parent-receipt.json')['parameter_signature']:
    raise ValueError('Ordered parameter signature changed across rounds')
changed = 0; delta = 0.
for name, tensor in result.items():
    if tensor.shape != parent[name].shape or tensor.dtype != parent[name].dtype or not np.isfinite(tensor).all():
        raise ValueError('Invalid LoRA tensor: '+name)
    changed += not np.array_equal(tensor,parent[name])
    delta += float(np.square(tensor.astype(np.float64)-parent[name]).sum())
if bool(changed) != signal: raise ValueError('Unexpected parameter change')
if not math.isclose(math.sqrt(delta),report['adapter_parameter_delta_l2'],rel_tol=1e-5,abs_tol=1e-10):
    raise ValueError('Parameter displacement differs')
if not signal:
    if receipt['adapter_sha256'] != request['parent_adapter_sha256']:
        raise ValueError('Skipped round changed adapter bytes')
    if request['round_index'] and receipt['optimizer_sha256'] != read(a.request/'parent-receipt.json')['optimizer_sha256']:
        raise ValueError('Skipped round changed optimizer bytes')
    if stats['pre_update_surrogate_loss'] is not None or stats['gradient_norm_before_clipping'] is not None:
        raise ValueError('Skipped round claims a gradient')
else:
    if not math.isfinite(stats['pre_update_surrogate_loss']) or not math.isfinite(stats['gradient_norm_before_clipping']) or stats['gradient_norm_before_clipping'] <= 0:
        raise ValueError('Invalid update loss or gradient')
write_json(a.output, dict(role='verified_online_policy_round', report=report, optimizer_receipt=receipt,
    completion=complete, verification=dict(all_completion_hashes_match=True,
    exact_selection_and_objective_accounting=True, finite_adapter_tensors=len(result),changed_adapter_tensors=changed,
    measured_parameter_delta_l2=math.sqrt(delta),reconstructed_pre_update_surrogate_loss=reconstructed_loss,verification_script_sha256=sha256_file(Path(__file__))),
    note='Verifies downloaded weights, hashes, probability coverage and update accounting. Optimizer tensor mapping/moments are checked by the GPU restoration helper; this local verifier does not deserialize Torch optimizer state. No efficacy claim.'))
print(dict(branch=request['branch'],round_index=request['round_index'],optimizer_steps=step,changed_tensors=changed))
