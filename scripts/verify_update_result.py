"""Independently verify a downloaded one-step result and optional shared-policy logps."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from cexsearch.policy_gradient import leave_one_out_advantages
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle', type=Path, required=True)
p.add_argument('--result', type=Path, required=True)
p.add_argument('--initial-adapter', type=Path, required=True)
p.add_argument('--reference-result', type=Path)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite verification report')
read = lambda path: json.loads(path.read_text())
rows = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
manifest = read(args.bundle/'manifest.json')
if manifest['role'] not in ('rloo_update_request', 'successful_trajectory_update_request'):
    raise ValueError('Wrong update request role')
for name, digest in manifest['files_sha256'].items():
    if Path(name).name != name or sha256_file(args.bundle/name) != digest:
        raise ValueError('Prepared bundle changed: '+name)
complete = read(args.result/'complete.json')
for name, field in [('adapter/adapter_model.safetensors', 'adapter_sha256'),
                    ('report.json', 'report_sha256'), ('optimizer.pt', 'optimizer_sha256'),
                    ('pre-update-log-probabilities.jsonl', 'pre_update_log_probabilities_sha256')]:
    if sha256_file(args.result/name) != complete[field]: raise ValueError('Result changed: '+name)
report = read(args.result/'report.json')
if report['request_manifest_sha256'] != sha256_file(args.bundle/'manifest.json'):
    raise ValueError('Result does not match prepared request')
if report['config'] != read(args.bundle/'config.json') or report['selection'] != read(args.bundle/'selection.json'):
    raise ValueError('Result config or selection differs')
if complete['optimizer_steps'] != 1 or report['optimizer_steps'] != 1:
    raise ValueError('Expected completed one-step result')
control = manifest['role'] == 'successful_trajectory_update_request'
expected_role = 'successful_trajectory_single_update_result' if control else 'rloo_single_update_smoke_result'
if report['role'] != expected_role: raise ValueError('Wrong result role')
initial = sha256_file(args.initial_adapter/'adapter_model.safetensors')
if initial != manifest['initial_adapter_sha256'] or initial != report['initial_adapter_sha256']:
    raise ValueError('Starting adapter differs')
if sha256_file(args.initial_adapter/'adapter_config.json') != manifest['initial_adapter_config_sha256']:
    raise ValueError('Starting adapter configuration differs')
batch = rows(args.bundle/('matched-successes.jsonl' if control else 'eligible.jsonl'))
expected = {(r['group_id'], r['sample_index']): r for r in batch}
if len(expected) != len(batch) or report['sequence_denominator'] != len(batch):
    raise ValueError('Wrong objective denominator or duplicate source')
weights = {}
for group_id in {r['group_id'] for r in batch}:
    group = sorted((r for r in batch if r['group_id'] == group_id), key=lambda r: r['sample_index'])
    values = [1.] * len(group) if control else leave_one_out_advantages([r['reward'] for r in group])
    weights.update({(r['group_id'], r['sample_index']): a for r, a in zip(group, values)})
saved = rows(args.result/'pre-update-log-probabilities.jsonl')
observed = {}; loss = 0.
for r in saved:
    key = r['group_id'], r['sample_index']; values = r['token_log_probabilities']
    if key in observed or key not in expected: raise ValueError('Wrong saved trajectory coverage')
    if r['reward'] != expected[key]['reward'] or r['advantage'] != weights[key]:
        raise ValueError('Saved objective weight differs')
    if len(values) != len(expected[key]['completion_ids']) or not all(math.isfinite(v) and v <= 0 for v in values):
        raise ValueError('Incomplete or invalid token log probabilities')
    observed[key] = values; loss -= weights[key] * sum(values) / len(batch)
if observed.keys() != expected.keys(): raise ValueError('Missing saved trajectory')
if report['gradient_sequences'] != sum(v != 0 for v in weights.values()):
    raise ValueError('Gradient sequence count differs')
if not math.isclose(loss, report['pre_update_surrogate_loss'], rel_tol=1e-5, abs_tol=1e-5):
    raise ValueError('Independent loss reconstruction differs')
old = load_file(str(args.initial_adapter/'adapter_model.safetensors'))
new = load_file(str(args.result/'adapter/adapter_model.safetensors'))
if old.keys() != new.keys(): raise ValueError('Adapter tensor keys differ')
squared = 0.; changed = 0
for name in old:
    if old[name].shape != new[name].shape or not np.isfinite(new[name]).all():
        raise ValueError('Invalid updated tensor: '+name)
    delta = new[name].astype(np.float64)-old[name].astype(np.float64)
    squared += float(np.square(delta).sum()); changed += int(np.any(delta))
if not squared > 0 or not math.isclose(math.sqrt(squared), report['adapter_parameter_delta_l2'], rel_tol=1e-5):
    raise ValueError('Independent parameter delta differs')
verification = dict(all_completion_hashes_match=True, pre_update_log_probability_coverage=len(saved),
    finite_nonpositive_log_probabilities=True, finite_adapter_tensors=len(new), changed_adapter_tensors=changed,
    adapter_parameter_delta_l2=math.sqrt(squared), independently_reconstructed_loss=loss,
    verification_script_sha256=sha256_file(Path(__file__)))
if args.reference_result:
    reference = read(args.reference_result/'report.json'); marker = read(args.reference_result/'complete.json')
    path = args.reference_result/'pre-update-log-probabilities.jsonl'
    if (sha256_file(path) != marker['pre_update_log_probabilities_sha256'] or
        sha256_file(args.reference_result/'report.json') != marker['report_sha256'] or
        reference['initial_adapter_sha256'] != initial):
        raise ValueError('Reference log-probability provenance differs')
    ref = {(r['group_id'], r['sample_index']): r['token_log_probabilities'] for r in rows(path)}
    if any(k not in ref or len(v) != len(ref[k]) for k, v in observed.items()):
        raise ValueError('Reference trajectory coverage differs')
    differences = [abs(a-b) for k, v in observed.items() for a, b in zip(v, ref[k])]
    verification.update(reference_logps_sha256=sha256_file(path), reference_compared_tokens=len(differences),
        reference_logp_max_abs_difference=max(differences), reference_logps_within_1e_4=max(differences) <= 1e-4)
report.update(completion=complete, local_verification=verification)
write_json(args.output, report)
print(json.dumps(verification, indent=2))
