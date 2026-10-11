"""Bind a corrected later-round request set to its verified preceding RL endpoint."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--round-index', type=int, required=True)
p.add_argument('--parent-result', type=Path, required=True)
p.add_argument('--verification', type=Path, required=True)
p.add_argument('--schedule', type=Path, default=Path('outputs/online-rloo-semantic-v2/schedule'))
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists(): raise ValueError('Refusing to overwrite a fresh rollout export')
read = lambda path: json.loads(path.read_text())
protocol_path = Path('configs/online-rloo-semantic-v2.json')
protocol = read(protocol_path); protocol_hash = sha256_file(protocol_path)
semantic_path = Path(protocol['semantic_reward_protocol'])
if sha256_file(semantic_path) != protocol['semantic_reward_protocol_sha256']:
    raise ValueError('Corrected semantic reward protocol changed')
semantic = read(semantic_path)
for name, expected in {**protocol['implementation_sha256'], **semantic['files_sha256']}.items():
    if sha256_file(Path(name)) != expected:
        raise ValueError('Frozen learning implementation/review changed: '+name)

if not 1 <= a.round_index < protocol['rounds']:
    raise ValueError('Use the initial exporter for round zero; no post-endpoint sampling')
schedule = read(a.schedule/'manifest.json')
if schedule['role'] != 'prepared_fresh_rloo_training_schedule' or schedule['config'] != protocol or schedule['config_sha256'] != protocol_hash:
    raise ValueError('Wrong frozen schedule')
verified = read(a.verification); report = read(a.parent_result/'report.json')
complete = read(a.parent_result/'complete.json'); receipt = read(a.parent_result/'optimizer-receipt.json')
if (verified['role'] != 'verified_online_policy_round' or verified['report'] != report
    or verified['completion'] != complete or verified['optimizer_receipt'] != receipt
    or complete['role'] != 'online_policy_round_complete'):
    raise ValueError('Parent result differs from its verification')
checks = verified['verification']
if (checks['verification_script_sha256'] != sha256_file(Path('scripts/verify_online_round.py'))
    or checks['all_completion_hashes_match'] is not True
    or checks['exact_selection_and_objective_accounting'] is not True
    or checks['finite_adapter_tensors'] != 504):
    raise ValueError('Parent has not passed the current checkpoint verifier')
if (report['branch'] != 'rloo' or report['round_index'] != a.round_index-1
    or report['protocol_sha256'] != protocol_hash or receipt['branch'] != 'rloo'
    or receipt['completed_round'] != a.round_index-1 or receipt['protocol_sha256'] != protocol_hash
    or report['total_optimizer_steps'] != receipt['total_steps']):
    raise ValueError('Sampling requires the immediately preceding RLOO branch')
actual_files = {str(p.relative_to(a.parent_result)) for p in a.parent_result.rglob('*') if p.is_file() and p != a.parent_result/'complete.json'}
if complete['files_sha256'].keys() != actual_files:
    raise ValueError('Parent checkpoint file coverage differs')
for name, expected in complete['files_sha256'].items():
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or sha256_file(a.parent_result/path) != expected:
        raise ValueError('Verified parent changed: '+name)
adapter_hash = sha256_file(a.parent_result/'adapter/adapter_model.safetensors')
if receipt['adapter_sha256'] != adapter_hash or receipt['optimizer_sha256'] != sha256_file(a.parent_result/'optimizer.pt'):
    raise ValueError('Parent receipt/checkpoint hash differs')
request_path = a.schedule/f'round-{a.round_index:03d}-requests.json'
if sha256_file(request_path) != schedule['requests_sha256'][request_path.name]:
    raise ValueError('Scheduled requests changed')
source = Path(protocol['training_export']); source_manifest = read(source/'manifest.json')
if source_manifest.get('data_review_complete') is not True:
    raise ValueError('Unreviewed source export')
if sha256_file(source/'manifest.json') not in semantic['allowed_source_manifest_sha256']:
    raise ValueError('Source export absent from corrected reward protocol')
if sha256_file(source/'manifest.json') != protocol['training_export_manifest_sha256'] or sha256_file(source/'train.jsonl') != source_manifest['dataset_sha256']:
    raise ValueError('Original training export changed')
requests = read(request_path)
if len(requests) != protocol['groups_per_round']*protocol['samples_per_source']:
    raise ValueError('Incomplete scheduled request set')
records = {(r['id'],r['source_sha256']):r for r in map(json.loads,(source/'train.jsonl').read_text().splitlines())}
for request in requests:
    row = records[request['id'],request['source_sha256']]
    if request['split'] != 'train' or row['split'] != 'train' or request['messages'] != [row['messages'][0]]:
        raise ValueError('Held-out or modified source prompt')
config = {key:protocol[key] for key in ['model','revision','seed','samples_per_source',
    'max_new_tokens','max_context_tokens','temperature','top_p','top_k','enable_thinking']}
config.update(role='training_policy_rollout_protocol', problems=protocol['groups_per_round'],
    adapter_sha256=adapter_hash, note='Fresh scheduled round at the immediately preceding verified RLOO endpoint; no old batch replay.')
a.output.mkdir(parents=True)
(a.output/'requests.json').write_bytes(request_path.read_bytes())
write_json(a.output/'config.json',config)
write_json(a.output/'selection.json',dict(groups=protocol['groups_per_round'],requests=len(requests),round_index=a.round_index))
write_json(a.output/'manifest.json',dict(role='training_policy_rollout_export',git=git_state(),config=config,
    config_sha256=sha256_file(a.output/'config.json'),requests_sha256=sha256_file(a.output/'requests.json'),
    selection_sha256=sha256_file(a.output/'selection.json'),dataset_sha256=source_manifest['dataset_sha256'],
    source_manifest_sha256=sha256_file(source/'manifest.json'),token_audit_sha256=protocol['training_token_audit_sha256'],
    split_manifest_sha256=protocol['split_manifest_sha256'],groups=protocol['groups_per_round'],requests=len(requests),
    round_index=a.round_index,semantic_reward_protocol_sha256=protocol['semantic_reward_protocol_sha256'],online_protocol_sha256=protocol_hash,online_schedule_sha256=sha256_file(a.schedule/'manifest.json'),
    parent_result_completion_sha256=sha256_file(a.parent_result/'complete.json'),parent_verification_sha256=sha256_file(a.verification),
    preparer_sha256=sha256_file(Path(__file__))))
print(dict(round_index=a.round_index,requests=len(requests),adapter_sha256=adapter_hash,
           note='Fresh training rollout export only; no sampling or update performed.'))
