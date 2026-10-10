"""Bind the first frozen online round to the original repaired SFT checkpoint."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--schedule', type=Path, default=Path('outputs/online-rloo-development-v1/schedule'))
p.add_argument('--adapter', type=Path, default=Path('outputs/sft-human-repaired-v1/result/adapter'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite an initial rollout export')
protocol_path = Path('configs/online-rloo-development-v1.json')
protocol = json.loads(protocol_path.read_text())
schedule = json.loads((args.schedule/'manifest.json').read_text())
if schedule['role'] != 'prepared_fresh_rloo_training_schedule' or schedule['config_sha256'] != sha256_file(protocol_path) or schedule['config'] != protocol:
    raise ValueError('Wrong frozen online schedule')
request_path = args.schedule/'round-000-requests.json'
if sha256_file(request_path) != schedule['requests_sha256'][request_path.name]:
    raise ValueError('Initial scheduled requests changed')
if sha256_file(args.adapter/'adapter_model.safetensors') != protocol['initial_adapter_sha256']:
    raise ValueError('Initial rollout must use the original SFT checkpoint')
source = Path('outputs/sft-human-stable-repaired-v1')
source_manifest = json.loads((source/'manifest.json').read_text())
if sha256_file(source/'manifest.json') != protocol['training_export_manifest_sha256'] or sha256_file(source/'train.jsonl') != source_manifest['dataset_sha256']:
    raise ValueError('Training export changed')
requests = json.loads(request_path.read_text())
if len(requests) != protocol['groups_per_round']*protocol['samples_per_source']:
    raise ValueError('Incomplete initial round')
records = {(r['id'],r['source_sha256']):r for r in map(json.loads,(source/'train.jsonl').read_text().splitlines())}
for request in requests:
    row = records[request['id'],request['source_sha256']]
    if request['split'] != 'train' or row['split'] != 'train' or request['messages'] != [row['messages'][0]]:
        raise ValueError('Unexpected rollout conversation or split')
config = {key:protocol[key] for key in ['model','revision','seed','samples_per_source',
    'max_new_tokens','max_context_tokens','temperature','top_p','top_k','enable_thinking']}
config.update(role='training_policy_rollout_protocol', problems=protocol['groups_per_round'],
    adapter_sha256=protocol['initial_adapter_sha256'],
    note='Round zero of the separately frozen 32-round fresh-sample development protocol; no old smoke trajectories.')
args.output.mkdir(parents=True)
(args.output/'requests.json').write_bytes(request_path.read_bytes())
write_json(args.output/'config.json', config)
write_json(args.output/'selection.json', dict(groups=protocol['groups_per_round'], requests=len(requests), round_index=0))
write_json(args.output/'manifest.json', dict(role='training_policy_rollout_export', git=git_state(),
    config=config, config_sha256=sha256_file(args.output/'config.json'),
    requests_sha256=sha256_file(args.output/'requests.json'), selection_sha256=sha256_file(args.output/'selection.json'),
    dataset_sha256=source_manifest['dataset_sha256'], source_manifest_sha256=sha256_file(source/'manifest.json'),
    token_audit_sha256=protocol['training_token_audit_sha256'], split_manifest_sha256=protocol['split_manifest_sha256'],
    groups=protocol['groups_per_round'], requests=len(requests), round_index=0,
    online_protocol_sha256=sha256_file(protocol_path), online_schedule_sha256=sha256_file(args.schedule/'manifest.json'),
    preparer_sha256=sha256_file(Path(__file__))))
print('Prepared 128 fresh training requests at the original SFT checkpoint; sampling has not run.')
