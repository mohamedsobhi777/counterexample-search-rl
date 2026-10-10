"""Export training prompts for grouped policy sampling, without stored witnesses."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, write_json
from cexsearch.rollouts import select_training_requests

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--export', type=Path, required=True)
p.add_argument('--token-audit', type=Path, required=True)
p.add_argument('--config', type=Path, default=Path('configs/rl-rollout-smoke-v1.json'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite rollout export')
manifest = json.loads((args.export/'manifest.json').read_text())
audit = json.loads(args.token_audit.read_text()); config = json.loads(args.config.read_text())
if manifest['role'] != 'supervised_training_export' or audit['role'] != 'training_token_audit':
    raise ValueError('Wrong input artifact role')
if config['role'] != 'training_policy_rollout_protocol': raise ValueError('Wrong protocol role')
dataset_hash = sha256_file(args.export/'train.jsonl')
if dataset_hash != manifest['dataset_sha256'] or dataset_hash != audit['dataset_sha256']:
    raise ValueError('Training dataset changed')
if audit['export_manifest_sha256'] != sha256_file(args.export/'manifest.json'):
    raise ValueError('Tokenizer audit belongs to another export')
for k in ['model', 'revision']:
    if config[k] != audit[k]: raise ValueError('Tokenizer/model mismatch: '+k)
for k in ['prompt_variant', 'statement_repairs_sha256']:
    if audit[k] != manifest[k]: raise ValueError('Prompt audit mismatch: '+k)
splits = Path('configs/problem-splits-v1.json')
if sha256_file(splits) != manifest['split_manifest_sha256']: raise ValueError('Partition manifest changed')
partitions = {r['id']: r['split'] for r in json.loads(splits.read_text())}
examples = [json.loads(line) for line in (args.export/'train.jsonl').read_text().splitlines()]
if len(examples) != manifest['examples']: raise ValueError('Training record count differs')
requests, summary = select_training_requests(examples, audit['rows'], partitions, config)
args.output.mkdir(parents=True)
write_json(args.output/'requests.json', requests)
write_json(args.output/'selection.json', summary)
write_json(args.output/'manifest.json', {'role': 'training_policy_rollout_export', 'git': git_state(),
    'dataset_sha256': dataset_hash, 'source_manifest_sha256': sha256_file(args.export/'manifest.json'),
    'token_audit_sha256': sha256_file(args.token_audit), 'split_manifest_sha256': sha256_file(splits),
    'config_sha256': sha256_file(args.config), 'config': config,
    'requests_sha256': sha256_file(args.output/'requests.json'),
    'selection_sha256': sha256_file(args.output/'selection.json'),
    'groups': summary['groups'], 'requests': len(requests)})
print('Exported', summary['groups'], 'training groups,', len(requests), 'requests; no assistant targets')
