"""Freeze training-only contexts for all fresh RLOO rounds before rewards."""
import argparse
import json
from pathlib import Path
from cexsearch.online_schedule import build_online_schedule
from cexsearch.provenance import git_state, sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--export', type=Path, default=Path('outputs/sft-human-stable-repaired-v1'))
p.add_argument('--audit', type=Path, default=Path('reports/human-repaired-token-audit-v1.json'))
p.add_argument('--config', type=Path, default=Path('configs/online-rloo-development-v1.json'))
p.add_argument('--output', type=Path, required=True)
p.add_argument('--report', type=Path, required=True)
args = p.parse_args()
if args.output.exists() or args.report.exists():
    raise ValueError('Refusing to overwrite a prepared schedule')
read = lambda path: json.loads(path.read_text())
config = read(args.config)
manifest = read(args.export/'manifest.json')
audit = read(args.audit)
splits = Path('configs/problem-splits-v1.json')
if config['role'] != 'fresh_round_rloo_development_protocol' or manifest['role'] != 'supervised_training_export' or audit['role'] != 'training_token_audit':
    raise ValueError('Wrong preparation artifacts')
for path, key in [(args.export/'manifest.json', 'training_export_manifest_sha256'),
                  (args.audit, 'training_token_audit_sha256'), (splits, 'split_manifest_sha256')]:
    if sha256_file(path) != config[key]:
        raise ValueError('Frozen artifact changed: '+str(path))
if sha256_file(args.export/'train.jsonl') != manifest['dataset_sha256'] or audit['dataset_sha256'] != manifest['dataset_sha256']:
    raise ValueError('Training dataset differs')
if audit['export_manifest_sha256'] != config['training_export_manifest_sha256'] or manifest['split_manifest_sha256'] != config['split_manifest_sha256']:
    raise ValueError('Training provenance differs')
for key in ['model', 'revision']:
    if audit[key] != config[key]: raise ValueError('Model/tokenizer differs')
for key in ['prompt_variant', 'statement_repairs_sha256']:
    if audit[key] != manifest[key]: raise ValueError('Prompt audit differs')
rows = [json.loads(line) for line in (args.export/'train.jsonl').read_text().splitlines()]
if len(rows) != manifest['examples']: raise ValueError('Source coverage differs')
rounds, summary = build_online_schedule(rows, audit['rows'], {r['id']:r['split'] for r in read(splits)}, config)
args.output.mkdir(parents=True)
files = {}
for index, requests in enumerate(rounds):
    path = args.output/f'round-{index:03d}-requests.json'
    write_json(path, requests)
    files[path.name] = sha256_file(path)
report = dict(role='prepared_fresh_rloo_training_schedule', git=git_state(),
    config_sha256=sha256_file(args.config), config=config, selection=summary,
    requests_sha256=files, selector_sha256=sha256_file(Path('src/cexsearch/online_schedule.py')),
    preparer_sha256=sha256_file(Path(__file__)),
    note='Training-only user prompts; no assistant targets. No new rollout, reward, optimizer or validation results.')
write_json(args.output/'manifest.json', report)
write_json(args.report, report)
print(json.dumps(summary, indent=2))
