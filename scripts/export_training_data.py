"""Export completed verified pools; never infer eligibility from partial records."""
import argparse
import collections
import json
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, write_json
from cexsearch.training_data import make_example
from cexsearch.overlap import heldout_source_hashes, hash_set_digest
from cexsearch.stability import stable_examples
from cexsearch.statements import repair_statement

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--pool', type=Path, action='append', required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--matched-selection', type=Path)
parser.add_argument('--source-kind', choices=['human', 'synthetic_mutation', 'model_generated'])
parser.add_argument('--stability', type=Path, help='Completed repeat audit over the exact supplied pools')
parser.add_argument('--statement-repairs', type=Path)
parser.add_argument('--prompt-variant', choices=['original', 'public_pass'], default='original')
args = parser.parse_args()
statement_repairs = json.loads(args.statement_repairs.read_text()) if args.statement_repairs else None
if bool(args.matched_selection) != bool(args.source_kind):
    parser.error('--matched-selection and --source-kind must be supplied together')
manifest_path = Path('configs/problem-splits-v1.json')
quarantine_path = Path('reports/pool-overlap-audit.json')
manifest = {r['id']: r for r in json.loads(manifest_path.read_text())}
quarantined = set(json.loads(quarantine_path.read_text())['cross_split_occurrences'])
heldout_hashes = heldout_source_hashes(manifest.values())
quarantined.update(heldout_hashes)
examples = []; seen = set(); files = {}
for pool in args.pool:
    summary = json.loads((pool / 'summary.json').read_text())
    metadata = json.loads((pool / 'metadata.json').read_text())
    if summary['role'] != 'training_pool_construction' or metadata['split'] != 'train':
        raise ValueError('Not a completed training construction run')
    if summary['problems_attempted'] != len(metadata['selected_ids']):
        raise ValueError('Incomplete task accounting')
    for name in ['summary.json', 'metadata.json']:
        files[str(pool / name)] = sha256_file(pool / name)
    retained = 0
    for problem_id in metadata['selected_ids']:
        report_path = pool / (problem_id + '.json')
        report = json.loads(report_path.read_text())
        files[str(report_path)] = sha256_file(report_path)
        if report['status'] != 'verified':
            continue
        path = pool / (problem_id + '-records.json')
        files[str(path)] = sha256_file(path)
        records = json.loads(path.read_text())
        if {r['source_sha256'] for r in records} != {b['source_sha256'] for b in report['bugs']}:
            raise ValueError('Report and records disagree')
        retained += len(records)
        for record in records:
            key = (record['id'], record['source_sha256'])
            if record['id'] != problem_id or key in seen:
                raise ValueError('Duplicate or misplaced source')
            seen.add(key)
            prepared = dict(record, statement=repair_statement(problem_id, record['statement'], statement_repairs))
            examples.append(make_example(prepared, manifest[problem_id], quarantined, args.prompt_variant))
    if retained != summary.get('retained_bugs', summary.get('retained_human_bugs')):
        raise ValueError('Retained count mismatch')
stability_info = None
if args.stability:
    audit_metadata = json.loads((args.stability/'metadata.json').read_text())
    audit_summary = json.loads((args.stability/'summary.json').read_text())
    expected_pools = {(sha256_file(pool/'metadata.json'), sha256_file(pool/'summary.json')) for pool in args.pool}
    audited_pools = {(r['metadata_sha256'], r['summary_sha256']) for r in audit_metadata['pools']}
    if expected_pools != audited_pools:
        raise ValueError('Stability audit pool provenance differs')
    rows = []
    for path in sorted(args.stability.glob('*.json')):
        value = json.loads(path.read_text())
        files[str(path)] = sha256_file(path)
        if isinstance(value, list):
            rows.extend(value)
    before = len(examples)
    examples = stable_examples(examples, rows, audit_summary)
    stability_info = {'audit': str(args.stability), 'before': before,
                      'retained': len(examples), 'excluded': before-len(examples)}
selection_info = None
if args.matched_selection:
    selection = json.loads(args.matched_selection.read_text())
    wanted = {(row['id'], source_hash) for row in selection['matched']
              for source_hash in row['sources'][args.source_kind]}
    if not wanted or len(wanted) != selection['matched_examples_per_source']:
        raise ValueError('Invalid matched selection count')
    examples = [r for r in examples if r['source_kind'] == args.source_kind
                and (r['id'], r['source_sha256']) in wanted]
    if {(r['id'], r['source_sha256']) for r in examples} != wanted:
        raise ValueError('Matched selection references unavailable records')
    selection_info = {'sha256': sha256_file(args.matched_selection), 'source_kind': args.source_kind}
examples.sort(key=lambda r: (r['id'], r['source_sha256']))
args.output.mkdir(parents=True, exist_ok=False)
dataset = args.output / 'train.jsonl'
dataset.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in examples))
write_json(args.output / 'manifest.json', {
    'role': 'supervised_training_export', 'git': git_state(),
    'examples': len(examples), 'problems': len({r['id'] for r in examples}),
    'source_counts': dict(collections.Counter(r['source_kind'] for r in examples)),
    'split_manifest_sha256': sha256_file(manifest_path),
    'quarantine_sha256': sha256_file(quarantine_path),
    'heldout_source_hashes_digest': hash_set_digest(heldout_hashes),
    'heldout_source_hashes_count': len(heldout_hashes),
    'dataset_sha256': sha256_file(dataset), 'input_files_sha256': files, 'matched_selection': selection_info,
    'stability_filter': stability_info,
    'prompt_variant': args.prompt_variant,
    'statement_repairs_sha256': sha256_file(args.statement_repairs) if args.statement_repairs else None,
    'note': 'Training witnesses are assistant targets only; no held-out data. Token lengths must be audited before training. No truncation applied.',
})
print('Exported', len(examples), 'examples on', len({r['id'] for r in examples}), 'training problems')
