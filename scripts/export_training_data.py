"""Export completed verified pools; never infer eligibility from partial records."""
import argparse
import collections
import json
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, write_json
from cexsearch.training_data import make_example

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--pool', type=Path, action='append', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
manifest_path = Path('configs/problem-splits-v1.json')
quarantine_path = Path('reports/pool-overlap-audit.json')
manifest = {r['id']: r for r in json.loads(manifest_path.read_text())}
quarantined = set(json.loads(quarantine_path.read_text())['cross_split_occurrences'])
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
            examples.append(make_example(record, manifest[problem_id], quarantined))
    if retained != summary.get('retained_bugs', summary.get('retained_human_bugs')):
        raise ValueError('Retained count mismatch')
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
    'dataset_sha256': sha256_file(dataset), 'input_files_sha256': files,
    'note': 'Training witnesses are assistant targets only; no held-out data. Token lengths must be audited before training. No truncation applied.',
})
print('Exported', len(examples), 'examples on', len({r['id'] for r in examples}), 'training problems')
