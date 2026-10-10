"""Merge a completed retry of infrastructure failures without rewriting source runs."""
import argparse
import collections
import json
import shutil
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--original', type=Path, required=True)
p.add_argument('--retry', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
def read(root, name):
    return json.loads((root/name).read_text())
original_meta = read(args.original, 'metadata.json'); retry_meta = read(args.retry, 'metadata.json')
original_summary = read(args.original, 'summary.json'); retry_summary = read(args.retry, 'summary.json')
for field in ['split', 'testlib_sha256', 'docker_image']:
    if original_meta[field] != retry_meta[field]:
        raise ValueError('Retry changed ' + field)
for field in ['scan_candidates', 'max_bugs', 'source_kind']:
    if original_meta['config'][field] != retry_meta['config'][field]:
        raise ValueError('Retry changed budget/source ' + field)
if original_summary['role'] != retry_summary['role']:
    raise ValueError('Pool roles differ')
for meta, summary in [(original_meta, original_summary), (retry_meta, retry_summary)]:
    if summary['problems_attempted'] != len(meta['selected_ids']):
        raise ValueError('Incomplete run')
retry_ids = set(retry_meta['selected_ids'])
if not retry_ids <= set(original_meta['selected_ids']):
    raise ValueError('Retry includes new problems')
for problem in retry_ids:
    if read(args.original, problem+'.json')['status'] != 'infrastructure_failure':
        raise ValueError('Only infrastructure failures may be replaced')
args.output.mkdir(parents=True, exist_ok=False)
reports = []; files = {}
for problem in original_meta['selected_ids']:
    source = args.retry if problem in retry_ids else args.original
    report = read(source, problem+'.json')
    if report['id'] != problem:
        raise ValueError('Report identity mismatch')
    reports.append(report)
    names = [problem+'.json']
    if report['status'] in ['verified', 'no_retained_bugs']:
        names.append(problem+'-records.json')
    for name in names:
        shutil.copyfile(source/name, args.output/name)
        files[name] = {'source': str(source/name), 'sha256': sha256_file(source/name)}
write_json(args.output/'metadata.json', {**original_meta, 'git': git_state(),
    'merge_sources': {'original': original_meta, 'retry': retry_meta},
    'superseded_failures': {problem: read(args.original, problem+'.json') for problem in sorted(retry_ids)},
    'file_provenance': files})
summary = {'role': original_summary['role'], 'source_kind': original_summary['source_kind'],
    'problems_attempted': len(reports), 'retained_bugs': sum(len(r['bugs']) for r in reports),
    'status_counts': dict(collections.Counter(r['status'] for r in reports)),
    'counts': dict(sum((collections.Counter(r['counts']) for r in reports), collections.Counter()))}
write_json(args.output/'summary.json', summary)
print(json.dumps(summary, indent=2))
