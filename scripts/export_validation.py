"""Export a strict inference allowlist from a completed validation construction."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, sha256_text, write_json
from cexsearch.training_data import counterexample_prompt
from cexsearch.statements import repair_statement

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--pool', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--prompt-variant', choices=['original', 'public_pass'], default='original')
p.add_argument('--statement-repairs', type=Path)
args = p.parse_args()
repairs = json.loads(args.statement_repairs.read_text()) if args.statement_repairs else None
config = json.loads(Path('configs/validation-v1.json').read_text())
config['prompt_variant'] = args.prompt_variant
config['statement_repairs_sha256'] = sha256_file(args.statement_repairs) if args.statement_repairs else None
manifest_path = Path('configs/problem-splits-v1.json')
if sha256_file(manifest_path) != config['split_manifest_sha256']:
    raise ValueError('Validation split changed')
if sha256_file(Path('reports/pool-overlap-audit.json')) != config['quarantine_sha256']:
    raise ValueError('Source quarantine changed')
manifest = {r['id']: r for r in json.loads(manifest_path.read_text())}
metadata = json.loads((args.pool/'metadata.json').read_text())
summary = json.loads((args.pool/'summary.json').read_text())
if metadata['split'] != 'validation' or summary['role'] != 'validation_pool_construction':
    raise ValueError('Not a completed validation pool')
expected = {r['id'] for r in manifest.values() if r['split'] == 'validation'}
if set(metadata['selected_ids']) != expected or summary['problems_attempted'] != len(expected):
    raise ValueError('Incomplete validation accounting')
items = []; seen = set()
for problem in sorted(expected):
    report = json.loads((args.pool/(problem+'.json')).read_text())
    if report['status'] != 'verified':
        continue
    records = json.loads((args.pool/(problem+'-records.json')).read_text())
    if {r['source_sha256'] for r in records} != {r['source_sha256'] for r in report['bugs']}:
        raise ValueError('Report and records disagree')
    for r in records:
        if r['split'] != 'validation' or r['id'] != problem or sha256_text(r['source']) != r['source_sha256']:
            raise ValueError('Record provenance mismatch')
        key = (problem, r['source_sha256'])
        if key in seen:
            raise ValueError('Duplicate candidate')
        seen.add(key)
        items.append({'id': problem, 'source_sha256': r['source_sha256'], 'split': 'validation',
                      'prompt': counterexample_prompt(repair_statement(problem, r['statement'], repairs), r['source'], args.prompt_variant)})
if len(items) != summary['retained_bugs']:
    raise ValueError('Retained count mismatch')
args.output.mkdir(parents=True, exist_ok=False)
write_json(args.output/'inference.json', items)
write_json(args.output/'manifest.json', {'role': 'validation_inference_export', 'git': git_state(),
    'pool': str(args.pool), 'pool_summary_sha256': sha256_file(args.pool/'summary.json'),
    'inference_sha256': sha256_file(args.output/'inference.json'), 'examples': len(items),
    'problems': len({r['id'] for r in items}), 'config': config,
    'allowed_fields': ['id', 'source_sha256', 'split', 'prompt'],
    'note': 'No construction witnesses, private tests, reference sources, or judge outputs are exported.'})
print('Exported', len(items), 'validation prompts')
