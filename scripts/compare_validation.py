"""Compare completed runs on identical stable sources and matched inference caps."""
import argparse
import json
from pathlib import Path
from cexsearch.comparison import paired_problem_comparison
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--control', type=Path, required=True)
p.add_argument('--treatment', type=Path, required=True)
p.add_argument('--stability', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--allow-prompt-change', action='store_true', help='Only for within-checkpoint prompt comparisons')
args = p.parse_args()
files = {}
def read(path):
    files[str(path)] = sha256_file(path)
    return json.loads(path.read_text())
def rows(root):
    values = {}
    for path in sorted(root.glob('*.json')):
        data = read(path)
        if not isinstance(data, list): continue
        for row in data:
            key = row['id'], row['source_sha256']
            if key in values: raise ValueError('Duplicate candidate')
            values[key] = row
    return values
audit = read(args.stability/'summary.json')
audit_meta = read(args.stability/'metadata.json')
stable = rows(args.stability)
if audit['audit_errors'] or audit['programs_expected'] != audit['programs_audited'] or len(stable) != audit['programs_audited']:
    raise ValueError('Incomplete stability audit')
loaded = []
for root in [args.control, args.treatment]:
    summary = read(root/'summary.json'); metadata = read(root.parent/'result'/'metadata.json')
    complete = read(root.parent/'result'/'complete.json')
    prediction_path = root.parent/'result'/'predictions.jsonl'
    if complete['predictions_sha256'] != sha256_file(prediction_path) or summary['predictions_sha256'] != complete['predictions_sha256']:
        raise ValueError('Prediction provenance mismatch')
    if summary['pool_summary_sha256'] not in {r['summary_sha256'] for r in audit_meta['pools']}:
        raise ValueError('Different audit pool')
    judged = rows(root)
    if judged.keys() != stable.keys() or len(judged) != summary['eligible'] or len(judged) != complete['examples']:
        raise ValueError('Incomplete or mismatched evaluation candidates')
    retained = {key: row for key, row in judged.items() if stable[key]['status'] == 'consistent_under_repeats'}
    loaded.append((summary, metadata, retained))
control, treatment = loaded
for key in ['model', 'revision', 'parameters']:
    if control[1][key] != treatment[1][key]: raise ValueError('Inference settings differ: '+key)
if args.allow_prompt_change:
    if control[1]['adapter_sha256'] != treatment[1]['adapter_sha256']:
        raise ValueError('Prompt comparison must hold checkpoint fixed')
elif control[1]['inference_sha256'] != treatment[1]['inference_sha256']:
    raise ValueError('Training comparison must use identical prompts')
report = paired_problem_comparison(*[{k: v['found'] for k, v in item[2].items()} for item in loaded])
report.update(role='validation_paired_comparison', control=str(args.control), treatment=str(args.treatment),
              prompt_change=args.allow_prompt_change, input_files_sha256=files)
for label, (summary, metadata, retained) in zip(['control', 'treatment'], loaded):
    report[label+'_metrics'] = {'eligible': len(retained), 'found': sum(r['found'] for r in retained.values()),
        'generated_tokens': sum(r['generated_tokens'] for r in retained.values()),
        'generation_seconds': sum(r['generation_seconds'] for r in retained.values()),
        'public_input_token_matches': sum(r['public_input_token_match'] for r in retained.values()),
        'adapter_sha256': metadata['adapter_sha256'], 'prompt_variant': summary.get('prompt_variant', 'original')}
report['budget_note'] = 'Same maximum decoding caps, not equal realized token expenditure. Findings require separate input-constraint and repeated-execution audits. No final-test estimate.'
if args.output.exists(): raise ValueError('Refusing to overwrite comparison')
write_json(args.output, report)
print('Problem-mean difference:', report['problem_mean_difference'], '95% descriptive interval:', report['percentile_95_interval'])
