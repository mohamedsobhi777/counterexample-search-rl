"""Audit exact training-template token lengths before source matching/training.

Run with: uv run --extra tokenization python scripts/audit_token_lengths.py ...
No model weights or accelerator are required.
"""
import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--export', type=Path, required=True)
p.add_argument('--parent-export', type=Path, required=True)
p.add_argument('--config', type=Path, default=Path('configs/sft-human-baseline-v1.json'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
manifest = json.loads((args.export/'manifest.json').read_text())
parent_manifest = json.loads((args.parent_export/'manifest.json').read_text())
if sha256_file(args.parent_export/'manifest.json') != manifest['parent_manifest_sha256']:
    raise ValueError('Candidate parent provenance mismatch')
config = json.loads(args.config.read_text()); dataset = args.export/'train.jsonl'
if manifest['role'] != 'candidate_semantically_corrected_export' or sha256_file(dataset) != manifest['dataset_sha256']:
    raise ValueError('Training export provenance mismatch')
tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'], token=False, local_files_only=True)
rows = []; seen = set()
for line in dataset.read_text().splitlines():
    r = json.loads(line); key = r['id'], r['source_sha256']
    if r['split'] != 'train' or key in seen:
        raise ValueError('Held-out or duplicate training source')
    seen.add(key)
    prefix = tokenizer.apply_chat_template(r['messages'][:1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(r['messages'], tokenize=True, add_generation_prompt=False, enable_thinking=False)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError('Training-template prefix mismatch or empty completion')
    rows.append({'id': r['id'], 'source_sha256': r['source_sha256'], 'source_kind': r['source_kind'],
        'split': 'train', 'prompt_tokens': len(prefix), 'target_tokens': len(full)-len(prefix),
        'total_tokens': len(full), 'included': len(full) <= config['max_length']})
if len(rows) != manifest['rows']: raise ValueError('Example count differs')
included = [r for r in rows if r['included']]
report = {'role': 'candidate_training_token_audit', 'training_ready': False, 'audit_script_sha256': sha256_file(Path(__file__)), 'dataset_sha256': manifest['dataset_sha256'],
    'export_manifest_sha256': sha256_file(args.export/'manifest.json'),
    'model': config['model'], 'revision': config['revision'], 'max_length': config['max_length'],
    'prompt_variant': parent_manifest.get('prompt_variant', 'original'),
    'statement_repairs_sha256': parent_manifest.get('statement_repairs_sha256'),
    'included_examples': len(included), 'excluded_examples': len(rows)-len(included),
    'included_problems': len({r['id'] for r in included}),
    'one_epoch_full_tokens': sum(r['total_tokens'] for r in included),
    'one_epoch_target_tokens': sum(r['target_tokens'] for r in included), 'rows': rows,
    'note': 'Candidate export token accounting only, not authorization to train. Matches the completion-only SFT template. No truncation; context filtering must precede final common-task matching. Token counts are dataset volume, not measured optimizer exposure.'}
if args.output.exists(): raise ValueError('Refusing to overwrite token audit')
write_json(args.output, report)
print({k: v for k, v in report.items() if k not in ['rows', 'note']})
