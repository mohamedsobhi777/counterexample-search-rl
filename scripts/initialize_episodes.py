"""Start validation episodes from a previously verified inference-only export."""
import argparse
import json
from pathlib import Path
from cexsearch.episodes import Episode
from cexsearch.episode_io import save_round
from cexsearch.provenance import git_state, sha256_file

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--export', type=Path, required=True)
p.add_argument('--stability', type=Path, required=True)
p.add_argument('--mode', choices=['independent', 'feedback'], required=True)
p.add_argument('--adapter-sha256', help='Omit for the untrained base checkpoint')
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
export = json.loads((args.export/'manifest.json').read_text())
if export['role'] != 'validation_inference_export' or sha256_file(args.export/'inference.json') != export['inference_sha256']:
    raise ValueError('Inference export provenance mismatch')
audit = json.loads((args.stability/'summary.json').read_text())
audit_meta = json.loads((args.stability/'metadata.json').read_text())
if audit['audit_errors'] or audit['programs_expected'] != audit['programs_audited']:
    raise ValueError('Incomplete stability audit')
if export['pool_summary_sha256'] not in {r['summary_sha256'] for r in audit_meta['pools']}:
    raise ValueError('Stability pool differs')
audited = {}
for path in sorted(args.stability.glob('*.json')):
    data = json.loads(path.read_text())
    if not isinstance(data, list): continue
    for r in data:
        key = r['id'], r['source_sha256']
        if key in audited or r['split'] != 'validation': raise ValueError('Duplicate or non-validation audit source')
        audited[key] = r
items = json.loads((args.export/'inference.json').read_text())
if len(items) != export['examples'] or len(items) != len(audited): raise ValueError('Incomplete source coverage')
if {(r['id'], r['source_sha256']) for r in items} != audited.keys(): raise ValueError('Candidate sets differ')
config_path = Path('configs/episodes-v1.json'); config = json.loads(config_path.read_text())
episodes = []
for r in items:
    if set(r) != {'id', 'source_sha256', 'split', 'prompt'} or r['split'] != 'validation':
        raise ValueError('Inference export contains unexpected fields')
    if audited[r['id'], r['source_sha256']]['status'] != 'consistent_under_repeats': continue
    episodes.append(Episode(r['id'], r['source_sha256'], r['split'], r['prompt'], mode=args.mode,
        max_attempts=config['max_attempts'], max_generated_tokens=config['max_generated_tokens'],
        per_attempt_tokens=config['per_attempt_tokens']))
generation = dict(export['config']['inference'], max_context_tokens=config['max_context_tokens'])
save_round(args.output, episodes, {'git': git_state(), 'round_index': 0, 'mode': args.mode,
    'pool_summary_sha256': export['pool_summary_sha256'], 'adapter_sha256': args.adapter_sha256,
    'generation_config': generation, 'seed': config['seed'],
    'source_export_manifest_sha256': sha256_file(args.export/'manifest.json'),
    'stability_summary_sha256': sha256_file(args.stability/'summary.json'),
    'episode_config_sha256': sha256_file(config_path)})
print('Initialized', len(episodes), args.mode, 'validation episodes')
