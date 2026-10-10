"""Freeze a one-attempt thinking control from verified, untouched base episodes."""
import argparse
import json
import tarfile
from pathlib import Path
from cexsearch.episode_io import load_round, save_round
from cexsearch.episodes import Episode
from cexsearch.provenance import git_state, sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--base-round', type=Path, required=True)
p.add_argument('--config', type=Path, default=Path('configs/reasoning-baseline-v1.json'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
episodes, old = load_round(args.base_round)
config = json.loads(args.config.read_text())
if config['role'] != 'reasoning_validation_protocol' or config['adapter_sha256'] is not None:
    raise ValueError('Only the frozen untrained reasoning control is supported')
if not config['enable_thinking'] or config['max_attempts'] != 1:
    raise ValueError('Expected a single reasoning-enabled attempt')
if config['max_generated_tokens'] != config['per_attempt_tokens'] or config['answer_boundary'] != 'last_end_think_token_required':
    raise ValueError('Unexpected budget or final-answer policy')
if old['adapter_sha256'] is not None or old['round_index'] != 0 or any(e.events for e in episodes):
    raise ValueError('Base episodes must be untrained and untouched')
if len(episodes) != config['expected_candidates'] or old['seed'] != config['seed']:
    raise ValueError('Candidate coverage or seed changed')
if any(old['generation_config'][k] != config[k] for k in ['model', 'revision']):
    raise ValueError('Base model identity changed')
generation = dict(old['generation_config'])
generation.update({k:config[k] for k in ['enable_thinking', 'temperature', 'top_p', 'top_k', 'min_p', 'max_context_tokens']})
generation['max_new_tokens'] = config['per_attempt_tokens']
generation['initial_attempts'] = 1
prepared = [Episode(e.problem_id, e.source_sha256, e.split, e.prompt, mode='independent',
    max_attempts=1, max_generated_tokens=config['max_generated_tokens'],
    per_attempt_tokens=config['per_attempt_tokens']) for e in episodes]
runner = Path('scripts/colab/infer_reasoning_baseline.py')
helper = Path('src/cexsearch/reasoning.py')
save_round(args.output, prepared, dict(old, git=git_state(), mode='independent',
    generation_config=generation, episode_config_sha256=sha256_file(args.config),
    reasoning_protocol_sha256=sha256_file(args.config), runner_sha256=sha256_file(runner),
    boundary_helper_sha256=sha256_file(helper), parent_base_manifest_sha256=sha256_file(args.base_round/'manifest.json')))
for name, source in [('runner.py', runner), ('reasoning.py', helper), ('config.json', args.config)]:
    (args.output/name).write_bytes(source.read_bytes())
write_json(args.output/'run.json', {'output_name':'base-thinking-round-000'})
with tarfile.open(args.output/'inference-bundle.tar.gz', 'w:gz') as archive:
    for name in ['manifest.json', 'requests.json', 'run.json', 'config.json', 'runner.py', 'reasoning.py']:
        archive.add(args.output/name, arcname=name)
print('Prepared', len(prepared), 'reasoning requests; no inference executed')
