"""Check completed episode accounting and derive unchanged per-problem audit inputs."""
import argparse
import json
from pathlib import Path
from cexsearch.episode_io import load_round
from cexsearch.episode_metrics import costs
from cexsearch.episodes import feedback_from_judgment
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--round', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--audit-output', type=Path, required=True)
args = p.parse_args()
if args.output.exists() or args.audit_output.exists(): raise ValueError('Refusing to overwrite reporting artifacts')
episodes, manifest = load_round(args.round)
summary = json.loads((args.round/'summary.json').read_text())
judgments = json.loads((args.round/'judgments.json').read_text())
if summary['role'] != 'validation_episode_progress' or summary['rounds_completed'] != manifest['round_index']:
    raise ValueError('Wrong summary role or round')
measured = costs(episodes)
for key in ['eligible', 'found', 'generated_tokens', 'prompt_tokens', 'generation_seconds', 'status_counts', 'executions']:
    if summary[key] != measured[key]: raise ValueError('Summary differs from hashed events: '+key)
if summary['active'] != manifest['active']: raise ValueError('Active count differs')
by_problem = {}
expected = {}
for episode in episodes:
    row = by_problem.setdefault(episode.problem_id, dict(eligible=0, found=0))
    row['eligible'] += 1; row['found'] += any(e['found'] for e in episode.events)
    for event in episode.events:
        if event['attempt'] == manifest['round_index']-1:
            expected[episode.problem_id, episode.source_sha256, event['attempt']] = event
if by_problem != summary['by_problem']: raise ValueError('Problem-level summary differs')
seen = set()
for judgment in judgments:
    key = judgment['id'], judgment['source_sha256'], judgment['attempt']
    if key in seen or key not in expected: raise ValueError('Judgment coverage differs')
    seen.add(key); event = expected[key]
    if any(judgment.get(k, {}) != event[k] for k in ['found', 'status', 'executions']):
        raise ValueError('Judgment differs from hashed outcome')
    if feedback_from_judgment(judgment) != event['feedback']:
        raise ValueError('Judgment differs from hashed feedback')
if seen != expected.keys(): raise ValueError('Missing latest-round judgments')
summary.update(round_manifest_sha256=sha256_file(args.round/'manifest.json'),
               judgments_sha256=sha256_file(args.round/'judgments.json'))
args.audit_output.mkdir(parents=True)
for problem in sorted({r['id'] for r in judgments}):
    write_json(args.audit_output/(problem+'.json'), [r for r in judgments if r['id'] == problem])
write_json(args.audit_output/'derivation.json', dict(source=str(args.round/'judgments.json'),
    sha256=summary['judgments_sha256'], operation='Group unchanged judgments by problem id',
    reporting_script_sha256=sha256_file(Path(__file__))))
write_json(args.output, summary)
print('Cumulative findings', summary['found'], '/', summary['eligible'])
print('Latest-round positive tasks:', sorted({r['id'] for r in judgments if r['found']}))
