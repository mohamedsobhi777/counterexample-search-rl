"""Judge a complete inference round locally and export the next conversations."""
import argparse
import collections
import json
import time
from pathlib import Path
from cexsearch.episode_io import load_round, save_round
from cexsearch.episodes import judge_prediction
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import git_state, sha256_file, sha256_text, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--round', type=Path, required=True)
p.add_argument('--results', type=Path, required=True)
p.add_argument('--pool', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args(); start_git = git_state()
episodes, metadata = load_round(args.round)
if args.output.exists(): raise ValueError('Refusing to overwrite a round')
if sha256_file(args.pool/'summary.json') != metadata['pool_summary_sha256']:
    raise ValueError('Different construction pool')
result_meta = json.loads((args.results/'metadata.json').read_text())
complete = json.loads((args.results/'complete.json').read_text())
if result_meta['role'] != 'episode_round_inference': raise ValueError('Wrong inference artifact role')
if result_meta['manifest_sha256'] != sha256_file(args.round/'manifest.json'):
    raise ValueError('Inference belongs to a different episode round')
for key in ['adapter_sha256', 'requests_sha256', 'round_index', 'seed']:
    if result_meta[key] != metadata[key]: raise ValueError('Inference metadata mismatch: '+key)
if result_meta['parameters'] != metadata['generation_config']: raise ValueError('Generation settings changed')
prediction_path = args.results/'predictions.jsonl'
if complete['predictions_sha256'] != sha256_file(prediction_path): raise ValueError('Prediction hash mismatch')
predictions = {}
for line in prediction_path.read_text().splitlines():
    prediction = json.loads(line); key = prediction['id'], prediction['source_sha256']
    if key in predictions: raise ValueError('Duplicate prediction')
    predictions[key] = prediction
active = {(e.problem_id, e.source_sha256): e for e in episodes if not e.done}
if active.keys() != predictions.keys() or len(predictions) != complete['examples']:
    raise ValueError('Round predictions must cover exactly the active candidate set')
split_manifest = {r['id']: r for r in json.loads(Path('configs/problem-splits-v1.json').read_text())}
config = json.loads(Path('configs/ccplus.json').read_text())
header = Path('data/dependencies/testlib/testlib.h')
if sha256_file(header) != config['testlib_sha256']: raise ValueError('Testlib changed')
judged = []
for problem_id in sorted({key[0] for key in active}):
    if split_manifest[problem_id]['split'] != 'validation': raise ValueError('Non-validation problem')
    problem_path = Path('data/pool')/(problem_id+'.json')
    if sha256_file(problem_path) != split_manifest[problem_id]['record_sha256']:
        raise ValueError('Problem record changed')
    problem = json.loads(problem_path.read_text())
    records = {r['source_sha256']: r for r in json.loads((args.pool/(problem_id+'-records.json')).read_text())}
    keys = sorted(k for k in active if k[0] == problem_id)
    references = records[keys[0][1]]['reference_hashes']
    if any(records[k[1]]['reference_hashes'] != references for k in keys): raise ValueError('Reference sets differ')
    with VerifiedJudge(problem, references, header.read_text()) as judge:
        for key in keys:
            record = records[key[1]]; episode = active[key]; prediction = predictions[key]
            if record['split'] != 'validation' or sha256_text(record['source']) != key[1]:
                raise ValueError('Candidate provenance mismatch')
            if prediction['request_sha256'] != episode.request()['request_sha256']:
                raise ValueError('Conversation mismatch')
            started = time.monotonic()
            outcome = judge_prediction(judge, record['source'], prediction)
            episode.record(prediction, outcome)
            judged.append(dict(outcome, id=key[0], source_sha256=key[1], attempt=prediction['attempt'],
                               judging_seconds=time.monotonic()-started))
    print(problem_id, 'judged', len(keys), flush=True)
save_round(args.output, episodes, dict(metadata, git=start_git, round_index=metadata['round_index']+1,
    parent_manifest_sha256=sha256_file(args.round/'manifest.json'),
    predictions_sha256=complete['predictions_sha256']))
write_json(args.output/'judgments.json', judged)
events = [event for episode in episodes for event in episode.events]
by_problem = {}
for episode in episodes:
    row = by_problem.setdefault(episode.problem_id, {'eligible': 0, 'found': 0})
    row['eligible'] += 1; row['found'] += any(e['found'] for e in episode.events)
summary = {'role': 'validation_episode_progress', 'rounds_completed': metadata['round_index']+1,
    'eligible': len(episodes), 'found': sum(v['found'] for v in by_problem.values()),
    'active': sum(not e.done for e in episodes), 'by_problem': by_problem,
    'generated_tokens': sum(e['generated_tokens'] for e in events),
    'prompt_tokens': sum(e['prompt_tokens'] for e in events),
    'generation_seconds': sum(e['seconds'] for e in events),
    'status_counts': dict(collections.Counter(e['status'] for e in events)),
    'executions': dict(sum((collections.Counter(e['executions']) for e in events), collections.Counter())),
    'note': 'Cumulative development evaluation, conditional on construction and stability screening. Oracle failures earn no discovery credit. Independent semantic and repeat audits remain required for positive findings.'}
write_json(args.output/'summary.json', summary)
print('Cumulative found', summary['found'], '/', summary['eligible'], '; next active', summary['active'])
