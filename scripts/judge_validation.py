"""Independently judge one prediction per verified validation candidate."""
import argparse
import collections
import json
import time
from pathlib import Path
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import git_state, sha256_file, sha256_text, write_json
from cexsearch.response import parse_input
from cexsearch.training_data import counterexample_prompt
from cexsearch.statements import repair_statement

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--pool', type=Path, required=True)
p.add_argument('--predictions', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--inference-manifest', type=Path)
p.add_argument('--statement-repairs', type=Path)
args = p.parse_args()
start_git = git_state()
prompt_variant = 'original'
repairs = json.loads(args.statement_repairs.read_text()) if args.statement_repairs else None
expected_repair_hash = None
if args.inference_manifest:
    inference_manifest = json.loads(args.inference_manifest.read_text())
    if inference_manifest['pool_summary_sha256'] != sha256_file(args.pool/'summary.json'):
        raise ValueError('Inference pool mismatch')
    prompt_variant = inference_manifest['config'].get('prompt_variant', 'original')
    expected_repair_hash = inference_manifest['config'].get('statement_repairs_sha256')
if expected_repair_hash != (sha256_file(args.statement_repairs) if args.statement_repairs else None):
    raise ValueError('Statement repair provenance differs from inference')
summary = json.loads((args.pool/'summary.json').read_text())
metadata = json.loads((args.pool/'metadata.json').read_text())
if summary['role'] != 'validation_pool_construction' or metadata['split'] != 'validation':
    raise ValueError('Only completed validation pools are supported')
manifest = {r['id']: r for r in json.loads(Path('configs/problem-splits-v1.json').read_text())}
config = json.loads(Path('configs/ccplus.json').read_text())
header_path = Path('data/dependencies/testlib/testlib.h')
if sha256_file(header_path) != config['testlib_sha256']:
    raise ValueError('Testlib hash mismatch')
records = {}
for path in args.pool.glob('*-records.json'):
    for r in json.loads(path.read_text()):
        if r['split'] != 'validation' or manifest[r['id']]['split'] != 'validation':
            raise ValueError('Partition mismatch')
        if sha256_text(r['source']) != r['source_sha256']:
            raise ValueError('Source hash mismatch')
        key = (r['id'], r['source_sha256'])
        if key in records:
            raise ValueError('Duplicate record')
        records[key] = r
predictions = {}
for line in args.predictions.read_text().splitlines():
    r = json.loads(line); key = (r['id'], r['source_sha256'])
    if key in predictions:
        raise ValueError('Duplicate prediction')
    predictions[key] = r
if set(records) != set(predictions) or len(records) != summary['retained_bugs']:
    raise ValueError('Predictions must cover the exact complete candidate set')
args.output.mkdir(parents=True, exist_ok=False)
results = []
for problem_id in sorted({key[0] for key in records}):
    keys = sorted(key for key in records if key[0] == problem_id)
    problem_path = Path('data/pool')/(problem_id+'.json')
    if sha256_file(problem_path) != manifest[problem_id]['record_sha256']:
        raise ValueError('Problem data changed')
    problem = json.loads(problem_path.read_text())
    hashes = records[keys[0]]['reference_hashes']
    if any(records[key]['reference_hashes'] != hashes for key in keys):
        raise ValueError('Reference set changed within a problem')
    with VerifiedJudge(problem, hashes, header_path.read_text()) as judge:
        for key in keys:
            prediction = predictions[key]
            record = records[key]
            statement = repair_statement(problem_id, record['statement'], repairs)
            if prediction['prompt_sha256'] != sha256_text(counterexample_prompt(statement, record['source'], prompt_variant)):
                raise ValueError('Inference prompt mismatch')
            start = time.monotonic()
            if prediction.get('status') == 'context_limit':
                judged = {'found': False, 'status': 'context_limit', 'executions': {}}
                test = None
            else:
                test, status = parse_input(prediction['response'])
                judged = ({'found': False, 'status': status, 'executions': {}} if test is None
                          else judge.evaluate(record['source'], test))
            judged['public_input_token_match'] = test is not None and any(
                test.split() == public.split() for public in problem['original_public_tests']['input'])
            judged.update(id=key[0], source_sha256=key[1], judging_seconds=time.monotonic()-start,
                          prompt_tokens=prediction['prompt_tokens'], generated_tokens=prediction['generated_tokens'],
                          generation_seconds=prediction['seconds'])
            results.append(judged)
    write_json(args.output/(problem_id+'.json'), [r for r in results if r['id'] == problem_id])
    print(problem_id, sum(r['found'] for r in results if r['id'] == problem_id), '/', len(keys), flush=True)
by_problem = {}
for problem_id in sorted({r['id'] for r in results}):
    subset = [r for r in results if r['id'] == problem_id]
    by_problem[problem_id] = {'eligible': len(subset), 'found': sum(r['found'] for r in subset)}
report = {'role': 'validation_model_evaluation', 'git': start_git, 'end_git': git_state(),
    'prompt_variant': prompt_variant,
    'statement_repairs_sha256': expected_repair_hash,
    'predictions_sha256': sha256_file(args.predictions), 'pool_summary_sha256': sha256_file(args.pool/'summary.json'),
    'eligible': len(results), 'found': sum(r['found'] for r in results), 'by_problem': by_problem,
    'status_counts': dict(collections.Counter(r['status'] for r in results)),
    'generated_tokens': sum(r['generated_tokens'] for r in results),
    'generation_seconds': sum(r['generation_seconds'] for r in results),
    'public_input_token_matches': sum(r['public_input_token_match'] for r in results),
    'final_whitespace_normalized': sum(r.get('final_whitespace_normalized', False) for r in results),
    'input_normalization': 'Strip final whitespace and append one newline, matching pool construction; preserve all internal formatting.',
    'executions': dict(sum((collections.Counter(r['executions']) for r in results), collections.Counter())),
    'problem_mean_discovery': sum(r['found']/r['eligible'] for r in by_problem.values())/len(by_problem),
    'denominator_policy': 'All eligible programs remain in the denominator; infrastructure or unresolved reference failures get no success credit and are separately counted. This is a conservative discovery estimate, not proof of correctness.',
    'note': 'One-attempt validation result; no final-test estimate.'}
write_json(args.output/'summary.json', report)
print(json.dumps(report, indent=2))
