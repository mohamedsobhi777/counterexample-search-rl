"""Assign fixed execution rewards to complete training-only policy samples."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from transformers import AutoTokenizer
from cexsearch.episodes import judge_prediction
from cexsearch.semantic_judge import SemanticVerifiedJudge
from cexsearch.policy_rewards import validate_samples, assign_group_rewards
from cexsearch.provenance import git_state, sha256_file, sha256_text, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--rollouts', type=Path, required=True)
p.add_argument('--samples', type=Path, required=True)
p.add_argument('--construction-export', type=Path, required=True)
p.add_argument('--semantic-protocol', type=Path, required=True)
p.add_argument('--source-export', type=Path, required=True)
p.add_argument('--pool', type=Path, action='append', required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--workers', type=int, default=1, help='Independent problem workers; each sandbox retains its existing limits')
args = p.parse_args(); start_git = git_state()
if not 1 <= args.workers <= 4: raise ValueError('Use one to four independent problem workers')
judge_script_sha256 = sha256_file(Path(__file__))
if args.output.exists(): raise ValueError('Refusing to overwrite a reward batch')
if (args.samples/'invalidated.json').exists(): raise ValueError('Invalidated samples cannot receive training rewards')
manifest = json.loads((args.rollouts/'manifest.json').read_text())
metadata = json.loads((args.samples/'metadata.json').read_text())
complete = json.loads((args.samples/'complete.json').read_text())
source_manifest = json.loads((args.source_export/'manifest.json').read_text())
protocol = json.loads(args.semantic_protocol.read_text())
if protocol['role'] != 'corrected_training_reward_protocol':
    raise ValueError('Wrong semantic reward protocol')
for name, digest in protocol['files_sha256'].items():
    if sha256_file(Path(name)) != digest:
        raise ValueError('Semantic reward implementation/evidence changed: '+name)
if sha256_file(args.source_export/'manifest.json') not in protocol['allowed_source_manifest_sha256']:
    raise ValueError('Source export not frozen in corrected reward protocol')
if source_manifest.get('data_review_complete') is not True:
    raise ValueError('Source export has not passed corrected data gates')
construction_manifest = json.loads((args.construction_export/'manifest.json').read_text())
if sha256_file(args.construction_export/'manifest.json') != source_manifest['original_export_manifest_sha256']:
    raise ValueError('Construction parent changed')
coverage = json.loads(Path(protocol['review_coverage_path']).read_text())
reviewed_ids = {r['id'] for r in coverage['tasks']}
if len(reviewed_ids) != 75 or coverage['remaining'] != 0:
    raise ValueError('Incomplete semantic review coverage')
config = manifest['config']
if manifest['role'] != 'training_policy_rollout_export' or metadata['role'] != 'training_policy_rollout_samples':
    raise ValueError('Training-only artifacts required')
if metadata.get('use_model_defaults') is not False:
    raise ValueError('Sampling must explicitly disable model-default distribution overrides')
if metadata['manifest_sha256'] != sha256_file(args.rollouts/'manifest.json') or metadata['config'] != config:
    raise ValueError('Samples belong to a different policy rollout export')
if manifest['requests_sha256'] != sha256_file(args.rollouts/'requests.json') or metadata['requests_sha256'] != manifest['requests_sha256']:
    raise ValueError('Policy requests changed')
if complete['samples_sha256'] != sha256_file(args.samples/'samples.jsonl'):
    raise ValueError('Policy samples changed')
if sha256_file(args.source_export/'manifest.json') != manifest['source_manifest_sha256']:
    raise ValueError('Different source export')
if source_manifest['role'] != 'supervised_training_export': raise ValueError('Wrong source export role')
if sha256_file(args.source_export/'train.jsonl') != manifest['dataset_sha256']:
    raise ValueError('Training data changed')
effective = metadata['effective_generation_config']
for key, expected in dict(temperature=1., top_p=1., top_k=0, repetition_penalty=1., do_sample=True,
                          max_new_tokens=config['max_new_tokens']).items():
    if effective[key] != expected: raise ValueError('Effective sampling configuration mismatch: '+key)
requests = json.loads((args.rollouts/'requests.json').read_text())
samples = [json.loads(line) for line in (args.samples/'samples.jsonl').read_text().splitlines()]
sampled = validate_samples(requests, samples, config)
if len(samples) != complete['requests'] or len(samples) != manifest['requests']:
    raise ValueError('Incomplete rollout batch')
if len({r['group_id'] for r in samples}) != complete['groups'] or complete['groups'] != manifest['groups']:
    raise ValueError('Group count differs')
source_rows = {(r['id'], r['source_sha256']): r for r in
               map(json.loads, (args.source_export/'train.jsonl').read_text().splitlines())}
split_path = Path('configs/problem-splits-v1.json')
if sha256_file(split_path) != manifest['split_manifest_sha256']:
    raise ValueError('Partition manifest changed')
splits = {r['id']: r for r in json.loads(split_path.read_text())}
tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'], token=False)
eos = effective['eos_token_id']; eos = eos if isinstance(eos, list) else [eos]
for request in requests:
    payload = {k: v for k, v in request.items() if k != 'request_sha256'}
    if sha256_text(json.dumps(payload, sort_keys=True)) != request['request_sha256']:
        raise ValueError('Request content hash mismatch')
    source = source_rows[request['id'], request['source_sha256']]
    if source['split'] != 'train' or splits[request['id']]['split'] != 'train':
        raise ValueError('Held-out source in training reward batch')
    if request['messages'] != [source['messages'][0]] or request['messages'][0]['role'] != 'user':
        raise ValueError('Policy prompt differs from source export or includes target')
    row = sampled[request['group_id'], request['sample_index']]
    prompt = tokenizer.apply_chat_template(request['messages'], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    if tokenizer(prompt)['input_ids'] != row['prompt_ids']:
        raise ValueError('Prompt token IDs differ from requested conversation')
    if tokenizer.decode(row['completion_ids'], skip_special_tokens=True) != row['response']:
        raise ValueError('Completion token IDs differ from the judged response')
    if row['status'] == 'generated' and row['generated_tokens'] < config['max_new_tokens'] and row['completion_ids'][-1] not in eos:
        raise ValueError('Short completion did not terminate with EOS')
header = Path('data/dependencies/testlib/testlib.h')
if sha256_file(header) != json.loads(Path('configs/ccplus.json').read_text())['testlib_sha256']:
    raise ValueError('Testlib changed')
def judge_problem(problem_id):
    judgments = []; input_hashes = {}
    raw = Path('data/pool')/(problem_id+'.json')
    if sha256_file(raw) != splits[problem_id]['record_sha256']: raise ValueError('Problem record changed')
    records = {}
    for pool in args.pool:
        path = pool/(problem_id+'-records.json')
        if not path.exists(): continue
        digest = sha256_file(path)
        if construction_manifest['input_files_sha256'].get(str(path)) != digest:
            raise ValueError('Construction records differ from source export')
        input_hashes[str(path)] = digest
        for row in json.loads(path.read_text()):
            if row['source_sha256'] in records: raise ValueError('Duplicate construction source')
            records[row['source_sha256']] = row
    group_samples = [r for r in samples if r['id'] == problem_id]
    references = records[group_samples[0]['source_sha256']]['reference_hashes']
    if any(records[r['source_sha256']]['reference_hashes'] != references for r in group_samples):
        raise ValueError('Reference sets differ within a task')
    with SemanticVerifiedJudge(json.loads(raw.read_text()), references, header.read_text(), reviewed_problem_ids=reviewed_ids) as judge:
        for sample in group_samples:
            record = records[sample['source_sha256']]
            if record['split'] != 'train' or sha256_text(record['source']) != sample['source_sha256']:
                raise ValueError('Training candidate provenance mismatch')
            started = time.monotonic()
            outcome = judge_prediction(judge, record['source'], sample)
            judgments.append(dict(outcome, id=problem_id, source_sha256=sample['source_sha256'],
                group_id=sample['group_id'], sample_index=sample['sample_index'],
                judging_seconds=time.monotonic()-started))
    print(problem_id, 'judged', len(group_samples), flush=True)
    return judgments, input_hashes

problem_ids = sorted({r['id'] for r in samples})
judge_started = time.monotonic()
with ThreadPoolExecutor(max_workers=args.workers) as executor:
    # map preserves sorted problem order even when workers finish out of order.
    batches = list(executor.map(judge_problem, problem_ids))
judge_wall_seconds = time.monotonic()-judge_started
judgments = [row for batch, _ in batches for row in batch]
input_hashes = {}
for _, hashes in batches:
    for name, value in hashes.items():
        if name in input_hashes and input_hashes[name] != value:
            raise ValueError('Construction input changed between problem workers')
        input_hashes[name] = value
labeled, groups = assign_group_rewards(samples, judgments)
args.output.mkdir(parents=True)
with (args.output/'rewards.jsonl').open('x') as stream:
    for row in labeled: stream.write(json.dumps(row)+'\n')
write_json(args.output/'groups.json', groups)
write_json(args.output/'judgments.json', judgments)
summary = {'role': 'training_policy_rewards', 'samples': len(samples), 'groups': len(groups),
    'execution_workers': args.workers, 'judge_wall_seconds': judge_wall_seconds,
    'group_categories': dict(Counter(g['category'] for g in groups)),
    'status_counts': dict(Counter(j['status'] for j in judgments)),
    'verified_wrong_answers': sum(j['found'] for j in judgments),
    'eligible_samples': sum(r['group_eligible_for_update'] for r in labeled),
    'generated_tokens': sum(r['generated_tokens'] for r in samples),
    'prompt_tokens': sum(r['prompt_tokens'] for r in samples),
    'generation_seconds': sum(r['seconds'] for r in samples),
    'judging_seconds': sum(j['judging_seconds'] for j in judgments),
    'executions': dict(sum((Counter(j['executions']) for j in judgments), Counter())),
    'note': 'Training-only reward batch, not a validation result or optimizer run. Full groups with reference/infrastructure failures are excluded. Constant-reward groups are retained and reported. Reviewed semantic supplements run before execution. Positive findings still require independent semantic audits. Per-action judging seconds overlap when problem workers exceed one; judge_wall_seconds reports elapsed local judging.'}
write_json(args.output/'summary.json', summary)
write_json(args.output/'manifest.json', {'role': 'training_policy_reward_batch', 'git': start_git,
    'execution_workers': args.workers, 'judge_script_sha256': judge_script_sha256,
    'semantic_protocol_sha256': sha256_file(args.semantic_protocol),
    'semantic_files_sha256': protocol['files_sha256'],
    'construction_export_manifest_sha256': sha256_file(args.construction_export/'manifest.json'),
    'rollout_manifest_sha256': sha256_file(args.rollouts/'manifest.json'),
    'samples_metadata_sha256': sha256_file(args.samples/'metadata.json'),
    'samples_sha256': complete['samples_sha256'], 'config': config, 'input_records_sha256': input_hashes,
    'rewards_sha256': sha256_file(args.output/'rewards.jsonl'), 'groups_sha256': sha256_file(args.output/'groups.json'),
    'judgments_sha256': sha256_file(args.output/'judgments.json'), 'summary_sha256': sha256_file(args.output/'summary.json')})
write_json(args.output/'complete.json', {'manifest_sha256': sha256_file(args.output/'manifest.json')})
print(summary['group_categories'], 'verified wrong answers', summary['verified_wrong_answers'])
