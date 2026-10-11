"""Audit 260B's omitted unique-date guarantee without changing frozen datasets."""
import json
from pathlib import Path
from cexsearch.prophecy_constraints import inspect_prophecy, exhaustive_date_counts
from cexsearch.provenance import sha256_file, write_json

output = Path('reports/prophecy-training-constraint-audit-v1.json')
if output.exists():
    raise ValueError('Refusing to overwrite the audit')
record_path = Path('data/pool/260_B.json')
raw = json.loads(record_path.read_text())
records = {}
for kind, path in [('human', Path('outputs/verified-pool-rest-v1/260_B-records.json')),
                   ('mutation', Path('outputs/verified-mutations-rest-v1/260_B-records.json'))]:
    rows = []
    for item in json.loads(path.read_text()):
        result = inspect_prophecy(item['input'])
        if result['counts'] != exhaustive_date_counts(item['input']):
            raise ValueError('Independent date counters disagree')
        rows.append(dict(source_sha256=item['source_sha256'], input=item['input'], **result))
    records[kind] = dict(path=str(path), sha256=sha256_file(path), records=rows,
        invalid_records=sum(not r['valid'] for r in rows))
exports = []
paths = sorted(Path('outputs').glob('sft-*/train.jsonl'))
paths += sorted(Path('../human-bug-transfer/outputs/source-equal-examples-v1').glob('*/train.jsonl'))
paths += sorted(Path('../human-bug-transfer/outputs/source-token-caps-v1').glob('*/train.jsonl'))
for path in paths:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    relevant = [row for row in rows if row['id'] == '260_B']
    invalid = []
    for row in relevant:
        text = json.loads(row['messages'][-1]['content'])['input']
        result = inspect_prophecy(text)
        if result['reason'] != 'lexical_or_length_constraint' and result['counts'] != exhaustive_date_counts(text):
            raise ValueError('Independent export date counters disagree')
        if not result['valid']:
            invalid.append(dict(source_sha256=row['source_sha256'], reason=result['reason']))
    exports.append(dict(path=str(path), sha256=sha256_file(path), total_rows=len(rows),
        prophecy_rows=len(relevant), invalid_occurrences=len(invalid),
        invalid_sources=sorted({r['source_sha256'] for r in invalid})))
rollouts = []
for path in [Path('outputs/online-rloo-development-v1')/f'round-{index:03d}/rewards/rewards.jsonl' for index in [0,1]]:
    for row in map(json.loads, path.read_text().splitlines()):
        if row['id'] != '260_B':
            continue
        try:
            text = json.loads(row['response'])['input']
        except (ValueError, KeyError, TypeError):
            continue
        result = inspect_prophecy(text)
        if result['reason'] != 'lexical_or_length_constraint' and result['counts'] != exhaustive_date_counts(text):
            raise ValueError('Independent rollout date counters disagree')
        rollouts.append(dict(rewards_path=str(path), rewards_sha256=sha256_file(path),
            group_id=row['group_id'], sample_index=row['sample_index'],
            input=text, reward=row['reward'], group_eligible_for_update=row['group_eligible_for_update'], **result))
gpu_audit_path = Path('outputs/sft-human-repaired-v1/result/token-audit.json')
invalid_sources = {r['source_sha256'] for r in records['human']['records'] if not r['valid']}
gpu_inclusion = [row for row in json.loads(gpu_audit_path.read_text()) if row['source_sha256'] in invalid_sources]
write_json(output, dict(role='training_semantic_constraint_audit', problem='260_B',
    official_statement='https://codeforces.com/problemset/problem/260/B',
    problem_record_sha256=sha256_file(record_path),
    omitted_constraint='At least one valid date, and exactly one date with maximal occurrence count.',
    supplied_validator_source=raw['validator'], records=records, exports=exports, online_actions=rollouts,
    original_sft_gpu_token_audit=dict(path=str(gpu_audit_path), sha256=sha256_file(gpu_audit_path), affected_rows=gpu_inclusion),
    helper_sha256=sha256_file(Path('src/cexsearch/prophecy_constraints.py')),
    script_sha256=sha256_file(Path(__file__)),
    limitation='This audit covers 260B only. Agreement between references and repeat stability did not establish input conformance. Existing training conditions are development diagnostics pending corrected data and broader semantic audits. Validation findings retain their separate independent audits.'))
print(dict(invalid_human_records=records['human']['invalid_records'],
           invalid_mutation_records=records['mutation']['invalid_records'],
           affected_exports=sum(x['invalid_occurrences'] > 0 for x in exports),
           invalid_online_actions=sum(not x['valid'] for x in rollouts)))
