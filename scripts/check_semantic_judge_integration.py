"""Exercise corrected semantic rejection and valid discovery in real sandboxes."""
import json
from pathlib import Path
from cexsearch.semantic_judge import SemanticVerifiedJudge
from cexsearch.provenance import sha256_file, write_json

out=Path('reports/semantic-judge-integration-v2.json')
if out.exists():raise ValueError('Refusing to overwrite evidence')
coverage_path=Path('reports/training-semantic-review-coverage-v1.json')
ids=[r['id'] for r in json.loads(coverage_path.read_text())['tasks']]
problem_path=Path('data/pool/260_B.json')
records_path=Path('outputs/verified-pool-rest-v1/260_B-records.json')
repair_path=Path('reports/prophecy-witness-repair-audited-v1.json')
repair=json.loads(repair_path.read_text())
record=next(r for r in json.loads(records_path.read_text()) if r['source_sha256']==repair['source_sha256'])
with SemanticVerifiedJudge(json.loads(problem_path.read_text()),record['reference_hashes'],Path('data/dependencies/testlib/testlib.h').read_text(),reviewed_problem_ids=ids) as judge:
    rejected=judge.evaluate(record['source'],record['input'])
    accepted=judge.evaluate(record['source'],repair['replacement_input'])
assert rejected['status']=='invalid_input' and not rejected['found']
assert all(v==0 for v in rejected['executions'].values())
assert accepted['status']=='wrong_answer' and accepted['found'] and accepted['candidate']['returncode']==0
assert accepted['expected'].split()==repair['independent_expected_tokens']
write_json(out,dict(role='corrected_semantic_judge_integration',problem='260_B',source_sha256=record['source_sha256'],invalid_historical_witness=rejected,valid_replacement=accepted,evidence_sha256={str(p):sha256_file(p) for p in [coverage_path,problem_path,records_path,repair_path,Path('src/cexsearch/judge.py'),Path('src/cexsearch/semantic_judge.py'),Path('src/cexsearch/semantic_guards.py'),Path(__file__)]},note='Actual container integration: invalid input rejected before execution; valid repaired input still discovers the same bug. Historical judge unchanged. New reward runner/protocol binding remains required.'))
print('Invalid historical witness rejected; valid repair remains verified wrong answer')
