"""Replay 16 historical training actions through the production problem worker."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from types import SimpleNamespace
from cexsearch.episodes import judge_prediction
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import sha256_file, sha256_text, write_json

output=Path('reports/parallel-training-judge-check-v1.json')
if output.exists():raise ValueError('Refusing to overwrite replay check')
source=Path('scripts/judge_training_groups.py');source_hash=sha256_file(source)
old=Path('outputs/rl-rewards-smoke-v1')
manifest=json.loads((old/'manifest.json').read_text())
for name,key in [('rewards.jsonl','rewards_sha256'),('judgments.json','judgments_sha256')]:
    if sha256_file(old/name)!=manifest[key]:raise ValueError('Historical reward artifact changed')
rows=list(map(json.loads,(old/'rewards.jsonl').read_text().splitlines()))[:16]
if len(rows)!=16 or len({r['id'] for r in rows})!=4:raise ValueError('Unexpected fixed replay cohort')
source_manifest=json.loads(Path('outputs/sft-human-stable-repaired-v1/manifest.json').read_text())
splits={r['id']:r for r in json.loads(Path('configs/problem-splits-v1.json').read_text())}
if any(splits[r['id']]['split']!='train' or r['split']!='train' for r in rows):raise ValueError('Replay must be training-only')
header=Path('data/dependencies/testlib/testlib.h')
if sha256_file(header)!=json.loads(Path('configs/ccplus.json').read_text())['testlib_sha256']:raise ValueError('Testlib changed')
namespace=dict(json=json,Path=Path,time=time,sha256_file=sha256_file,sha256_text=sha256_text,
    VerifiedJudge=VerifiedJudge,judge_prediction=judge_prediction,samples=rows,splits=splits,header=header,
    source_manifest=source_manifest,args=SimpleNamespace(pool=[Path('outputs/verified-pool-v1'),Path('outputs/verified-pool-rest-v1')]))
# Execute the exact production worker, not a rewritten parallel evaluator.
tree=ast.parse(source.read_text());functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='judge_problem']
if len(functions)!=1:raise ValueError('Missing production problem worker')
exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
started=time.monotonic()
with ThreadPoolExecutor(max_workers=4) as executor:
    batches=list(executor.map(namespace['judge_problem'],sorted({r['id'] for r in rows})))
new=[r for batch,_ in batches for r in batch]
keys={(r['group_id'],r['sample_index']) for r in rows}
original={ (r['group_id'],r['sample_index']):r for r in json.loads((old/'judgments.json').read_text()) if (r['group_id'],r['sample_index']) in keys}
actual={(r['group_id'],r['sample_index']):r for r in new}
if actual.keys()!=keys or original.keys()!=keys:raise ValueError('Replay coverage differs')
def semantic(value):
    if isinstance(value,dict):return {k:semantic(v) for k,v in value.items() if k not in {'seconds','judging_seconds'}}
    if isinstance(value,list):return [semantic(v) for v in value]
    return value
mismatches=[list(key) for key in sorted(keys) if semantic(actual[key])!=semantic(original[key])]
report=dict(role='parallel_training_judge_replay_check',workers=4,training_actions=16,training_problems=4,
    same_semantic_outcomes_and_execution_counts=not mismatches,mismatches=mismatches,
    elapsed_seconds=time.monotonic()-started,judge_script_sha256=source_hash,
    historical_rewards_sha256=sha256_file(old/'rewards.jsonl'),historical_judgments_sha256=sha256_file(old/'judgments.json'),
    replay_judgments=new,check_script_sha256=sha256_file(Path(__file__)),
    note='Fixed first 16 historical training actions. Compares all judgment fields except timing to the saved serial run. No held-out evaluation, speedup claim or guarantee for every possible input.')
write_json(output,report)
if mismatches:raise RuntimeError('Parallel replay differs; preserve report and investigate')
print('All 16 training judgments and execution counts match the saved serial run',flush=True)
