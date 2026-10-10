"""Conventional baselines on authentic submissions; development-only evidence.

Private/generated dataset tests are used for label verification, not supplied to
search methods. Random and boundary methods receive only their own generated inputs.
"""
import argparse
import collections
import dataclasses
import json
import random
import time
from pathlib import Path
import pyarrow.parquet as pq
from cexsearch.problems import PROBLEMS
from cexsearch.provenance import git_state,sha256_file,sha256_text,write_json
from cexsearch.sandbox import Sandbox,tokens_equal

parser=argparse.ArgumentParser()
parser.add_argument('--candidates',type=int,default=10)
parser.add_argument('--budget',type=int,default=24)
parser.add_argument('--output',default='outputs/pilot-v1')
args=parser.parse_args()
config=json.loads(Path('configs/pilot.json').read_text())
shard=Path('data/code_contests')/config['shard']
rows=pq.read_table(shard).to_pylist()
out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
metadata=dict(config=config,arguments=vars(args),git=git_state(),shard_sha256=sha256_file(shard),started_unix=time.time())
records=[];oracle_audit=[]
with (out/'events.jsonl').open('w') as log:
 def record(event):
    records.append(event);log.write(json.dumps(event)+'\n');log.flush()
 for p in PROBLEMS:
    row=rows[p.row];assert row['name']==p.name
    verified=[];excluded=collections.Counter()
    for category in ['public_tests','private_tests','generated_tests']:
        for text,expected in zip(row[category]['input'],row[category]['output']):
            try: actual=p.oracle(text)
            except ValueError: excluded['invalid_input']+=1;continue
            if not tokens_equal(actual,expected): excluded['oracle_disagreement']+=1;continue
            verified.append((text,expected))
    # Do not silently proceed through an oracle disagreement.
    if excluded['oracle_disagreement']: raise RuntimeError(f'Oracle disagreement on {p.name}')
    oracle_audit.append(dict(problem=p.name,verified_tests=len(verified),excluded=dict(excluded)))
    # Check one independently sourced accepted solution against all generated pilot inputs.
    correct=[code for lang,code in zip(row['solutions']['language'],row['solutions']['solution']) if lang==2]
    rng=random.Random(config['seed'])
    random_inputs=[p.random_input(rng) for _ in range(args.budget)]
    boundary=list(p.boundary_inputs)[:args.budget]
    # Fill shorter curated lists with the same reproducible random sequence.
    boundary += random_inputs[:max(0,args.budget-len(boundary))]
    with Sandbox() as reference:
        if reference.compile(correct[0]).status!='compiled': raise RuntimeError('Reference compilation failed')
        for text in dict.fromkeys(random_inputs+boundary+[t for t,_ in verified]):
            result=reference.run(text)
            if result.status!='ok' or not tokens_equal(result.stdout,p.oracle(text)):
                raise RuntimeError(f'Reference mismatch: {p.name}')
        record(dict(kind='reference_check',problem=p.name,source_sha256=sha256_text(correct[0]),status='passed'))
    candidates=[];seen=set()
    for lang,code in zip(row['incorrect_solutions']['language'],row['incorrect_solutions']['solution']):
        h=sha256_text(code)
        if lang==2 and h not in seen: candidates.append((h,code));seen.add(h)
    rng=random.Random(config['seed']);rng.shuffle(candidates)
    for h,code in candidates[:args.candidates]:
        with Sandbox() as sandbox:
            metadata['docker_image']=sandbox.image
            compiled=sandbox.compile(code)
            if compiled.status!='compiled':
                record(dict(kind='candidate',problem=p.name,source_sha256=h,status=compiled.status));continue
            witness=None
            for index,(text,expected) in enumerate(verified):
                res=sandbox.run(text)
                if res.status=='ok' and not tokens_equal(res.stdout,expected):
                    witness=dict(index=index,input=text,expected=expected,actual=res.stdout);break
            if witness is None:
                record(dict(kind='candidate',problem=p.name,source_sha256=h,status='no_wrong_answer_witness'));continue
            record(dict(kind='candidate',problem=p.name,source_sha256=h,status='verified_wrong_answer',witness=witness))
            for method,inputs in [('random',random_inputs),('boundary_then_random',boundary)]:
                found=False
                for attempt,text in enumerate(inputs,1):
                    expected=p.oracle(text);res=sandbox.run(text)
                    found=res.status=='ok' and not tokens_equal(res.stdout,expected)
                    record(dict(kind='trial',problem=p.name,source_sha256=h,method=method,attempt=attempt,
                        input=text,expected=expected,execution=dataclasses.asdict(res),verified_wrong_answer=found))
                    if found: break
                record(dict(kind='search',problem=p.name,source_sha256=h,method=method,found=found,attempts=attempt))
        print(p.name,h[:12],'done',flush=True)
summary={'role':'development_only','oracle_audit':oracle_audit,'candidate_statuses':dict(collections.Counter(r['status'] for r in records if r['kind']=='candidate')),'methods':{}}
for method in ['random','boundary_then_random']:
    searches=[r for r in records if r['kind']=='search' and r['method']==method]
    by_problem={p.name:[r for r in searches if r['problem']==p.name] for p in PROBLEMS}
    rates={name:sum(r['found'] for r in values)/len(values) for name,values in by_problem.items() if values}
    summary['methods'][method]={'found':sum(r['found'] for r in searches),'eligible':len(searches),'problem_success_rates':rates,
      'macro_success':sum(rates.values())/len(rates) if rates else None,'executions':sum(r['attempts'] for r in searches)}
metadata['finished_unix']=time.time()
write_json(out/'metadata.json',metadata);write_json(out/'summary.json',summary)
print(json.dumps(summary,indent=2))
