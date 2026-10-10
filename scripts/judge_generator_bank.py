"""Judge frozen conventional proposals with the same fixed judge as model actions."""
import argparse
import collections
import concurrent.futures
import json
import subprocess
import time
from pathlib import Path
from cexsearch.episodes import INFRASTRUCTURE
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import git_state,sha256_file,sha256_text,write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--bank',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--pool',type=Path,default=Path('outputs/verified-validation-v2'))
p.add_argument('--initial-round',type=Path,default=Path('outputs/episodes-base-feedback-v1/round-000'))
p.add_argument('--workers',type=int,default=3)
a=p.parse_args()
if not 1<=a.workers<=3 or a.output.exists():raise ValueError('Invalid workers or existing output')
m=json.loads(a.manifest.read_text());complete=json.loads((a.bank/'complete.json').read_text())
assert m['role']=='frozen_published_generator_validation'
assert complete['manifest_sha256']==sha256_file(a.manifest)
assert set(complete['report_hashes'])==set(m['problems']) and complete['problems']==len(m['problems'])
assert sha256_file(a.initial_round/'manifest.json')==m['initial_manifest_sha256']
initial=json.loads((a.initial_round/'manifest.json').read_text())
assert sha256_file(a.pool/'summary.json')==initial['pool_summary_sha256']
assert sha256_file(Path('configs/problem-splits-v1.json'))==m['split_manifest_sha256']
splits={r['id']:r for r in json.loads(Path('configs/problem-splits-v1.json').read_text())}
header=Path('data/dependencies/testlib/testlib.h');assert sha256_file(header)==m['testlib_sha256']
image=subprocess.check_output(['docker','image','inspect','cexsearch-runner:pilot','--format','{{.Id}}'],text=True).strip()
assert image==m['image']
bank={}
for id,entry in m['problems'].items():
    assert splits[id]['split']=='validation'
    assert sha256_file(Path('data/pool')/(id+'.json'))==entry['record_sha256']
    path=a.bank/(id+'.json');assert sha256_file(path)==complete['report_hashes'][id]
    data=json.loads(path.read_text());assert data['id']==id and data['compilation']['status']=='compiled'
    assert len(data['proposals'])==max(m['budgets'])
    for actual,frozen in zip(data['proposals'],entry['proposals']):
        assert all(actual[k]==v for k,v in frozen.items())
        e=actual['execution'];assert sha256_text(e['stdout'])==actual['output_sha256']
        assert actual['usable']==(e['status']=='ok' and len(e['stdout'].encode())<=m['max_input_bytes'])
    bank[id]=data
keys=[(r['id'],r['source_sha256']) for r in m['candidates']]
assert len(keys)==len(set(keys))==112
# Check every candidate identity before executing any program.
records={}
for id in m['problems']:
    pool={r['source_sha256']:r for r in json.loads((a.pool/(id+'-records.json')).read_text())}
    for key in (k for k in keys if k[0]==id):
        record=pool[key[1]]
        assert record['split']=='validation' and sha256_text(record['source'])==key[1]
        records[key]=record
    assert len({tuple(records[k]['reference_hashes']) for k in keys if k[0]==id})==1

a.output.mkdir(parents=True)
write_json(a.output/'metadata.json',dict(role='published_generator_validation_judging',git=git_state(),
    manifest_sha256=sha256_file(a.manifest),bank_complete_sha256=sha256_file(a.bank/'complete.json'),
    runner_sha256=sha256_file(Path(__file__)),judge_sha256=sha256_file(Path('src/cexsearch/judge.py')),
    pool_summary_sha256=sha256_file(a.pool/'summary.json'),image=image))


def judge_problem(id):
    problem=json.loads((Path('data/pool')/(id+'.json')).read_text())
    task_keys=sorted(k for k in keys if k[0]==id);rows=[]
    with VerifiedJudge(problem,records[task_keys[0]]['reference_hashes'],header.read_text()) as judge:
        for key in task_keys:
            events=[]
            for proposal in bank[id]['proposals']:
                started=time.monotonic()
                if proposal['usable']:
                    outcome=judge.evaluate(records[key]['source'],proposal['execution']['stdout'])
                else:
                    outcome=dict(found=False,status='generator_'+proposal['execution']['status'],executions={})
                events.append(dict(outcome,slot=proposal['slot'],generator_seconds=proposal['execution']['seconds'],
                                   judging_seconds=time.monotonic()-started))
                if outcome['found'] or outcome['status'] in INFRASTRUCTURE:break
            rows.append(dict(id=id,source_sha256=key[1],events=events))
            # Preserve completed candidates if an unrelated later task fails.
            write_json(a.output/(id+'.json'),rows)
            print(id,len(rows),'/',len(task_keys),'found',any(e['found'] for e in events),flush=True)
    return rows

with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as executor:
    futures=[executor.submit(judge_problem,id) for id in m['problems']]
    results=[r for f in concurrent.futures.as_completed(futures) for r in f.result()]
assert {(r['id'],r['source_sha256']) for r in results}==set(keys)
by_budget={}
for budget in m['budgets']:
    by_problem={};counts=collections.Counter();executions=collections.Counter()
    for row in results:
        events=row['events'][:budget]
        group=by_problem.setdefault(row['id'],dict(eligible=0,found=0))
        group['eligible']+=1;group['found']+=any(e['found'] for e in events)
        counts.update(e['status'] for e in events)
        for event in events:executions.update(event['executions'])
    by_budget[str(budget)]=dict(eligible=len(results),found=sum(r['found'] for r in by_problem.values()),
        by_problem=by_problem,status_counts=dict(counts),executions=dict(executions))
write_json(a.output/'summary.json',dict(role='published_generator_validation',by_budget=by_budget,
    manifest_sha256=sha256_file(a.manifest),report_hashes={id:sha256_file(a.output/(id+'.json')) for id in m['problems']},
    note='Development outcomes only; independent positive-finding audits required. All proposal failures consume budget. Generator work is shared across candidates and reported separately from judge executions.'))
print('Conventional judging complete; positive-finding audits remain required.')
