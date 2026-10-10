"""Recompute conventional discovery, slot costs and audit inputs from hashed traces."""
import argparse
import collections
import json
from pathlib import Path
from cexsearch.episodes import INFRASTRUCTURE
from cexsearch.provenance import sha256_file,write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--bank',type=Path,required=True)
p.add_argument('--judged',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--audit-output',type=Path,required=True)
a=p.parse_args()
if a.output.exists() or a.audit_output.exists():raise ValueError('Refusing to overwrite report or audit inputs')
m=json.loads(a.manifest.read_text());summary=json.loads((a.judged/'summary.json').read_text())
meta=json.loads((a.judged/'metadata.json').read_text());complete=json.loads((a.bank/'complete.json').read_text())
assert summary['role']=='published_generator_validation'
assert summary['manifest_sha256']==meta['manifest_sha256']==complete['manifest_sha256']==sha256_file(a.manifest)
assert meta['bank_complete_sha256']==sha256_file(a.bank/'complete.json')
assert set(summary['report_hashes'])==set(complete['report_hashes'])==set(m['problems'])
keys={(r['id'],r['source_sha256']) for r in m['candidates']}
assert len(keys)==len(m['candidates'])==112
rows=[];inputs={};seen=set();audit={}
for id in sorted(m['problems']):
    bank_path=a.bank/(id+'.json');path=a.judged/(id+'.json')
    assert sha256_file(path)==summary['report_hashes'][id]
    assert sha256_file(bank_path)==complete['report_hashes'][id]
    proposals=json.loads(bank_path.read_text())['proposals'];inputs[id]=proposals
    assert len(proposals)==max(m['budgets'])
    audit[id]=[]
    for row in json.loads(path.read_text()):
        key=row['id'],row['source_sha256'];assert key in keys and key not in seen and key[0]==id
        seen.add(key);events=row['events'];assert 0<len(events)<=max(m['budgets'])
        for index,event in enumerate(events):
            proposal=proposals[index]
            assert event['slot']==index and event['generator_seconds']==proposal['execution']['seconds']
            assert event['judging_seconds']>=0
            assert event['found']==(event['status']=='wrong_answer')
            if not proposal['usable']:
                assert event['status']=='generator_'+proposal['execution']['status'] and event['executions']=={}
            if event['found']:
                assert event['candidate']['status']=='ok' and event['candidate']['returncode']==0
                assert event['input']==proposal['execution']['stdout'].rstrip()+'\n'
                assert event['candidate']['stdout'].split()!=event['expected'].split()
                audit[id].append(dict(event,id=id,source_sha256=key[1]))
            terminal=event['found'] or event['status'] in INFRASTRUCTURE
            assert not terminal or index==len(events)-1
        assert len(events)==max(m['budgets']) or terminal
        rows.append(row)
assert seen==keys
by_budget={}
for budget in m['budgets']:
    by_problem={};statuses=collections.Counter();executions=collections.Counter()
    seconds=slots=logical_generator_seconds=0
    for row in rows:
        events=row['events'][:budget]
        group=by_problem.setdefault(row['id'],dict(eligible=0,found=0))
        group['eligible']+=1;group['found']+=any(e['found'] for e in events)
        slots+=len(events);seconds+=sum(e['judging_seconds'] for e in events)
        logical_generator_seconds+=sum(e['generator_seconds'] for e in events)
        statuses.update(e['status'] for e in events)
        for event in events:executions.update(event['executions'])
    base=dict(eligible=len(rows),found=sum(v['found'] for v in by_problem.values()),
        by_problem=by_problem,status_counts=dict(statuses),executions=dict(executions))
    assert base==summary['by_budget'][str(budget)]
    by_budget[str(budget)]=dict(base,proposal_slots=slots,judging_wall_seconds=seconds,
        hypothetical_unshared_generator_seconds=logical_generator_seconds,
        shared_bank_prefix_generator_seconds=sum(p['execution']['seconds'] for ps in inputs.values() for p in ps[:budget]))
a.audit_output.mkdir(parents=True)
for id,findings in audit.items():write_json(a.audit_output/(id+'.json'),findings)
write_json(a.audit_output/'derivation.json',dict(judged_summary_sha256=sha256_file(a.judged/'summary.json'),
    manifest_sha256=sha256_file(a.manifest),positive_findings=sum(map(len,audit.values()))))
write_json(a.output,dict(role='verified_trace_generator_validation_summary',by_budget=by_budget,
    manifest_sha256=sha256_file(a.manifest),judged_summary_sha256=sha256_file(a.judged/'summary.json'),
    actual_full_bank_generator_seconds=sum(p['execution']['seconds'] for ps in inputs.values() for p in ps),
    note='Trace integrity and arithmetic only; independent semantic/repeat audits remain required. Generator access is privileged. Actual full-bank generation was performed once per problem; hypothetical unshared costs are not measured additional work. Judging wall times overlap across local workers and cannot be summed as total experiment elapsed time.'))
print({budget:r['found'] for budget,r in by_budget.items()})
