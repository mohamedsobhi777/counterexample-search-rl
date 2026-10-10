"""Require exact semantic/repeat audit coverage for a completed generator study."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import sha256_file,write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--summary',type=Path,required=True)
p.add_argument('--judged',type=Path,required=True)
p.add_argument('--audit-input',type=Path,required=True)
p.add_argument('--audits',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise ValueError('Refusing to overwrite audited report')
summary=json.loads(a.summary.read_text())
if summary['role']!='verified_trace_generator_validation_summary':raise ValueError('Wrong summary role')
if summary['judged_summary_sha256']!=sha256_file(a.judged/'summary.json'):raise ValueError('Judged summary changed')
raw=json.loads((a.judged/'summary.json').read_text())
positives={}
for id,h in raw['report_hashes'].items():
    path=a.judged/(id+'.json')
    if sha256_file(path)!=h:raise ValueError('Judgment trace changed')
    expected=[]
    for row in json.loads(path.read_text()):
        for event in row['events']:
            if event['found']:
                key=id,row['source_sha256']
                if key in positives:raise ValueError('Duplicate positive discovery')
                positives[key]=event
                expected.append(dict(event,id=id,source_sha256=key[1]))
    if json.loads((a.audit_input/(id+'.json')).read_text())!=expected:
        raise ValueError('Audit inputs differ from original positive events')
seen=set()
for path in a.audits:
    report=json.loads(path.read_text())
    if report['role']!='targeted_model_findings_audit':raise ValueError('Wrong audit role')
    for finding in report['findings']:
        key=finding['id'],finding['source_sha256']
        if key not in positives or key in seen:raise ValueError('Unexpected or repeated audit finding')
        original=positives[key];expected=finding['independent_expected_tokens']
        if finding['judged_file_sha256']!=sha256_file(a.audit_input/(key[0]+'.json')):
            raise ValueError('Audit input hash differs')
        if finding['input']!=original['input'] or expected!=original['expected'].split():
            raise ValueError('Independent input or answer differs')
        if finding['constraints_checked'] is not True or finding['repeat_wrong_answers']!=20 or len(finding['repeat_events'])!=20:
            raise ValueError('Incomplete independent/repeat check')
        if any(e['status']!='ok' or e['returncode']!=0 or e['wrong_tokens'] is not True
               or e['stdout'].split()==expected for e in finding['repeat_events']):
            raise ValueError('Unconfirmed repeat wrong answer')
        seen.add(key)
if seen!=set(positives) or len(seen)!=summary['by_budget']['32']['found']:
    raise ValueError('Incomplete positive-finding audit coverage')
report=dict(summary,role='audited_published_generator_validation',
    source_summary_sha256=sha256_file(a.summary),all_positive_findings_audited=True,
    audited_findings=len(seen),repeats_per_finding=20,
    audit_reports=[dict(path=str(path),sha256=sha256_file(path)) for path in a.audits],
    note='All positive findings have independent constraint/expected-output checks and 20 normal-exit wrong-answer repeats. This targeted audit does not prove general validator validity or program determinism. Published generator access and construction selection bias remain limitations; actual shared generation cost and per-candidate judge work are separate.')
write_json(a.output,report)
print('Exact independent audit coverage:',len(seen),'positive findings')
