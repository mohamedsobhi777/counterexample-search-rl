"""Repeat public examples and stored witnesses to audit run-to-run eligibility.

This does not establish determinism or input validity. It rechecks existing
labels under the same sandbox, preserving every outcome and failure.
"""
import argparse
import collections
import concurrent.futures
import contextlib
import json
import subprocess
from pathlib import Path
from cexsearch.checking import check_outputs
from cexsearch.provenance import git_state, sha256_file, sha256_text, write_json
from cexsearch.sandbox import Sandbox

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--pool',type=Path,action='append',required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--public-repeats',type=int,default=5)
p.add_argument('--witness-repeats',type=int,default=3)
p.add_argument('--workers',type=int,default=2)
args=p.parse_args()
if min(args.public_repeats,args.witness_repeats,args.workers)<1:p.error('Positive budgets required')
manifest={r['id']:r for r in json.loads(Path('configs/problem-splits-v1.json').read_text())}
header_path=Path('data/dependencies/testlib/testlib.h')
image=subprocess.check_output(['docker','image','inspect','cexsearch-runner:pilot','--format','{{.Id}}'],text=True).strip()
problems={};pool_metadata=[]
for pool in args.pool:
 meta=json.loads((pool/'metadata.json').read_text());summary=json.loads((pool/'summary.json').read_text())
 if meta['split'] not in ['train','validation','test'] or summary['problems_attempted']!=len(meta['selected_ids']):
  raise ValueError('Only completed train/validation/test pools may be audited')
 if meta['docker_image']!=image or meta['testlib_sha256']!=sha256_file(header_path):
  raise ValueError('Execution environment changed')
 pool_metadata.append({'pool':str(pool),'metadata_sha256':sha256_file(pool/'metadata.json'),'summary_sha256':sha256_file(pool/'summary.json')})
 for id in meta['selected_ids']:
  report=json.loads((pool/(id+'.json')).read_text())
  if report['status']!='verified':continue
  if id in problems:raise ValueError('Overlapping problem batches')
  records=json.loads((pool/(id+'-records.json')).read_text())
  if {r['source_sha256'] for r in records}!={r['source_sha256'] for r in report['bugs']}:raise ValueError('Records and report disagree')
  for r in records:
   if r['id']!=id or r['split']!=meta['split'] or sha256_text(r['source'])!=r['source_sha256']:raise ValueError('Record provenance mismatch')
  problems[id]=records
args.output.mkdir(parents=True,exist_ok=False)
write_json(args.output/'metadata.json',{'git':git_state(),'pools':pool_metadata,'docker_image':image,
 'public_repeats':args.public_repeats,'witness_repeats':args.witness_repeats,'testlib_sha256':sha256_file(header_path)})

def audit(id):
 path=Path('data/pool')/(id+'.json')
 if sha256_file(path)!=manifest[id]['record_sha256']:raise ValueError('Problem record changed')
 problem=json.loads(path.read_text());results=[]
 with Sandbox(headers={'testlib.h':header_path.read_text()}) as checker:
  if checker.compile(problem['checker']).status!='compiled':raise RuntimeError('Checker compile failure')
  public=[x.rstrip()+'\n' for x in problem['original_public_tests']['input']]
  expected=problem['original_public_tests']['output']
  for record in problems[id]:
   result={'id':id,'source_sha256':record['source_sha256'],'split':record['split'],'source_kind':record['source_kind']}
   tests=public*args.public_repeats+[record['input']]*args.witness_repeats
   answers=expected*args.public_repeats+[record['expected']]*args.witness_repeats
   with Sandbox() as candidate:
    if candidate.compile(record['source']).status!='compiled':
     result['status']='compile_failure';results.append(result);continue
    executions=[]
    for start in range(0,len(tests),64):executions.extend(candidate.run_many(tests[start:start+64]))
   ok=[i for i,r in enumerate(executions) if r.status=='ok'];verdicts={}
   for start in range(0,len(ok),64):
    indices=ok[start:start+64]
    checked=check_outputs(checker,[tests[i] for i in indices],[executions[i].stdout for i in indices],[answers[i] for i in indices])
    verdicts.update(zip(indices,checked))
   events=[{'status':verdicts.get(i,'execution_'+r.status),'stdout':r.stdout,'returncode':r.returncode} for i,r in enumerate(executions)]
   boundary=len(public)*args.public_repeats
   public_ok=all(r['status']=='accepted' for r in events[:boundary])
   witness_ok=all(r['status']=='wrong_answer' for r in events[boundary:])
   result.update(public_all_pass=public_ok,witness_all_wrong_answer=witness_ok,
     witness_distinct_token_outputs=len({tuple(r['stdout'].split()) for r in events[boundary:]}),events=events,
     public_run_count=boundary,witness_run_count=args.witness_repeats)
   result['status']='consistent_under_repeats' if public_ok and witness_ok else 'eligibility_changed'
   if any(r['status']=='checker_failure' for r in events):result['status']='checker_failure'
   results.append(result)
 write_json(args.output/(id+'.json'),results)
 return results

all_results=[];errors={}
with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
 futures={executor.submit(audit,id):id for id in problems}
 for future in concurrent.futures.as_completed(futures):
  id=futures[future]
  try:
   results=future.result();all_results.extend(results)
   print(id,dict(collections.Counter(r['status'] for r in results)),flush=True)
  except Exception as error:
   errors[id]=str(error);print(id,'audit_error',str(error),flush=True)
summary={'role':'source_stability_audit','problems_attempted':len(problems),'programs_expected':sum(map(len,problems.values())),
 'programs_audited':len(all_results),'status_counts':dict(collections.Counter(r['status'] for r in all_results)),
 'public_repeat_failures':sum(r.get('public_all_pass') is False for r in all_results),
 'witness_repeat_failures':sum(r.get('witness_all_wrong_answer') is False for r in all_results),
 'variable_witness_outputs':sum(r.get('witness_distinct_token_outputs',0)>1 for r in all_results),
 'audit_errors':errors,'flagged':[{'id':r['id'],'source_sha256':r['source_sha256'],'status':r['status']} for r in all_results if r['status']!='consistent_under_repeats'],
 'note':'Repeated executions are an empirical stability screen, not proof of determinism. Original pool records are preserved unchanged.'}
write_json(args.output/'summary.json',summary);print(json.dumps(summary,indent=2))
