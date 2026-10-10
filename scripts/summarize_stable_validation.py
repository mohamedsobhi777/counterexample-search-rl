"""Apply the same source stability screen to a completed validation evaluation."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import sha256_file, write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--judged',type=Path,required=True)
p.add_argument('--stability',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
summary=json.loads((args.judged/'summary.json').read_text())
audit=json.loads((args.stability/'summary.json').read_text())
metadata=json.loads((args.stability/'metadata.json').read_text())
if audit['audit_errors'] or audit['programs_audited']!=audit['programs_expected']:
 raise ValueError('Stability audit is incomplete')
if summary['pool_summary_sha256'] not in {r['summary_sha256'] for r in metadata['pools']}:
 raise ValueError('Stability audit used a different pool')
def rows(root):
 result={}
 for path in root.glob('*.json'):
  value=json.loads(path.read_text())
  if not isinstance(value,list):continue
  for row in value:
   key=(row['id'],row['source_sha256'])
   if key in result:raise ValueError('Duplicate candidate')
   result[key]=row
 return result
judged=rows(args.judged);stability=rows(args.stability)
if judged.keys()!=stability.keys() or len(judged)!=summary['eligible']:
 raise ValueError('Candidate sets differ')
retained=[r for key,r in judged.items() if stability[key]['status']=='consistent_under_repeats']
by_problem={}
for row in retained:
 item=by_problem.setdefault(row['id'],{'eligible':0,'found':0})
 item['eligible']+=1;item['found']+=int(row['found'])
if not by_problem:raise ValueError('No candidates survive the stability screen')
report={'role':'validation_stability_filtered_evaluation','initial_eligible':len(judged),
 'eligible':len(retained),'excluded_by_stability':len(judged)-len(retained),
 'found':sum(r['found'] for r in retained),'by_problem':by_problem,
 'problem_mean_discovery':sum(r['found']/r['eligible'] for r in by_problem.values())/len(by_problem),
 'public_input_token_matches':sum(r['public_input_token_match'] for r in retained),
 'generated_tokens_eligible':sum(r['generated_tokens'] for r in retained),
 'generation_seconds_eligible':sum(r['generation_seconds'] for r in retained),
 'full_run_generated_tokens':summary['generated_tokens'],
 'judging_summary_sha256':sha256_file(args.judged/'summary.json'),
 'stability_summary_sha256':sha256_file(args.stability/'summary.json'),
 'note':'Apply this identical source-based screen to every model. Repeated execution does not prove determinism or input validity. This is development validation, not final-test evaluation.'}
if args.output.exists():raise ValueError('Refusing to overwrite an existing report')
write_json(args.output,report)
print('Retained',len(retained),'found',report['found'],'excluded',report['excluded_by_stability'])
