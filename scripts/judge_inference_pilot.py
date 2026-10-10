"""Judge remote model suggestions locally using the independently verified pilot."""
import argparse,dataclasses,json
from pathlib import Path
from cexsearch.problems import PROBLEMS
from cexsearch.provenance import git_state,sha256_file,write_json
from cexsearch.sandbox import Sandbox,tokens_equal

parser=argparse.ArgumentParser()
parser.add_argument('--predictions',type=Path,default=Path('outputs/model-pilot/inference-results.jsonl'))
parser.add_argument('--pilot',type=Path,default=Path('outputs/pilot-v1'))
args=parser.parse_args()
items={r['source_sha256']:r for r in json.loads(Path('data/inference-pilot.json').read_text())}
events=[json.loads(line) for line in (args.pilot/'events.jsonl').read_text().splitlines()]
eligible={r['source_sha256'] for r in events if r['kind']=='candidate' and r['status']=='verified_wrong_answer'}
problems={p.name:p for p in PROBLEMS}
results=[]
for line in args.predictions.read_text().splitlines():
 prediction=json.loads(line);h=prediction['source_sha256']
 if h not in eligible:continue
 item=items[h];assert item['problem']==prediction['problem']
 result={'problem':item['problem'],'source_sha256':h,'found':False,
   'generated_tokens':prediction['generated_tokens'],'prompt_tokens':prediction['prompt_tokens'],'generation_seconds':prediction['seconds']}
 # Strict JSON decoding, with only a single enclosing Markdown code fence removed.
 text=prediction['response'].strip()
 if text.startswith('```') and text.endswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
 try:
  decoded=json.loads(text)
  if not isinstance(decoded,dict) or set(decoded)!={'input'} or not isinstance(decoded['input'],str):raise ValueError('schema')
  test=decoded['input']
 except (ValueError,IndexError):result['status']='invalid_format';results.append(result);continue
 try:expected=problems[item['problem']].oracle(test)
 except ValueError:result['status']='invalid_input';results.append(result);continue
 with Sandbox() as sandbox:
  if sandbox.compile(item['source']).status!='compiled':raise RuntimeError('Previously eligible source no longer compiles')
  execution=sandbox.run(test)
  result.update(input=test,expected=expected,execution=dataclasses.asdict(execution))
  result['found']=execution.status=='ok' and not tokens_equal(execution.stdout,expected)
  result['status']='wrong_answer' if result['found'] else execution.status
 results.append(result)
if {r['source_sha256'] for r in results}!=eligible:raise RuntimeError('Missing predictions for eligible candidates')
if len(results)!=len(eligible):raise RuntimeError('Duplicate predictions')
summary={'role':'development_only','git':git_state(),'predictions_sha256':sha256_file(args.predictions),
 'eligible':len(results),'found':sum(r['found'] for r in results),'invalid_format':sum(r['status']=='invalid_format' for r in results),
 'invalid_input':sum(r['status']=='invalid_input' for r in results),'generated_tokens':sum(r['generated_tokens'] for r in results),
 'generation_seconds':sum(r['generation_seconds'] for r in results),'by_problem':{},'baseline_first_attempt':{}}
for p in PROBLEMS:
 rs=[r for r in results if r['problem']==p.name]
 summary['by_problem'][p.name]={'eligible':len(rs),'found':sum(r['found'] for r in rs)}
for method in ['random','boundary_then_random']:
 first=[r for r in events if r['kind']=='trial' and r['method']==method and r['attempt']==1 and r['source_sha256'] in eligible]
 summary['baseline_first_attempt'][method]={'eligible':len(first),'found':sum(r['verified_wrong_answer'] for r in first)}
write_json(args.predictions.parent/'judged.json',results)
write_json(args.predictions.parent/'summary.json',summary)
print(json.dumps(summary,indent=2))
