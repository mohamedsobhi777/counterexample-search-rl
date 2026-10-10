"""Diagnose sample-test failures in pilot eligibility; not a new test set."""
import json
from pathlib import Path
from cexsearch.provenance import write_json

import pyarrow.parquet as pq
from cexsearch.sandbox import Sandbox,tokens_equal
config=json.loads(Path('configs/pilot.json').read_text())
rows={r['name']:r for r in pq.read_table(Path('data/code_contests')/config['shard']).to_pylist()}
items={r['source_sha256']:r for r in json.loads(Path('data/inference-pilot.json').read_text())}
events=[json.loads(x) for x in Path('outputs/pilot-v1/events.jsonl').read_text().splitlines()]
judged=json.loads(Path('outputs/model-pilot/judged.json').read_text())
groups={'passes_public':set(),'fails_public':set()}
checks=[]
for e in events:
 if e['kind']!='candidate' or e['status']!='verified_wrong_answer':continue
 h=e['source_sha256'];item=items[h];tests=rows[item['problem']]['public_tests'];passed=True
 with Sandbox() as sandbox:
  if sandbox.compile(item['source']).status!='compiled':raise RuntimeError('Compilation mismatch')
  for index,(text,expected) in enumerate(zip(tests['input'],tests['output'])):
   result=sandbox.run(text)
   ok=result.status=='ok' and tokens_equal(result.stdout,expected)
   checks.append({'source_sha256':h,'problem':item['problem'],'test_index':index,'status':result.status,'matches':ok})
   passed=passed and ok
 groups['passes_public' if passed else 'fails_public'].add(h)
write_json(Path('outputs/model-pilot/public-sample-checks.json'),checks)
report={'role':'posthoc_development_diagnostic','groups':{}}
for group,hashes in groups.items():
 r={'eligible':len(hashes),'model_at_1':sum(x['found'] for x in judged if x['source_sha256'] in hashes)}
 for method in ['random','boundary_then_random']:
  r[method+'_at_1']=sum(x['verified_wrong_answer'] for x in events if x['kind']=='trial' and x['method']==method and x['attempt']==1 and x['source_sha256'] in hashes)
  r[method+'_at_24']=sum(x['found'] for x in events if x['kind']=='search' and x['method']==method and x['source_sha256'] in hashes)
 report['groups'][group]=r
report['interpretation']='Post-hoc diagnostic on the same three development tasks. Do not treat as a held-out result. Main-study eligibility should require passing all valid public examples before sampling bugs.'
write_json(Path('reports/public-sample-bias.json'),report)
print(json.dumps(report,indent=2))
