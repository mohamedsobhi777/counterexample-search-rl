"""Export only statements and candidate sources, never private tests or witnesses."""
import json,random
from pathlib import Path
import pyarrow.parquet as pq
from cexsearch.problems import PROBLEMS
from cexsearch.provenance import sha256_text,write_json
config=json.loads(Path('configs/pilot.json').read_text())
rows=pq.read_table(Path('data/code_contests')/config['shard']).to_pylist()
items=[]
for p in PROBLEMS:
 r=rows[p.row];candidates=[];seen=set()
 for lang,code in zip(r['incorrect_solutions']['language'],r['incorrect_solutions']['solution']):
  h=sha256_text(code)
  if lang==2 and h not in seen:candidates.append((h,code));seen.add(h)
 random.Random(config['seed']).shuffle(candidates)
 for h,code in candidates[:10]:
  items.append({'problem':p.name,'source_sha256':h,'statement':r['description'],'source':code})
write_json(Path('data/inference-pilot.json'),items)
print('Exported',len(items),'candidates; no private/generated tests, labels, or failure witnesses.')
