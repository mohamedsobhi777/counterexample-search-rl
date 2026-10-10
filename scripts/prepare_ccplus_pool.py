"""Crosswalk authors' CC+ release to known original training problems, then split.

Only metadata is examined for held-out tasks. Raw programs stay in ignored data/.
"""
import collections,json
from pathlib import Path
import pyarrow.parquet as pq
from cexsearch.provenance import sha256_file,sha256_text,write_json
config=json.loads(Path('configs/ccplus.json').read_text())
original=pq.read_table(Path('data/code_contests')/config['original_training_shard']).to_pylist()
lookup={f"{r['cf_contest_id']}_{r['cf_index']}":r for r in original if r['cf_contest_id']}
# Read and audited standard integer/token comparators from the release.
allowed={'07fe224f43f71ab7fd6132888f7ab6f0c6fca657817792ae16f502494c0da349':'integer_sequence',
         '34fbe104822dac0ba49f88a5a8bd55429983f54a1f67bfd57ce981d08274489f':'token_sequence'}
paths=sorted(Path('data/ccplus').glob('part-*.parquet'))
if len(paths)!=10:raise RuntimeError('All ten pinned shards are required before split assignment')
manifest=[];hashes={};seen=set();exclusions=collections.Counter()
for path in paths:
 hashes[path.name]=sha256_file(path)
 parquet=pq.ParquetFile(path)
 for batch in parquet.iter_batches(batch_size=16):
  for r in batch.to_pylist():
   id=r['id']
   if r['source']!='Codeforces' or id not in lookup:continue
   if id in seen:raise RuntimeError('Duplicate problem identity '+id)
   seen.add(id)
   if id in config['exclude_pilot_ids']:exclusions['pilot_problem']+=1;continue
   checker_hash=sha256_text(r['checker'])
   if checker_hash not in allowed:exclusions['unsupported_checker']+=1;continue
   old=lookup[id]
   group=sha256_text(' '.join(old['description'].split()))
   score=int(sha256_text(config['split_seed']+group)[:16],16)/2**64
   split='train' if score<.7 else 'validation' if score<.85 else 'test'
   r['original_public_tests']=old['public_tests']
   r['original_private_tests']=old['private_tests']
   r['original_generated_tests']=old['generated_tests']
   r['cf_rating']=old['cf_rating'];r['split']=split
   write_json(Path('data/pool')/(id+'.json'),r)
   manifest.append({'id':id,'title':r['title'],'split':split,'cf_rating':old['cf_rating'],
      'checker_kind':allowed[checker_hash],'checker_sha256':checker_hash,
      'validator_sha256':sha256_text(r['validator']),'generator_sha256':sha256_text(r['generator']),
      'group_sha256':group,'record_sha256':sha256_file(Path('data/pool')/(id+'.json')),
      'correct_sources':len(r['correct_submissions']),'incorrect_sources':len(r['incorrect_submissions'])})
summary={'dataset':config['dataset'],'revision':config['revision'],'shards':hashes,
 'matched_original_training_problems':len(seen),'exclusions':dict(exclusions),
 'eligible_metadata_problems':len(manifest),'split_counts':dict(collections.Counter(r['split'] for r in manifest)),
 'note':'Static eligibility only. Validators, references, and candidate labels are not yet certified. Test-partition records have not been executed.'}
write_json(Path('configs/problem-splits-v1.json'),manifest)
write_json(Path('reports/ccplus-pool-audit.json'),summary)
print(json.dumps(summary,indent=2))
