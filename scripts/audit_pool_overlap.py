"""Inspect identity/code overlap without executing any held-out program."""
import collections,itertools,json,re
from pathlib import Path
from cexsearch.provenance import sha256_text,write_json
manifest=json.loads(Path('configs/problem-splits-v1.json').read_text())
shingles={};source_occurrences=collections.defaultdict(set)
for meta in manifest:
 r=json.loads((Path('data/pool')/(meta['id']+'.json')).read_text())
 words=re.findall(r'\w+',r['description'].lower())
 shingles[meta['id']]={tuple(words[i:i+5]) for i in range(max(0,len(words)-4))}
 for kind in ['correct_submissions','incorrect_submissions']:
  for source in r[kind]:source_occurrences[sha256_text(source['code'])].add((meta['id'],meta['split']))
near=[]
for a,b in itertools.combinations(manifest,2):
 sa,sb=shingles[a['id']],shingles[b['id']]
 similarity=len(sa&sb)/len(sa|sb) if sa|sb else 1
 if similarity>=.7:near.append({'a':a['id'],'b':b['id'],'a_split':a['split'],'b_split':b['split'],'shingle_jaccard':similarity})
conflicts={h:sorted(values) for h,values in source_occurrences.items() if len({split for _,split in values})>1}
report={'role':'pretraining_split_audit','problems':len(manifest),'near_statement_pairs':near,
 'cross_split_exact_source_hashes':len(conflicts),'cross_split_occurrences':conflicts,
 'limitations':'Exact source hashes and lexical 5-gram Jaccard are incomplete detectors of semantic duplication or pretraining contamination.'}
write_json(Path('reports/pool-overlap-audit.json'),report)
print(json.dumps({k:v for k,v in report.items() if k!='cross_split_occurrences'},indent=2))
