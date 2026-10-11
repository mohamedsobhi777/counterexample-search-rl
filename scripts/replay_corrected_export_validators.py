"""Replay supplied validators and semantic supplements on both corrected exports."""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import json
from cexsearch.provenance import sha256_file, sha256_text, write_json
from cexsearch.sandbox import Sandbox
from cexsearch.semantic_guards import check_supplement

output=Path('reports/semantic-candidate-validator-replay-v2.json')
if output.exists(): raise ValueError('Refusing to overwrite evidence')
groups=defaultdict(list); parents=[]; changes=[]
for kind in ['human','mutation']:
    root=Path('outputs')/f'semantic-candidate-{kind}-v2'
    old=Path('outputs')/f'sft-{kind}-stable-repaired-v1'
    manifest=json.loads((root/'manifest.json').read_text())
    assert sha256_file(root/'train.jsonl')==manifest['dataset_sha256']
    before=[json.loads(x) for x in (old/'train.jsonl').read_text().splitlines()]
    after=[json.loads(x) for x in (root/'train.jsonl').read_text().splitlines()]
    assert len(before)==len(after)
    for a,b in zip(before,after):
        assert a['messages'][0]==b['messages'][0] and b['split']=='train'
        assert {k:v for k,v in a.items() if k not in {'messages','witness_sha256'}}=={k:v for k,v in b.items() if k not in {'messages','witness_sha256'}}
        text=json.loads(b['messages'][1]['content'])['input']
        assert sha256_text(text)==b['witness_sha256'] and len(text.encode())<=8192
        if a!=b: changes.append(dict(id=b['id'],source_kind=b['source_kind'],source_sha256=b['source_sha256']))
        groups[b['id']].append(dict(source_kind=b['source_kind'],source_sha256=b['source_sha256'],input=text))
    parents.append(dict(kind=kind,rows=len(after),manifest_sha256=sha256_file(root/'manifest.json'),dataset_sha256=manifest['dataset_sha256']))
assert len(changes)==5
inventory=json.loads(Path('reports/training-semantic-audit-inventory-v1.json').read_text())
assert set(groups)=={r['id'] for r in inventory['tasks']}
reviews={}
for p in sorted(Path('reports').glob('semantic-static-review-batch*-v1.json')):
    for r in json.loads(p.read_text())['tasks']:
        assert r['id'] not in reviews
        reviews[r['id']]=r
results=[]
for ident,rows in sorted(groups.items()):
    p=Path('data/pool')/(ident+'.json');problem=json.loads(p.read_text())
    assert problem['split']=='train'
    if ident!='260_B':
        review=reviews[ident]
        assert review['problem_sha256']==sha256_file(p) and review['validator_sha256']==sha256_text(problem['validator'])
    with Sandbox(headers={'testlib.h':Path('data/dependencies/testlib/testlib.h').read_text()}) as runner:
        compiled=runner.compile(problem['validator'])
        if compiled.status!='compiled': raise RuntimeError(f'Validator compile failed: {ident}')
        image=runner.image
        events=runner.run_many([row['input'] for row in rows])
    checks=[]
    for row,event in zip(rows,events):
        guard=check_supplement(ident,row['input'])
        valid=event.status=='ok' and event.returncode==0 and (not guard['covered'] or guard['valid'] is True)
        checks.append(dict(source_kind=row['source_kind'],source_sha256=row['source_sha256'],input_sha256=sha256_text(row['input']),valid=valid,supplement=guard,execution=asdict(event)))
    results.append(dict(id=ident,problem_sha256=sha256_file(p),validator_sha256=sha256_text(problem['validator']),checks=checks))
    print(ident,len(checks),'failures',sum(not c['valid'] for c in checks),flush=True)
failures=sum(not c['valid'] for r in results for c in r['checks'])
write_json(output,dict(role='corrected_export_validator_replay',parents=parents,rows=sum(len(x['checks']) for x in results),problems=len(results),failures=failures,changes=changes,tasks=results,container_image=image,helper_sha256=sha256_file(Path('src/cexsearch/semantic_guards.py')),script_sha256=sha256_file(Path(__file__)),training_ready=False,note='Original validator acceptance plus reviewed semantic supplements on every exported training witness. Does not prove reference correctness or eliminate all validator defects. Token eligibility, matching and new training protocol remain outstanding. Historical artifacts unchanged.'))
if failures: raise ValueError('Corrected export failed validator replay')
