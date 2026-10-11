"""Select equal examples per problem after corrected-export token eligibility."""
from collections import defaultdict
from pathlib import Path
import json
from cexsearch.provenance import sha256_file, write_json

root=Path('outputs/semantic-matched-candidates-v2')
if root.exists(): raise ValueError('Refusing to overwrite matching')
pools={}; parents={}; counts={}
for kind in ['human','mutation']:
    directory=Path('outputs')/f'semantic-candidate-{kind}-v2'
    manifest=json.loads((directory/'manifest.json').read_text())
    report_path=Path('reports')/f'semantic-candidate-{kind}-token-audit-v3.json'
    tokens=json.loads(report_path.read_text())
    assert tokens['role']=='candidate_training_token_audit'
    assert tokens['dataset_sha256']==sha256_file(directory/'train.jsonl')==manifest['dataset_sha256']
    assert tokens['export_manifest_sha256']==sha256_file(directory/'manifest.json')
    rows=[json.loads(line) for line in (directory/'train.jsonl').read_text().splitlines()]
    assert len(rows)==len(tokens['rows'])==manifest['rows']
    pool=defaultdict(list); accounting={}
    for row,t in zip(rows,tokens['rows']):
        assert (row['id'],row['source_sha256'],row['source_kind'],row['split'])==(t['id'],t['source_sha256'],t['source_kind'],'train')
        assert t['total_tokens']==t['prompt_tokens']+t['target_tokens']
        assert t['included']==(t['total_tokens']<=tokens['max_length'])
        if t['included']:
            pool[row['id']].append(row)
            accounting[row['id'],row['source_sha256']]=t
    pools[kind]=pool;counts[kind]=accounting
    parents[kind]=dict(manifest_sha256=sha256_file(directory/'manifest.json'),dataset_sha256=tokens['dataset_sha256'],token_audit_sha256=sha256_file(report_path),token_protocol={k:tokens[k] for k in ['model','revision','max_length','prompt_variant','statement_repairs_sha256']})
assert parents['human']['token_protocol']==parents['mutation']['token_protocol']
common=sorted(pools['human'].keys() & pools['mutation'].keys())
selected={k:[] for k in pools};matching=[]
for ident in common:
    quota=min(len(pools[k][ident]) for k in pools)
    sources={}
    for kind in pools:
        chosen=sorted(pools[kind][ident],key=lambda r:r['source_sha256'])[:quota]
        selected[kind].extend(chosen);sources[kind]=[r['source_sha256'] for r in chosen]
    matching.append(dict(id=ident,examples_per_source=quota,sources=sources))
root.mkdir(parents=True)
for kind,rows in selected.items():
    directory=root/kind;directory.mkdir()
    (directory/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    totals={k:sum(counts[kind][r['id'],r['source_sha256']][k] for r in rows) for k in ['prompt_tokens','target_tokens','total_tokens']}
    write_json(directory/'manifest.json',dict(role='candidate_corrected_matched_export',training_ready=False,rows=len(rows),problems=len(common),dataset_sha256=sha256_file(directory/'train.jsonl'),parent=parents[kind],one_epoch_tokens=totals))
write_json(Path('reports/semantic-candidate-matching-v2.json'),dict(role='candidate_corrected_source_matching',training_ready=False,parents=parents,common_problems=len(common),matched_examples_per_source=len(selected['human']),matched=matching,selection='Lowest source hashes up to smaller per-problem source count, after no-truncation token eligibility.',exports={k:json.loads((root/k/'manifest.json').read_text()) for k in pools},script_sha256=sha256_file(Path(__file__))))
print('matched',len(common),'problems;',len(selected['human']),'examples per source')
