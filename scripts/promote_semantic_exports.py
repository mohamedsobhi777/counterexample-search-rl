"""Promote corrected candidate bytes only after binding all completed data gates."""
import json
from pathlib import Path
from collections import Counter
from cexsearch.provenance import sha256_file, sha256_text, write_json
from cexsearch.semantic_guards import check_supplement

root=Path('outputs/semantic-training-exports-v2')
if root.exists(): raise ValueError('Refusing to overwrite promoted exports')
coverage_path=Path('reports/training-semantic-review-coverage-v1.json')
coverage=json.loads(coverage_path.read_text())
assert coverage['problems']==75 and coverage['remaining']==0
for p,digest in coverage['review_files_sha256'].items(): assert sha256_file(Path(p))==digest
replay_path=Path('reports/semantic-candidate-validator-replay-v2.json')
replay=json.loads(replay_path.read_text())
assert replay['rows']==663 and replay['problems']==75 and replay['failures']==0
assert replay['helper_sha256']==sha256_file(Path('src/cexsearch/semantic_guards.py'))
accepted={}
for task in replay['tasks']:
    assert sha256_file(Path('data/pool')/(task['id']+'.json'))==task['problem_sha256']
    for r in task['checks']:
        assert r['valid'] and r['execution']['status']=='ok' and r['execution']['returncode']==0
        assert not r['supplement']['covered'] or r['supplement']['valid'] is True
        key=task['id'],r['source_sha256'],r['source_kind']
        assert key not in accepted
        accepted[key]=r['input_sha256']
assert len(accepted)==663
prepared=[]
for kind in ['human','mutation']:
    parent_path=Path('outputs')/f'sft-{kind}-stable-repaired-v1'/'manifest.json'
    parent=json.loads(parent_path.read_text())
    tokens_path=Path('reports')/f'semantic-candidate-{kind}-token-audit-v3.json'
    tokens=json.loads(tokens_path.read_text())
    assert tokens['max_length']==8192 and tokens['prompt_variant']==parent['prompt_variant']
    token_rows={(r['id'],r['source_sha256']):r for r in tokens['rows']}
    for mode in ['full','matched']:
        src=Path('outputs')/(f'semantic-candidate-{kind}-v2' if mode=='full' else f'semantic-matched-candidates-v2/{kind}')
        manifest=json.loads((src/'manifest.json').read_text())
        assert sha256_file(src/'train.jsonl')==manifest['dataset_sha256']
        if mode=='full':
            assert sha256_file(src/'manifest.json')==tokens['export_manifest_sha256']
            assert manifest['parent_manifest_sha256']==sha256_file(parent_path)
            assert any(x['manifest_sha256']==sha256_file(src/'manifest.json') for x in replay['parents'])
        rows=[json.loads(line) for line in (src/'train.jsonl').read_text().splitlines()]
        keys=set()
        for row in rows:
            key=row['id'],row['source_sha256'],row['source_kind']
            assert key not in keys and row['split']=='train';keys.add(key)
            text=json.loads(row['messages'][1]['content'])['input']
            assert sha256_text(text)==row['witness_sha256']==accepted[key] and len(text.encode())<=8192
            guard=check_supplement(row['id'],text)
            assert not guard['covered'] or guard['valid'] is True
            if mode=='matched': assert token_rows[key[:2]]['included']
        assert len(rows)==manifest['rows']
        info=dict(role='supervised_training_export',data_review_complete=True,
            examples=len(rows),problems=len({r['id'] for r in rows}),source_counts=dict(Counter(r['source_kind'] for r in rows)),
            dataset_sha256=sha256_file(src/'train.jsonl'),candidate_manifest_sha256=sha256_file(src/'manifest.json'),
            original_export_manifest_sha256=sha256_file(parent_path),token_audit_sha256=sha256_file(tokens_path),
            validator_replay_sha256=sha256_file(replay_path),review_coverage_sha256=sha256_file(coverage_path),
            semantic_helper_sha256=replay['helper_sha256'],repair_overlay_sha256=sha256_file(Path('configs/training-witness-repairs-v2.json')),
            prompt_variant=parent['prompt_variant'],statement_repairs_sha256=parent['statement_repairs_sha256'],
            split_manifest_sha256=parent['split_manifest_sha256'],max_input_bytes=8192,source_matching=mode=='matched',
            note='Corrected supervised data only. Training requires a new hash-bound recipe; old online protocol remains held. Review and replay do not formally prove validator correctness.')
        prepared.append((f'{kind}-{mode}',src,info))
root.mkdir()
for name,src,info in prepared:
    dest=root/name;dest.mkdir();(dest/'train.jsonl').write_bytes((src/'train.jsonl').read_bytes());write_json(dest/'manifest.json',info)
write_json(Path('reports/semantic-training-exports-promoted-v2.json'),dict(role='corrected_supervised_exports_promoted',exports={name:dict(dataset_sha256=info['dataset_sha256'],manifest_sha256=sha256_file(root/name/'manifest.json'),examples=info['examples'],problems=info['problems']) for name,src,info in prepared},script_sha256=sha256_file(Path(__file__)),validator_replay_sha256=sha256_file(replay_path),review_coverage_sha256=sha256_file(coverage_path),note='Data gates complete. Not a training completion or permission to reuse historical RL protocol.'))
print('Promoted four corrected exports')
