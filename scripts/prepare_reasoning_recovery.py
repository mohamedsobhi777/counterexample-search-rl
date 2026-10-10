"""Freeze a recovery amendment and bundle; original episode files stay unchanged."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path
from cexsearch.provenance import sha256_file,write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--amendment',type=Path,required=True)
a=p.parse_args()
if a.output.exists() or a.amendment.exists():raise ValueError('Refusing to overwrite recovery')
rd=Path('outputs/episodes-base-thinking-v1/round-000')
prefix=Path('outputs/episodes-base-thinking-v1/recovery-prefix-001')
report=Path('reports/reasoning-prefix-recovery-v1.json')
v=json.loads(report.read_text());manifest=json.loads((rd/'manifest.json').read_text())
assert v['role']=='reasoning_prefix_verification' and v['complete'] is False
assert v['predictions_sha256']==sha256_file(prefix/'predictions.jsonl')
assert v['round_manifest_sha256']==sha256_file(rd/'manifest.json')
rows=[json.loads(line) for line in (prefix/'predictions.jsonl').read_text().splitlines()]
requests=json.loads((rd/'requests.json').read_text())
assert len(rows)==v['examples']==5
assert [(r['id'],r['source_sha256'],r['request_sha256']) for r in rows]==[(r['id'],r['source_sha256'],r['request_sha256']) for r in requests[:5]]
runner=Path('scripts/colab/infer_reasoning_recovery.py')
amendment=dict(role='reasoning_recovery_amendment',prefix_examples=5,
    round_manifest_sha256=sha256_file(rd/'manifest.json'),
    recovery_runner_sha256=sha256_file(runner),prefix_sha256=sha256_file(prefix/'predictions.jsonl'),
    original_metadata_sha256=sha256_file(prefix/'metadata.json'),prefix_verification_sha256=sha256_file(report),
    previous_session='icips-controls-v1',replacement_session='icips-reasoning-recovery-v1',
    original_runner_sha256=manifest['runner_sha256'],
    unpreserved_computation_cost='unknown',policy='Preserve exact prefix bytes, skip five completed requests, keep all original request settings; require equal GPU model, Torch and effective generation config.')
write_json(a.amendment,amendment);a.output.mkdir(parents=True)
for name in ['manifest.json','requests.json','runner.py','reasoning.py','config.json','run.json']:
    shutil.copyfile(rd/name,a.output/name)
for source,name in [(runner,'recovery_runner.py'),(prefix/'predictions.jsonl','prefix.jsonl'),
                    (prefix/'metadata.json','original_metadata.json'),(report,'prefix-verification.json'),
                    (a.amendment,'recovery.json')]:shutil.copyfile(source,a.output/name)
with tarfile.open(a.output/'bundle.tar.gz','x:gz') as t:
    for path in sorted(a.output.iterdir()):
        if path.name!='bundle.tar.gz':t.add(path,arcname=path.name)
print('Recovery bundle preserves five completed requests; 107 remain.')
