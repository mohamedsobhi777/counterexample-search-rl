"""Archive a complete fresh training rollout without changing the live policy."""
import hashlib
import json
import tarfile
from pathlib import Path

root=Path('/content/icips-rl')
def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
request=read(root/'request.json');manifest=read(root/'manifest.json');run=read(root/'run.json')
if request['role']!='online_policy_sampling_request' or manifest['role']!='training_policy_rollout_export':
    raise ValueError('Wrong training sampling bundle')
for name,expected in request['files_sha256'].items():
    if Path(name).name!=name or digest(root/name)!=expected:raise ValueError('Frozen sampler input changed: '+name)
index=manifest['round_index']
if type(index) is not int or not 0<=index<32 or request['round_index']!=index:
    raise ValueError('Wrong online round')
if Path(run['output_name']).name!=run['output_name']:raise ValueError('Unsafe sample output path')
result=root/run['output_name'];metadata=read(result/'metadata.json');complete=read(result/'complete.json')
if (metadata['role']!='training_policy_rollout_samples' or metadata['manifest_sha256']!=digest(root/'manifest.json')
    or metadata['requests_sha256']!=manifest['requests_sha256'] or metadata['config']!=manifest['config']
    or metadata['use_model_defaults'] is not False):
    raise ValueError('Wrong completed sampling metadata')
requests=read(root/'requests.json');samples=list(map(json.loads,(result/'samples.jsonl').read_text().splitlines()))
if len(samples)!=len(requests) or complete!={'requests':len(requests),'groups':manifest['groups'],'samples_sha256':digest(result/'samples.jsonl')}:
    raise ValueError('Incomplete sampling result')
seen=set()
for sample,wanted in zip(samples,requests):
    key=sample['group_id'],sample['sample_index']
    if key in seen or sample['split']!='train':raise ValueError('Duplicate or held-out sample')
    seen.add(key)
    for field in ['id','source_sha256','split','group_id','sample_index','seed','request_sha256']:
        if sample[field]!=wanted[field]:raise ValueError('Sample identity changed: '+field)
archive=Path('/content')/f'online-round-{index:03d}-samples-v1.tar.gz'
receipt=archive.with_suffix('.receipt.json')
if archive.exists() or receipt.exists():raise ValueError('Refusing to overwrite a rollout archive')
with tarfile.open(archive,'w:gz') as stream:stream.add(result,arcname='result')
record=dict(role='online_rollout_archive_receipt',round_index=index,archive_sha256=digest(archive),
    archive_bytes=archive.stat().st_size,sampling_request_sha256=digest(root/'request.json'),
    rollout_manifest_sha256=digest(root/'manifest.json'),metadata_sha256=digest(result/'metadata.json'),completion=complete,
    note='Transport and identity checks only; local token verification and independent training rewards remain required.')
receipt.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
