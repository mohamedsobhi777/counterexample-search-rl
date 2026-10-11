"""Run and archive the frozen corrected SFT first-attempt validation inputs."""
import gc,hashlib,json,runpy,tarfile
from pathlib import Path
import torch

launch=json.loads(Path('/content/icips-semantic-validation-launch.json').read_text())
assert launch['role']=='corrected_sft_validation_launch'
archive=Path('/content/icips-semantic-validation-input.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()==launch['archive_sha256']
root=Path('/content/icips-episodes')
if root.exists():raise ValueError('Refusing to reuse episode root')
assert 'A100' in torch.cuda.get_device_name() and torch.__version__=='2.11.0+cu130'
root.mkdir()
with tarfile.open(archive) as tar:
 members=tar.getmembers()
 assert {m.name for m in members}=={'manifest.json','requests.json','run.json','infer_episode_round.py','inference-input-receipt.json'}
 assert all(m.isfile() for m in members)
 tar.extractall(root,filter='data')
receipt_path=root/'inference-input-receipt.json'
assert hashlib.sha256(receipt_path.read_bytes()).hexdigest()==launch['receipt_sha256']
receipt=json.loads(receipt_path.read_text())
for name,digest in receipt['files_sha256'].items():
 assert Path(name).name==name and hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
assert receipt['adapter_sha256']==launch['adapter_sha256']
gc.collect();torch.cuda.empty_cache()
runpy.run_path(str(root/'infer_episode_round.py'),run_name='__main__')
result=root/'semantic-sft-round000-result'
complete=json.loads((result/'complete.json').read_text())
assert complete['examples']==112
assert hashlib.sha256((result/'predictions.jsonl').read_bytes()).hexdigest()==complete['predictions_sha256']
output=Path('/content/icips-semantic-validation-result.tar.gz')
if output.exists():raise ValueError('Refusing to overwrite inference archive')
with tarfile.open(output,'w:gz') as tar:
 for path in sorted(result.iterdir()):
  assert path.is_file()
  tar.add(path,arcname='result/'+path.name)
print('VALIDATION_ARCHIVE',json.dumps(dict(path=str(output),bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest())),flush=True)
